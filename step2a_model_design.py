"""
step2a_model_design.py — V4
การเปลี่ยนแปลงจาก V3:
  1. 3 GATv2Conv layers (เดิม 2)
  2. Residual connections + LayerNorm หลังแต่ละ layer
  3. Global context = Mean Pool + Max Pool concat (เดิมแค่ Mean)
  4. LayerNorm หลัง embedding
  5. Dropout(0.1) หลังแต่ละ residual block
  6. Classifier ไม่มี Sigmoid — ใช้ BCEWithLogitsLoss แทน (numerically stable)

NOTE: model นี้คืน raw logits [N, 2]
      ใช้ torch.sigmoid() ที่ inference time, BCEWithLogitsLoss ที่ training time
      checkpoints จาก V4 รุ่นก่อนต้องทำการ retrain ใหม่
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool


class CG_GAT_Model(nn.Module):
    """
    V4 — 3-layer GATv2 + Residual + LayerNorm + Dropout + Mean-Max Context
    Output: raw logits [N, 2] — apply torch.sigmoid() for probabilities

    Parameter count (hidden=64, heads=4, out_per_head=16): 48,930
    ──────────────────────────────────────────────────────────────
    Input Embedding  Linear(3→64) + LayerNorm(64)          :    384
    GATv2Conv × 3   per layer: lin_l(64→64)+lin_r(64→64)
                    + att(1,4,16) + output bias             : 25,344
                    (lin_l: 4096+64, lin_r: 4096+64,
                     att: 64, bias: 64  → 8,448 × 3)
    LayerNorm × 3   norm1/2/3 (γ+β each)                  :    384
    Global Context  Linear(128→64) + Linear(64→64)         : 12,416
    Fusion          Linear(128→64)                         :  8,256
    Classifier      Linear(64→32) + Linear(32→2)           :  2,146
    ──────────────────────────────────────────────────────────────
    Total                                                   : 48,930
    """
    def __init__(self, in_channels=3, hidden_channels=64, out_channels=2, heads=4, dropout=0.1):
        super().__init__()

        self.embedding = nn.Linear(in_channels, hidden_channels)
        self.norm0     = nn.LayerNorm(hidden_channels)
        self.drop      = nn.Dropout(p=dropout)

        self.conv1 = GATv2Conv(hidden_channels, hidden_channels // heads, heads=heads)
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.conv2 = GATv2Conv(hidden_channels, hidden_channels // heads, heads=heads)
        self.norm2 = nn.LayerNorm(hidden_channels)
        self.conv3 = GATv2Conv(hidden_channels, hidden_channels // heads, heads=heads)
        self.norm3 = nn.LayerNorm(hidden_channels)

        # Global context: Mean + Max → 128 → 64
        self.global_fc = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )

        # Fusion: local(64) + context(64) → 64
        self.fusion = nn.Linear(hidden_channels * 2, hidden_channels)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, 32),
            nn.ReLU(),
            nn.Linear(32, out_channels),
            # Sigmoid removed — BCEWithLogitsLoss handles numerically stable sigmoid
        )

    def forward(self, x, edge_index, batch):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # Embedding + norm
        h = self.norm0(F.relu(self.embedding(x)))

        # Layer 1: conv → relu → residual → LayerNorm → dropout
        h1 = self.norm1(F.relu(self.conv1(h, edge_index)) + h)
        h1 = self.drop(h1)

        # Layer 2
        h2 = self.norm2(F.relu(self.conv2(h1, edge_index)) + h1)
        h2 = self.drop(h2)

        # Layer 3 (ไม่มี dropout ที่ layer สุดท้ายก่อน global pooling)
        h3 = self.norm3(F.relu(self.conv3(h2, edge_index)) + h2)

        # Global context: Mean + Max concat
        g_mean  = global_mean_pool(h3, batch)               # [B, 64]
        g_max   = global_max_pool(h3, batch)                # [B, 64]
        g_ctx   = self.global_fc(torch.cat([g_mean, g_max], dim=1))  # [B, 64]
        g_bcast = g_ctx[batch]                              # [N, 64]

        # Fusion
        h_fused = F.relu(self.fusion(torch.cat([h3, g_bcast], dim=1)))  # [N, 64]

        return self.classifier(h_fused)   # raw logits [N, 2]


# -------------------------------------------------------
# Ablation variant — ไม่มี CG (ใช้สำหรับ ablation study)
# -------------------------------------------------------
class GAT_NoCG_Model(nn.Module):
    """V4 ablation: 3 layers + residual + LayerNorm + Dropout — ไม่มี Global Context"""
    def __init__(self, in_channels=3, hidden_channels=64, out_channels=2, heads=4, dropout=0.1):
        super().__init__()

        self.embedding = nn.Linear(in_channels, hidden_channels)
        self.norm0     = nn.LayerNorm(hidden_channels)
        self.drop      = nn.Dropout(p=dropout)

        self.conv1 = GATv2Conv(hidden_channels, hidden_channels // heads, heads=heads)
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.conv2 = GATv2Conv(hidden_channels, hidden_channels // heads, heads=heads)
        self.norm2 = nn.LayerNorm(hidden_channels)
        self.conv3 = GATv2Conv(hidden_channels, hidden_channels // heads, heads=heads)
        self.norm3 = nn.LayerNorm(hidden_channels)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, 32),
            nn.ReLU(),
            nn.Linear(32, out_channels),
        )

    def forward(self, x, edge_index, batch=None):
        h  = self.norm0(F.relu(self.embedding(x)))
        h1 = self.drop(self.norm1(F.relu(self.conv1(h,  edge_index)) + h))
        h2 = self.drop(self.norm2(F.relu(self.conv2(h1, edge_index)) + h1))
        h3 = self.norm3(F.relu(self.conv3(h2, edge_index)) + h2)
        return self.classifier(h3)   # raw logits [N, 2]


# -------------------------------------------------------
# Capacity-matched 1D-CNN baseline (R1#3 / A10)
# -------------------------------------------------------
class CNN1D_Model(nn.Module):
    """
    Dilated temporal CNN ที่ **ไม่ใช้กราฟเลย** — ตัว control สำหรับแยก
    "ผลของ representation" ออกจาก "ผลของ capacity + protocol"

    รับ/คืนค่าเหมือน CG_GAT_Model ทุกอย่าง (x [N,3], edge_index ถูกละทิ้ง,
    batch ใช้ reshape กลับเป็น [B, C, L]) จึงเสียบเข้า trainer/evaluator เดิมได้

    Parameter count (width=33, k=7, 6 dilated blocks): 48,314
      เทียบกับ CG-GATv2 48,930 → ต่างกัน 1.3 %
    Receptive field: 1 + (k-1)*(1 + sum(dilations)) = 1 + 6*64 = 385 sample (3.9 s)
    """
    DILATIONS = (1, 2, 4, 8, 16, 32)

    def __init__(self, in_channels=3, hidden_channels=33, out_channels=2,
                 kernel_size=7, dropout=0.1):
        super().__init__()
        k = kernel_size
        self.stem = nn.Conv1d(in_channels, hidden_channels, k, padding=k // 2)
        self.stem_norm = nn.GroupNorm(1, hidden_channels)

        self.blocks = nn.ModuleList()
        self.norms = nn.ModuleList()
        for d in self.DILATIONS:
            self.blocks.append(nn.Conv1d(hidden_channels, hidden_channels, k,
                                         padding=d * (k // 2), dilation=d))
            self.norms.append(nn.GroupNorm(1, hidden_channels))

        self.drop = nn.Dropout(p=dropout)
        self.head_hidden = nn.Conv1d(hidden_channels, hidden_channels, 1)
        self.head = nn.Conv1d(hidden_channels, out_channels, 1)

    def forward(self, x, edge_index=None, batch=None):
        # [N, C] -> [B, C, L]
        if batch is None:
            b, length = 1, x.size(0)
        else:
            b = int(batch.max().item()) + 1
            length = x.size(0) // b
        h = x.view(b, length, x.size(1)).permute(0, 2, 1).contiguous()

        h = self.stem_norm(F.relu(self.stem(h)))
        for conv, norm in zip(self.blocks, self.norms):
            h = self.drop(norm(F.relu(conv(h)) + h))
        h = F.relu(self.head_hidden(h))
        out = self.head(h)                      # [B, 2, L] raw logits

        # -> [N, 2] ให้ตรงกับ layout ของ PyG batch
        return out.permute(0, 2, 1).reshape(-1, out.size(1))
