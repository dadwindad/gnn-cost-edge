"""
graph_variants.py — ตัวสร้าง edge_index ทางเลือก (control conditions) สำหรับ R2#3 / A4

reviewer #2 ข้อ 3 ถามว่า gain ของ HVG มาจาก "โทโพโลยีที่ HVG ค้นพบ" จริง
หรือแค่ "มี edge ยาว ๆ / มี degree สูงพอ" เฉย ๆ  จึงต้องมี control ที่คุม
คุณสมบัติทีละอย่าง:

  C0 hvg          HVG (ของเรา)                        — baseline
  C1 seq          i <-> i±1                           — ไม่มี long-range เลย
  C2 knn6         k-NN k=6 บน feature space [Z,N,E]   — long-range แต่ไม่ใช่ visibility
  C3 fc6          เชื่อมทุกคู่ภายใน ±6 sample         — local ทึบ degree-matched
                                                        กับ dilated (deg 12) ต่างกันแค่ "ระยะเอื้อม"
  C4 rand_matched สุ่ม edge จำนวนเท่า HVG ของเทรซนั้น — คุม "จำนวน edge"
  C5 config_model configuration model จาก degree ของ HVG — คุม "degree sequence"
  C6 dilated      i <-> i±{1,2,4,8,16,32}             — long-range แบบ deterministic
                                                        ไม่ขึ้นกับสัญญาณ (control ที่คมที่สุด)
  C7 hvg_short    HVG เฉพาะ edge ที่ |i-j| <= 10       — ตัด long-range ออก
  C8 hvg_long     HVG เฉพาะ edge ที่ |i-j| >  10       — ตัด local ออก (โหนดโดดเดี่ยวเยอะ
                                                        ต้องรายงาน coverage คู่กันเสมอ)

ทุกตัวคืน edge_index [2,E] int64 แบบสองทิศทาง เรียง canonical เหมือน
stead_data.build_edge_index() เพื่อให้เทียบกันได้ตรง ๆ
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from ts2vg import HorizontalVG

VARIANTS = ["hvg", "seq", "knn6", "fc6", "rand_matched", "config_model", "dilated",
            "hvg_short", "hvg_long", "dilated_matched", "knn_t2", "knn_t6",
            "hvg_rand50", "hvg_long50"]

DILATIONS = (1, 2, 4, 8, 16, 32)

# dilated_matched: control ที่คุม "จำนวน edge" ให้เท่า HVG แทนที่จะปล่อยให้ dilated ได้เปรียบ
#   HVG วัดจริงบน test 512 เทรซ: deg 3.96, |E| 11,869, mean edge len 9.46
#   สอง offset -> deg ~4 (2 edge/node), |E| ~= 2N-19 ~= 11,981 และ mean len (1+18)/2 = 9.5
#   เลือก 18 ไม่ใช่ 16 (power of two) เพราะเป้าหมายคือ match ตัวเลขของ HVG ไม่ใช่ทำตามธรรมเนียม
# ⚠️ สิ่งที่ match คือ |E| กับ "ค่าเฉลี่ย" ความยาว edge — **การกระจายไม่เหมือนกัน**
#   HVG หางยาว (median สั้นมาก แต่มี edge ยาวประปราย) ส่วนนี่คือครึ่งหนึ่งยาว 1 ครึ่งหนึ่งยาว 18
#   ต้องเขียนข้อจำกัดนี้ในบทความ ห้ามอ้างว่า "matched ทุกอย่าง"
DILATIONS_MATCHED = (1, 18)
LONG_EDGE_THRESH = 10   # |i-j| > 10 = "long-range" (ตรงกับนิยามใน tab:topology_ablation)
FC_HALF = 6
KNN_K = 6


def _canonical(pairs: np.ndarray, n: int) -> torch.Tensor:
    """pairs [E,2] (i<j, ไม่ซ้ำ) -> edge_index สองทิศทาง เรียงแบบ lexsort"""
    if pairs.size == 0:
        return torch.arange(n, dtype=torch.long).repeat(2, 1)
    fwd = pairs.T.astype(np.int64)
    both = np.concatenate([fwd, fwd[::-1]], axis=1)
    order = np.lexsort((both[1], both[0]))
    return torch.from_numpy(np.ascontiguousarray(both[:, order]))


def _dedupe(i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """คืนคู่ (min,max) ที่ไม่ซ้ำและไม่ใช่ self-loop"""
    lo = np.minimum(i, j)
    hi = np.maximum(i, j)
    keep = lo != hi
    lo, hi = lo[keep], hi[keep]
    if lo.size == 0:
        return np.empty((0, 2), np.int64)
    key = lo.astype(np.int64) * (1 << 20) + hi
    _, first = np.unique(key, return_index=True)
    return np.stack([lo[first], hi[first]], axis=1)


def hvg_pairs(env: np.ndarray) -> np.ndarray:
    hvg = HorizontalVG(directed="left_to_right")
    hvg.build(env)
    e = np.asarray(hvg.edges, dtype=np.int64)
    return e.reshape(-1, 2) if e.size else np.empty((0, 2), np.int64)


def _offsets_pairs(n: int, offsets) -> np.ndarray:
    src, dst = [], []
    for d in offsets:
        i = np.arange(0, n - d, dtype=np.int64)
        src.append(i)
        dst.append(i + d)
    return np.stack([np.concatenate(src), np.concatenate(dst)], axis=1)


def build_variant(kind: str, env: np.ndarray, x: np.ndarray,
                  rng: np.random.Generator | None = None) -> torch.Tensor:
    """
    env : envelope [N]  (max|Z,N,E| ของ waveform ที่ normalize แล้ว)
    x   : node features [N,3]
    """
    n = len(env)
    rng = rng or np.random.default_rng()

    if kind == "hvg":
        return _canonical(hvg_pairs(env), n)

    if kind == "seq":
        return _canonical(_offsets_pairs(n, (1,)), n)

    if kind == "dilated":
        return _canonical(_dedupe(*_offsets_pairs(n, DILATIONS).T), n)

    if kind == "dilated_matched":
        return _canonical(_dedupe(*_offsets_pairs(n, DILATIONS_MATCHED).T), n)

    if kind == "fc6":
        return _canonical(_offsets_pairs(n, range(1, FC_HALF + 1)), n)

    # temporal kNN (R1.2 รอบ R2): k เพื่อนบ้านที่ใกล้ที่สุด "ในเวลา" = ±k/2 sample
    #   knn_t2 == seq (ยืนยันตามที่ผู้ทรงขอ), knn_t6 = ±3 (degree 6)
    #   ต่างจาก knn6 ข้างบนซึ่งเป็น feature-space kNN บน [Z,N,E]
    if kind.startswith("knn_t"):
        k = int(kind[len("knn_t"):])
        assert k >= 2 and k % 2 == 0, "temporal kNN ต้องใช้ k คู่ (สมมาตร ±k/2)"
        return _canonical(_offsets_pairs(n, range(1, k // 2 + 1)), n)

    if kind == "knn6":
        tree = cKDTree(x)
        # k+1 เพราะเพื่อนบ้านตัวแรกคือโหนดตัวเอง
        _, idx = tree.query(x, k=KNN_K + 1, workers=1)
        i = np.repeat(np.arange(n, dtype=np.int64), KNN_K)
        j = idx[:, 1:].reshape(-1).astype(np.int64)
        return _canonical(_dedupe(i, j), n)

    if kind == "rand_matched":
        e = len(hvg_pairs(env))
        if e == 0:
            return _canonical(np.empty((0, 2), np.int64), n)
        # สุ่มเผื่อ 20% แล้ว dedupe ให้เหลือเท่า e พอดี
        m = int(e * 1.3) + 16
        i = rng.integers(0, n, m)
        j = rng.integers(0, n, m)
        pairs = _dedupe(i, j)
        if len(pairs) > e:
            pairs = pairs[rng.choice(len(pairs), e, replace=False)]
        return _canonical(pairs, n)

    if kind == "config_model":
        p = hvg_pairs(env)
        if p.size == 0:
            return _canonical(p, n)
        deg = np.bincount(p.reshape(-1), minlength=n)
        stubs = np.repeat(np.arange(n, dtype=np.int64), deg)
        rng.shuffle(stubs)
        if len(stubs) % 2:
            stubs = stubs[:-1]
        a, b = stubs[0::2], stubs[1::2]
        return _canonical(_dedupe(a, b), n)   # self-loop/multi-edge ถูกตัดทิ้ง

    if kind in ("hvg_short", "hvg_long"):
        p = hvg_pairs(env)
        if p.size:
            ell = np.abs(p[:, 1] - p[:, 0])
            keep = ell <= LONG_EDGE_THRESH if kind == "hvg_short" else ell > LONG_EDGE_THRESH
            p = p[keep]
        return _canonical(p, n)

    if kind in ("hvg_rand50", "hvg_long50"):   # train-on-sparse version of exp_edge_budget.py
        p = hvg_pairs(env)
        keep = round(len(p) * 0.5)
        if kind == "hvg_rand50":
            idx = rng.permutation(len(p))[:keep]
        else:
            idx = np.argsort(-(p[:, 1] - p[:, 0]), kind="stable")[:keep]
        return _canonical(p[idx], n)

    raise ValueError(f"unknown variant: {kind}")


def diagnostics(edge_index: torch.Tensor, n: int) -> dict:
    """สถิติกราฟสำหรับตาราง control (ให้ reviewer เห็นว่าคุมอะไรได้/ไม่ได้)"""
    ei = edge_index.numpy()
    src, dst = ei[0], ei[1]
    und = src < dst
    s, d = src[und], dst[und]
    e = len(s)
    deg = np.bincount(np.concatenate([s, d]), minlength=n)
    length = d - s
    A = coo_matrix((np.ones(e), (s, d)), shape=(n, n))
    n_comp, lab = connected_components(A, directed=False)
    return {
        "n_edges": int(e),
        "mean_degree": float(deg.mean()),
        "max_degree": int(deg.max()) if e else 0,
        "density": float(2.0 * e / (n * (n - 1))),
        "mean_edge_len": float(length.mean()) if e else 0.0,
        "median_edge_len": float(np.median(length)) if e else 0.0,
        "p95_edge_len": float(np.percentile(length, 95)) if e else 0.0,
        "max_edge_len": int(length.max()) if e else 0,
        "isolated_nodes": int((deg == 0).sum()),
        # R2.3: connected components — นับสองแบบ (isolated node = component ขนาด 1 / ไม่นับ)
        "n_components": int(n_comp),
        "n_components_nonisolated": int(n_comp - (deg == 0).sum()),
        "largest_cc_frac": float(np.bincount(lab).max() / n),
    }


# ==========================================================================
# Dataset ที่สร้างกราฟตาม variant (ใช้แทน SteadGraphDataset ตอนเทรน control)
# ==========================================================================
class VariantGraphDataset(torch.utils.data.Dataset):
    """
    เหมือน stead_data.SteadGraphDataset ทุกอย่าง ยกเว้น edge_index มาจาก
    build_variant() แทน HVG

    seed ของ variant ที่สุ่ม (rand_matched / config_model) ผูกกับ (seed, index)
    เพื่อให้กราฟของเทรซหนึ่ง ๆ คงที่ทุก epoch — ไม่งั้นจะกลายเป็น edge dropout
    augmentation ซึ่งไม่ใช่สิ่งที่ต้องการวัด
    """

    def __init__(self, cache_dir, split="train", variant="hvg", seed=0,
                 indices=None):
        from stead_data import (N_CHANNELS, TRACE_LEN, cache_paths)
        self.cache_dir, self.split, self.variant, self.seed = (
            cache_dir, split, variant, seed)
        self._TRACE_LEN, self._N_CHANNELS = TRACE_LEN, N_CHANNELS
        self._cache_paths = cache_paths

        _, meta_path = cache_paths(cache_dir, split)
        meta = np.load(meta_path, allow_pickle=False)
        self.n_total = int(meta["n_traces"])
        self.p_sample = meta["p_sample"].astype(np.int64)
        self.s_sample = meta["s_sample"].astype(np.int64)
        self.indices = (np.arange(self.n_total) if indices is None
                        else np.asarray(indices, dtype=np.int64))
        self._wf = None

    def __len__(self):
        return len(self.indices)

    def _waveforms(self):
        if self._wf is None:
            wf_path, _ = self._cache_paths(self.cache_dir, self.split)
            self._wf = np.memmap(wf_path, dtype=np.float32, mode="r",
                                 shape=(self.n_total, self._TRACE_LEN,
                                        self._N_CHANNELS))
        return self._wf

    def __getitem__(self, i):
        from torch_geometric.data import Data

        from stead_data import SIGMA_P, SIGMA_S, envelope, gaussian_label, normalize
        j = int(self.indices[i])
        wf = normalize(np.asarray(self._waveforms()[j]))
        env = envelope(wf, "max")
        rng = np.random.default_rng((self.seed << 24) ^ j)
        ei = build_variant(self.variant, env, wf, rng)
        n = wf.shape[0]
        y = np.stack([gaussian_label(n, int(self.p_sample[j]), SIGMA_P),
                      gaussian_label(n, int(self.s_sample[j]), SIGMA_S)], axis=1)
        return Data(x=torch.from_numpy(wf), edge_index=ei,
                    y=torch.from_numpy(y.astype(np.float32)))
