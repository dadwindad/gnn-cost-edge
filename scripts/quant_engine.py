"""INT8 dynamic quantization on the Pi with each available engine, interleaved with fp32."""
import sys, time, copy, json, numpy as np, torch
sys.path.insert(0, ".")
import torch.nn as nn, torch.quantization as tq
from exp_edge_budget import build_hvg_edges
from step2a_model_design import CG_GAT_Model
torch.manual_seed(0)
N = 6000; x = torch.randn(N, 3); b = torch.zeros(N, dtype=torch.long)
ei = build_hvg_edges(np.abs(x.numpy()).max(1))
gat = CG_GAT_Model(); gat.load_state_dict(torch.load("output/step2_v4_bs64/cg_seed456/best_model.pth", map_location="cpu", weights_only=True)); gat.eval()
models = {"fp32": gat}
for eng in ("onednn", "qnnpack"):
    torch.backends.quantized.engine = eng
    models["int8_" + eng] = tq.quantize_dynamic(copy.deepcopy(gat), {nn.Linear}, dtype=torch.qint8).eval()
with torch.no_grad():
    ref = torch.sigmoid(gat(x, ei, b))
    out = {}
    for k, m in models.items():
        torch.backends.quantized.engine = k.split("_")[1] if k != "fp32" else "onednn"
        for _ in range(8): m(x, ei, b)
        p = torch.sigmoid(m(x, ei, b)); out[k] = {"max_abs_prob_diff": float((p - ref).abs().max()), "mean_abs_prob_diff": float((p - ref).abs().mean()), "rounds": []}
    for r in range(4):
        for k, m in models.items():
            torch.backends.quantized.engine = k.split("_")[1] if k != "fp32" else "onednn"
            t = []
            for _ in range(30):
                t0 = time.perf_counter(); m(x, ei, b); t.append((time.perf_counter() - t0) * 1e3)
            out[k]["rounds"].append(float(np.mean(t)))
for k, v in out.items():
    v["mean_ms"] = float(np.mean(v["rounds"]))
    print(f"{k:14s} {v['mean_ms']:7.1f} ms  rounds {[round(a,1) for a in v['rounds']]}  max|dP| {v['max_abs_prob_diff']:.3f} mean|dP| {v['mean_abs_prob_diff']:.4f}", flush=True)
json.dump(out, open("quant_engine.json", "w"), indent=1); print("saved")
