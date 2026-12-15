"""Forward-pass loop for `perf stat` on the Pi. usage: perf_run.py gatv2|int8|cnn [passes]"""
import sys, copy, numpy as np, torch
sys.path.insert(0, ".")
from exp_edge_budget import build_hvg_edges
from exp_quantize import quantize_dynamic
from step2a_model_design import CG_GAT_Model, CNN1D_Model
which = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 40
torch.manual_seed(0); N = 6000; x = torch.randn(N, 3); b = torch.zeros(N, dtype=torch.long)
ei = build_hvg_edges(np.abs(x.numpy()).max(1))
if which == "cnn": m = CNN1D_Model().eval(); f = lambda: m(x, batch=b)
else:
    m = CG_GAT_Model(); m.load_state_dict(torch.load("output/step2_v4_bs64/cg_seed456/best_model.pth", map_location="cpu", weights_only=True)); m.eval()
    if which == "int8": m = quantize_dynamic(copy.deepcopy(m)).eval()
    f = lambda: m(x, ei, b)
with torch.no_grad():
    for _ in range(5): f()
    print("MARK_START", flush=True)
    for _ in range(R): f()
