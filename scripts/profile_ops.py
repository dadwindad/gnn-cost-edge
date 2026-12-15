"""Per-operator CPU profile of one forward pass on the Pi (torch.profiler), fp32 / INT8 GATv2 and the CNN."""
import json, sys, time, copy, glob, numpy as np, torch
sys.path.insert(0, ".")
from exp_edge_budget import build_hvg_edges          # numba HVG (same kernel as the latency runs)
from exp_quantize import quantize_dynamic
from step2a_model_design import CG_GAT_Model, CNN1D_Model
from torch.profiler import profile, ProfilerActivity

torch.manual_seed(0)
N = 6000; x = torch.randn(N, 3); b = torch.zeros(N, dtype=torch.long)
ei = build_hvg_edges(np.abs(x.numpy()).max(1))      # source-sorted edge list
gat = CG_GAT_Model(); gat.load_state_dict(torch.load("output/step2_v4_bs64/cg_seed456/best_model.pth", map_location="cpu", weights_only=True)); gat.eval()
cnn = CNN1D_Model(); cnn.eval()                      # weights do not change timing
runs = {"gatv2_fp32": (gat, lambda m: m(x, ei, b)), "gatv2_int8": (quantize_dynamic(copy.deepcopy(gat)).eval(), lambda m: m(x, ei, b)),
        "cnn_fp32": (cnn, lambda m: m(x, batch=b))}
R = 30; RP = 2; out = {"edges_directed": int(ei.shape[1]), "threads": torch.get_num_threads(), "torch": torch.__version__, "runs": R, "profiled_passes": RP}
with torch.no_grad():
    for name, (m, f) in runs.items():
        for _ in range(8): f(m)
        t = []
        for _ in range(R):
            t0 = time.perf_counter(); f(m); t.append((time.perf_counter() - t0) * 1e3)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for _ in range(RP): f(m)
        ops = [{"op": e.key, "self_ms": e.self_cpu_time_total / 1e3 / RP, "calls": e.count / RP} for e in prof.key_averages()]
        ops.sort(key=lambda o: -o["self_ms"])
        out[name] = {"wall_ms_unprofiled": float(np.mean(t)), "self_ms_sum": sum(o["self_ms"] for o in ops), "ops": ops[:40]}
        print(f"== {name}: unprofiled {np.mean(t):.1f} ms, sum of self CPU {out[name]['self_ms_sum']:.1f} ms", flush=True)
        for o in ops[:12]: print(f"   {o['op']:34s} {o['self_ms']:8.2f} ms  x{o['calls']:.1f}", flush=True)
json.dump(out, open("profile_ops.json", "w"), indent=1)
print("saved")
