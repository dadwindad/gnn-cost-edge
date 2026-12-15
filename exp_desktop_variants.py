"""Desktop latency of the four GATv2 graph variants, graph construction and inference timed separately.

Each variant uses its own trained weights. Replayed STEAD windows (K, 6000, 3), one pass each.
    py exp_desktop_variants.py --waves output/latency_benchmark/replay_windows_500.npy
"""
import argparse, json, time
import numpy as np, torch

from step2a_model_design import CG_GAT_Model
from step_latency_rpi import build_hvg_graph
from graph_variants import build_variant

W = {"hvg": "output/step2_v4_bs64/cg_seed456/best_model.pth",
     "fixed": "output/paperB_fulltrain/dilated_matched_seed456/best_model.pth",
     "dilated": "output/paperB_fulltrain/dilated_seed456/best_model.pth",
     "fc6": "output/paperB_fulltrain/fc6_seed456/best_model.pth"}
KIND = {"fixed": "dilated_matched", "dilated": "dilated", "fc6": "fc6"}


def graph(name, z):
    if name == "hvg":
        return build_hvg_graph(z)
    e = build_variant(KIND[name], np.max(np.abs(z), axis=1), z)
    return torch.from_numpy(z), e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--waves", required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default="output/latency_benchmark/desktop_variants.json")
    a = ap.parse_args()
    waves = np.load(a.waves).astype(np.float32)
    zs = [((w - w.mean(0)) / (w.std(0) + 1e-8)).astype(np.float32) for w in waves]
    res = {"windows": len(zs), "threads": torch.get_num_threads()}
    for name, path in W.items():
        m = CG_GAT_Model(in_channels=3, out_channels=2)
        m.load_state_dict(torch.load(path, map_location="cpu")); m.eval()
        for dev in ("cpu", "cuda"):
            d = torch.device(dev); md = m.to(d)

            def infer(x, e):
                with torch.no_grad():
                    out = md(x.to(d), e.to(d), torch.zeros(len(x), dtype=torch.long, device=d))
                torch.sigmoid(out).cpu().numpy().argmax(0)

            for i in range(a.warmup):
                infer(*graph(name, zs[i]))
            tg, ti, ne = [], [], []
            for z in zs:
                t = time.perf_counter(); x, e = graph(name, z); tg.append((time.perf_counter() - t) * 1e3)
                t = time.perf_counter(); infer(x, e); ti.append((time.perf_counter() - t) * 1e3)
                ne.append(e.shape[1] / 2)
            tot = np.array(tg) + np.array(ti)
            res.setdefault(dev, {})[name] = {
                "graph_ms": float(np.mean(tg)), "infer_ms": float(np.mean(ti)), "infer_std": float(np.std(ti)),
                "total_ms": float(tot.mean()), "total_std": float(tot.std()), "total_p95": float(np.percentile(tot, 95)),
                "undirected_edges_mean": float(np.mean(ne))}
            r = res[dev][name]
            print(f"{dev:5s} {name:8s} graph {r['graph_ms']:.2f}  infer {r['infer_ms']:.1f}  total {r['total_ms']:.1f}"
                  f"  edges {r['undirected_edges_mean']:.0f}", flush=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print("saved", a.out)


if __name__ == "__main__":
    main()
