#!/usr/bin/env python3
"""
Experiment: edge-budget reduction for GATv2 inference.

Drops X% of edges at inference time (random or by edge-length priority)
and measures latency change. Accuracy requires STEAD.

Usage (latency only):
    python exp_edge_budget.py

Usage (with accuracy):
    python exp_edge_budget.py --stead-dir ../data/STEAD
"""
import argparse, json, os, sys, time, glob
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from step2a_model_design import CG_GAT_Model


def build_hvg_edges(envelope):
    """Same numba kernel as measure_pi.py (step_latency_rpi._hvg_csr)."""
    from step_latency_rpi import _hvg_csr
    row_ptr, col = _hvg_csr(np.ascontiguousarray(envelope))
    src = np.repeat(np.arange(len(envelope), dtype=np.int64), np.diff(row_ptr))
    return torch.from_numpy(np.stack([src, col]))


def _prune(edge_index, keep_frac, order_fn):
    """Keep keep_frac of undirected edges, then mirror them."""
    pairs = edge_index[:, edge_index[0] < edge_index[1]]
    keep = max(1, round(pairs.size(1) * keep_frac))
    pairs = pairs[:, order_fn((pairs[1] - pairs[0]).float())[:keep]]
    return torch.cat([pairs, pairs.flip(0)], dim=1)


def prune_edges_random(edge_index, keep_frac):
    return _prune(edge_index, keep_frac, lambda d: torch.randperm(d.numel(), device=d.device))


def prune_edges_short(edge_index, keep_frac):
    return _prune(edge_index, keep_frac, lambda d: d.sort(stable=True).indices)


def prune_edges_long(edge_index, keep_frac):
    return _prune(edge_index, keep_frac, lambda d: d.sort(descending=True, stable=True).indices)


def measure_latency(fn, warmup=20, runs=200):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": float(np.mean(times)), "std_ms": float(np.std(times)),
            "p50_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}


def decode_peaks(probs, threshold):
    from scipy.signal import find_peaks
    picks = []
    for ch in range(probs.shape[1]):
        peaks, props = find_peaks(probs[:, ch].numpy(), height=threshold, distance=50)
        if len(peaks) > 0:
            best = peaks[props["peak_heights"].argmax()]
            picks.append(best)
        else:
            picks.append(None)
    return picks


def load_test_tasks(stead_dir, manifest):
    import pandas as pd
    names = json.load(open(manifest, encoding="utf-8"))["test"]["trace_names"]
    h5 = glob.glob(os.path.join(stead_dir, "*.hdf5"))[0]
    df = pd.read_csv(glob.glob(os.path.join(stead_dir, "*.csv"))[0], low_memory=False)
    rows = df[df["trace_name"].isin(set(names))].to_dict("records")
    assert len(rows) == len(names), f"manifest {len(names)} != csv {len(rows)}"
    return [(h5, r["trace_name"], r, "test", "max") for r in rows]


def eval_all(model, tasks, threshold, conditions, device, workers):
    """One pass over the test set; preprocessing is step1's own, run once per trace."""
    from multiprocessing import Pool
    from step1_gaussian_labeling import process_single_trace
    counts = {k: np.zeros((2, 3), dtype=int) for k in conditions}   # tp, fp, fn
    torch.manual_seed(42)
    n = 0
    with Pool(workers) as pool, torch.no_grad():
        for rec in pool.imap(process_single_trace, tasks, chunksize=8):
            assert rec is not None, "preprocessing failed for a trace"
            x = rec["x"].to(device)
            ei_full = rec["edge_index"].to(device)
            batch = torch.zeros(x.size(0), dtype=torch.long, device=device)
            gt = [rec["p_sample"], rec["s_sample"]]
            for key, (prune_fn, frac) in conditions.items():
                probs = torch.sigmoid(model(x, prune_fn(ei_full, frac), batch)).cpu()
                picks = decode_peaks(probs, threshold)
                for ch in range(2):
                    hit = picks[ch] is not None and abs(picks[ch] - gt[ch]) <= 50
                    counts[key][ch] += [hit, picks[ch] is not None and not hit, not hit]
            n += 1
            if n % 500 == 0:
                print(f"  {n}/{len(tasks)}", flush=True)
    out = {}
    for key, c in counts.items():
        f1 = [float(2 * tp / max(1, 2 * tp + fp + fn)) for tp, fp, fn in c]
        out[key] = {"P_F1": f1[0], "S_F1": f1[1], "macro_F1": sum(f1) / 2,
                    "n": n, "counts_tp_fp_fn": c.tolist()}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stead-dir", type=str, default=None,
                        help="evaluate accuracy on the manifest test traces")
    parser.add_argument("--manifest", default="output/step1_v4/split_manifest.json")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--output", type=str, default="output/optimization/edge_budget_results.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    N = 6000
    results = {}

    print("=== Loading CG-GAT ===")
    gat = CG_GAT_Model()
    ckpt = ROOT / "output/step2_v4_bs64/cg_seed456/best_model.pth"
    gat.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    gat.eval()

    x_syn = torch.randn(N, 3)
    env = np.abs(x_syn.numpy()).max(axis=1)
    ei_full = build_hvg_edges(env)
    batch = torch.zeros(N, dtype=torch.long)

    fracs = [1.0, 0.75, 0.50, 0.25]
    strategies = {
        "random": prune_edges_random,
        "keep_short": prune_edges_short,
        "keep_long": prune_edges_long,
    }

    for strat_name, prune_fn in strategies.items():
        print(f"\n=== Strategy: {strat_name} ===")
        results[strat_name] = {}
        for frac in fracs:
            ei_pruned = prune_fn(ei_full, frac)
            n_edges = ei_pruned.size(1)
            lat = measure_latency(
                lambda ei=ei_pruned: gat(x_syn, ei, batch),
                runs=args.runs
            )
            print(f"  keep={frac:.0%}: {n_edges} edges, latency={lat['mean_ms']:.2f} ms")
            entry = {"keep_frac": frac, "n_edges": n_edges, **lat}


            results[strat_name][f"{frac:.2f}"] = entry

    if args.stead_dir:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n=== Accuracy on {device} ===", flush=True)
        conditions = {f"{s}|{f:.2f}": (fn, f) for s, fn in strategies.items() for f in fracs}
        acc = eval_all(gat.to(device), load_test_tasks(args.stead_dir, args.manifest),
                       0.60, conditions, device, args.workers)
        for key, a in acc.items():
            s, f = key.split("|")
            results[s][f]["accuracy"] = a
            print(f"  {key}: macro_F1={a['macro_F1']:.3f} n={a['n']}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
