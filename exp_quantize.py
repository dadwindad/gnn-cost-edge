#!/usr/bin/env python3
"""
Experiment: post-training quantization (INT8 dynamic) for GNN vs CNN.

Measures latency and model size before/after quantization.
Accuracy evaluation requires STEAD test chunks — set --eval-chunks to run it.

Usage (latency only, no data needed):
    python exp_quantize.py

Usage (with accuracy):
    python exp_quantize.py --eval-chunks output/step1_v4/test
"""
import argparse, json, os, sys, time, glob, pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.quantization as tq

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from step2a_model_design import CG_GAT_Model, CNN1D_Model

# ── HVG builder ──────────────────────────────────────────────────────────
def build_hvg_edges(envelope):
    """Same numba kernel as measure_pi.py (step_latency_rpi._hvg_csr)."""
    from step_latency_rpi import _hvg_csr
    row_ptr, col = _hvg_csr(np.ascontiguousarray(envelope))
    src = np.repeat(np.arange(len(envelope), dtype=np.int64), np.diff(row_ptr))
    return torch.from_numpy(np.stack([src, col]))


# ── measurement helpers ──────────────────────────────────────────────────
def model_size_kb(model):
    import io
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1024

def measure_latency(fn, warmup=20, runs=200):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": np.mean(times), "std_ms": np.std(times),
            "p50_ms": np.median(times), "p95_ms": np.percentile(times, 95)}

def quantize_dynamic(model):
    return tq.quantize_dynamic(model, {nn.Linear, nn.Conv1d}, dtype=torch.qint8)

# ── accuracy eval ────────────────────────────────────────────────────────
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

def eval_accuracy(model, chunks_dir, threshold, is_cnn=False, device="cpu"):
    model.eval()
    tp = [0, 0]; fp = [0, 0]; fn = [0, 0]
    tol = 50
    chunk_files = sorted(glob.glob(os.path.join(chunks_dir, "chunk_*.pkl")))
    if not chunk_files:
        return None
    for cf in chunk_files:
        with open(cf, "rb") as f:
            records = pickle.load(f)
        for rec in records:
            x = rec["x"]  # [N, 3]
            gt = [rec.get("p_sample"), rec.get("s_sample")]
            with torch.no_grad():
                if is_cnn:
                    inp = torch.tensor(x, dtype=torch.float32).unsqueeze(0).permute(0, 2, 1).to(device)
                    logits = model(inp).squeeze(0)
                else:
                    xt = torch.tensor(x, dtype=torch.float32).to(device)
                    env = np.abs(x).max(axis=1)
                    ei = build_hvg_edges(env).to(device)
                    batch = torch.zeros(xt.size(0), dtype=torch.long, device=device)
                    logits = model(xt, ei, batch)
                probs = torch.sigmoid(logits).cpu()
            picks = decode_peaks(probs, threshold)
            for ch in range(2):
                if gt[ch] is not None and picks[ch] is not None:
                    if abs(picks[ch] - gt[ch]) <= tol:
                        tp[ch] += 1
                    else:
                        fp[ch] += 1; fn[ch] += 1
                elif gt[ch] is not None:
                    fn[ch] += 1
                elif picks[ch] is not None:
                    fp[ch] += 1
    f1s = []
    for ch in range(2):
        prec = tp[ch] / (tp[ch] + fp[ch]) if (tp[ch] + fp[ch]) > 0 else 0
        rec  = tp[ch] / (tp[ch] + fn[ch]) if (tp[ch] + fn[ch]) > 0 else 0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        f1s.append(f1)
    return {"P_F1": f1s[0], "S_F1": f1s[1], "macro_F1": np.mean(f1s)}

# ── main ─────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-chunks", type=str, default=None,
                        help="Path to test chunk dir for accuracy eval")
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--output", type=str, default="output/optimization/quantize_results.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    N = 6000
    results = {}

    # ── CG-GAT Model ────────────────────────────────────────────────────
    print("=== CG-GAT Model ===")
    gat = CG_GAT_Model()
    ckpt = ROOT / "output/step2_v4_bs64/cg_seed456/best_model.pth"
    gat.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    gat.eval()

    x_syn = torch.randn(N, 3)
    env = np.abs(x_syn.numpy()).max(axis=1)
    ei = build_hvg_edges(env)
    batch = torch.zeros(N, dtype=torch.long)

    size_orig = model_size_kb(gat)
    lat_orig = measure_latency(lambda: gat(x_syn, ei, batch), runs=args.runs)
    print(f"  Original:  size={size_orig:.1f} KB, latency={lat_orig['mean_ms']:.2f} ms")

    gat_q = quantize_dynamic(gat)
    size_q = model_size_kb(gat_q)
    lat_q = measure_latency(lambda: gat_q(x_syn, ei, batch), runs=args.runs)
    print(f"  Quantized: size={size_q:.1f} KB, latency={lat_q['mean_ms']:.2f} ms")
    print(f"  Size reduction: {size_orig/size_q:.2f}x")
    print(f"  Speedup: {lat_orig['mean_ms']/lat_q['mean_ms']:.2f}x")

    results["cg_gat"] = {
        "original": {"size_kb": size_orig, **lat_orig},
        "quantized": {"size_kb": size_q, **lat_q},
        "size_ratio": size_orig / size_q,
        "speedup": lat_orig["mean_ms"] / lat_q["mean_ms"],
    }

    # ── CNN Model ───────────────────────────────────────────────────────
    print("\n=== CNN Model ===")
    cnn = CNN1D_Model()
    ckpt_cnn = ROOT / "output/step2_cnn/hvg_seed456/best_model.pth"
    cnn.load_state_dict(torch.load(ckpt_cnn, map_location="cpu", weights_only=True))
    cnn.eval()

    x_cnn = torch.randn(N, 3)
    batch_cnn = torch.zeros(N, dtype=torch.long)
    size_orig_c = model_size_kb(cnn)
    lat_orig_c = measure_latency(lambda: cnn(x_cnn, batch=batch_cnn), runs=args.runs)
    print(f"  Original:  size={size_orig_c:.1f} KB, latency={lat_orig_c['mean_ms']:.2f} ms")

    cnn_q = quantize_dynamic(cnn)
    size_q_c = model_size_kb(cnn_q)
    lat_q_c = measure_latency(lambda: cnn_q(x_cnn, batch=batch_cnn), runs=args.runs)
    print(f"  Quantized: size={size_q_c:.1f} KB, latency={lat_q_c['mean_ms']:.2f} ms")
    print(f"  Size reduction: {size_orig_c/size_q_c:.2f}x")
    print(f"  Speedup: {lat_orig_c['mean_ms']/lat_q_c['mean_ms']:.2f}x")

    results["cnn"] = {
        "original": {"size_kb": size_orig_c, **lat_orig_c},
        "quantized": {"size_kb": size_q_c, **lat_q_c},
        "size_ratio": size_orig_c / size_q_c,
        "speedup": lat_orig_c["mean_ms"] / lat_q_c["mean_ms"],
    }

    # ── Accuracy eval (if data available) ───────────────────────────────
    if args.eval_chunks and os.path.isdir(args.eval_chunks):
        print("\n=== Accuracy evaluation ===")
        for name, model, is_cnn, tr in [
            ("cg_gat", gat, False, 0.60),
            ("cg_gat_q", gat_q, False, 0.60),
            ("cnn", cnn, True, 0.50),
            ("cnn_q", cnn_q, True, 0.50),
        ]:
            acc = eval_accuracy(model, args.eval_chunks, tr, is_cnn=is_cnn)
            if acc:
                print(f"  {name}: {acc}")
                results[name]["accuracy"] = acc

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")

if __name__ == "__main__":
    main()
