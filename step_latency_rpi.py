"""
step_latency_rpi.py — Raspberry Pi / CPU-only benchmark
ใช้ TorchScript model (ไม่ต้องการ torch_geometric หรือ ts2vg)
HVG construction ใช้ fast HVG (numba) — ต้องใช้ RPi OS 64-bit

Dependencies:
  pip install torch numpy numba

Files ที่ต้องคัดลอกมาบน RPi:
  output/latency_benchmark/cghvgnet_scripted.pt   ← TorchScript model
  step_latency_rpi.py                              ← script นี้

Usage:
  python step_latency_rpi.py
  python step_latency_rpi.py --scripted /path/to/cghvgnet_scripted.pt
  python step_latency_rpi.py --chunk /path/to/chunk_0000.pkl

Output:
  latency_rpi_fasthvg_results.json
"""

import sys, os, gc, time, json, tracemalloc, argparse, platform
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from numba import njit

try:
    import torch
    TORCH_VERSION = torch.__version__
except ImportError:
    print("ERROR: torch ไม่ได้ติดตั้ง  →  pip install torch")
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_SCRIPTED = "./output/latency_benchmark/cghvgnet_scripted.pt"
N_WARMUP  = 10
N_RUNS    = 100
TRACE_LEN = 6000   # 60 s × 100 Hz


# ─────────────────────────────────────────────────────────────────────────────
# Fast HVG  (numba, O(N) monotone-stack) — kernel จาก HVG-GAT-V5-dual/fast_hvg.py
# ผลตรงกับ ts2vg ทุก bit: ค่าเท่ากันบังกัน, เรียง (src asc, dst asc)
# ─────────────────────────────────────────────────────────────────────────────
@njit(cache=True)
def _hvg_csr(x):
    """x [n] -> (row_ptr [n+1], col [2m]) bidirectional HVG, each row sorted asc"""
    n = x.shape[0]
    pi = np.empty(2 * n, np.int64)          # undirected pairs i<j, found in j order
    pj = np.empty(2 * n, np.int64)          # (m <= 2n: one push + one pop per sample)
    stack = np.empty(n, np.int64)
    top = -1
    m = 0
    for j in range(n):
        while top >= 0 and x[stack[top]] < x[j]:
            pi[m] = stack[top]
            pj[m] = j
            m += 1
            top -= 1
        if top >= 0:
            pi[m] = stack[top]
            pj[m] = j
            m += 1
            if x[stack[top]] == x[j]:       # equal height blocks everything behind it
                top -= 1
        top += 1
        stack[top] = j

    n_left = np.zeros(n, np.int64)          # neighbours with smaller index
    n_right = np.zeros(n, np.int64)
    for e in range(m):
        n_left[pj[e]] += 1
        n_right[pi[e]] += 1
    row_ptr = np.zeros(n + 1, np.int64)
    for u in range(n):
        row_ptr[u + 1] = row_ptr[u] + n_left[u] + n_right[u]

    col = np.empty(2 * m, np.int64)
    # left neighbours of j are popped nearest-first (descending) -> fill backwards;
    # right neighbours of i arrive with increasing j (ascending) -> fill forwards
    left_pos = row_ptr[:n] + n_left - 1
    right_pos = row_ptr[:n] + n_left
    for e in range(m):
        i, j = pi[e], pj[e]
        col[left_pos[j]] = i
        left_pos[j] -= 1
        col[right_pos[i]] = j
        right_pos[i] += 1
    return row_ptr, col


def build_hvg_graph(waveform: np.ndarray):
    """
    waveform : [N, 3] float32 (z-score normalised)
    returns  : x [N, 3] tensor,  edge_index [2, 2E] tensor (undirected)
    """
    # Combined visibility signal: max absolute amplitude across channels
    combined = np.max(np.abs(waveform), axis=1)

    row_ptr, col = _hvg_csr(combined)
    src = np.repeat(np.arange(len(combined), dtype=np.int64), np.diff(row_ptr))

    x = torch.tensor(waveform, dtype=torch.float32)
    return x, torch.from_numpy(np.stack([src, col]))


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark helpers
# ─────────────────────────────────────────────────────────────────────────────
def bench_fn(fn, n_warmup, n_runs):
    for _ in range(n_warmup):
        fn()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    return {
        "mean_ms": float(np.mean(t)),
        "std_ms":  float(np.std(t)),
        "min_ms":  float(np.min(t)),
        "p50_ms":  float(np.percentile(t, 50)),
        "p95_ms":  float(np.percentile(t, 95)),
        "max_ms":  float(np.max(t)),
        "n_runs":  n_runs,
    }


def peak_cpu_memory_mb(fn):
    gc.collect()
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1024 / 1024


def decode_peak(prob, threshold=0.3):
    idx = int(np.argmax(prob))
    return idx if prob[idx] >= threshold else None


# ─────────────────────────────────────────────────────────────────────────────
# Sample data loader
# ─────────────────────────────────────────────────────────────────────────────
def load_sample(chunk_path=None):
    """โหลด waveform: จาก pkl ถ้าระบุ ไม่อย่างนั้นสร้าง synthetic"""
    if chunk_path and os.path.exists(chunk_path):
        import pickle
        with open(chunk_path, "rb") as f:
            records = pickle.load(f)
        for rec in records:
            if rec.get("p_sample") and rec.get("s_sample"):
                waveform = rec["x"].numpy()
                print(f"  Real data: {rec['trace_name']}  N={waveform.shape[0]}")
                return waveform
    # Synthetic: Gaussian noise + spike at sample 1200 (simulates P-wave onset)
    np.random.seed(42)
    waveform = (np.random.randn(TRACE_LEN, 3) * 0.3).astype(np.float32)
    spike = np.exp(-0.5 * ((np.arange(TRACE_LEN) - 1200) / 20.0) ** 2).astype(np.float32)
    waveform[:, 0] += spike * 5.0
    print(f"  Synthetic waveform  N={TRACE_LEN}, spike@sample 1200")
    return waveform


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main(args):
    results = {}

    # ── System info ──────────────────────────────────────────────────────────
    sysinfo = {
        "platform":  platform.platform(),
        "processor": platform.processor() or "unknown",
        "python":    sys.version.split()[0],
        "torch":     TORCH_VERSION,
        "cpu_count": os.cpu_count(),
        "device":    "CPU only (RPi mode)",
    }
    try:                # RPi-specific model name from /proc/cpuinfo
        with open("/proc/cpuinfo") as f:
            for line in f:
                k, _, v = line.partition(":")
                k = k.strip()
                if k in ("Model", "Hardware", "model name") and k not in sysinfo:
                    sysinfo[k] = v.strip()
    except Exception:
        pass

    print("\n[System]")
    for k, v in sysinfo.items():
        print(f"  {k}: {v}")
    results["system"] = sysinfo

    # ── Load TorchScript model ───────────────────────────────────────────────
    print(f"\n[1] Load TorchScript model: {args.scripted}")
    if not os.path.exists(args.scripted):
        print(f"  ERROR: ไม่พบ {args.scripted}")
        print("  สร้างโดย: รัน python step_latency_benchmark.py บนเครื่อง GPU")
        sys.exit(1)

    model = torch.jit.load(args.scripted, map_location="cpu")
    model.eval()
    pt_mb = os.path.getsize(args.scripted) / 1024 / 1024
    print(f"  OK  size={pt_mb:.3f} MB")
    results["model"] = {"scripted_path": args.scripted, "scripted_size_mb": round(pt_mb, 3)}

    # ── Load sample waveform + pre-build graph ───────────────────────────────
    print("\n[2] Prepare sample waveform ...")
    waveform = load_sample(args.chunk)
    N = waveform.shape[0]

    print("  Building HVG (first time, not timed) ...")
    x_pre, ei_pre = build_hvg_graph(waveform)
    n_edges = ei_pre.shape[1]
    print(f"  Graph: N={N} nodes, E={n_edges} edges")
    results["graph_info"] = {"N": N, "E": int(n_edges), "hvg": "fast_hvg (numba)"}

    batch_pre = torch.zeros(N, dtype=torch.long)

    # ── [3] HVG construction benchmark ──────────────────────────────────────
    print("\n[3] HVG construction benchmark (fast HVG / numba, CPU) ...")

    def do_hvg():
        build_hvg_graph(waveform)

    hvg_stats = bench_fn(do_hvg, N_WARMUP, N_RUNS)
    print(f"  HVG: {hvg_stats['mean_ms']:.2f} +/- {hvg_stats['std_ms']:.2f} ms  "
          f"(p95={hvg_stats['p95_ms']:.2f} ms,  N={N_RUNS})")
    results["hvg_construction_cpu"] = hvg_stats

    # ── [4] Model inference benchmark (pre-built graph, CPU, batch=1) ────────
    print("\n[4] CG-HVGNet inference benchmark (pre-built graph, CPU) ...")

    def do_inference():
        with torch.no_grad():
            model(x_pre, ei_pre, batch_pre)

    inf_stats = bench_fn(do_inference, N_WARMUP, N_RUNS)
    print(f"  Inference: {inf_stats['mean_ms']:.2f} +/- {inf_stats['std_ms']:.2f} ms  "
          f"(p95={inf_stats['p95_ms']:.2f} ms,  N={N_RUNS})")
    results["cghvgnet_inference_cpu"] = inf_stats

    # ── [5] Total pipeline: HVG + inference + sigmoid + peak detect ──────────
    print("\n[5] Total pipeline benchmark (HVG + inference + peak detection) ...")

    def do_pipeline():
        x_b, ei_b = build_hvg_graph(waveform)
        b_b = torch.zeros(x_b.shape[0], dtype=torch.long)
        with torch.no_grad():
            logits = model(x_b, ei_b, b_b)
        prob = torch.sigmoid(logits).numpy()
        decode_peak(prob[:, 0])
        decode_peak(prob[:, 1])

    pipe_stats = bench_fn(do_pipeline, N_WARMUP, N_RUNS)
    print(f"  Pipeline: {pipe_stats['mean_ms']:.2f} +/- {pipe_stats['std_ms']:.2f} ms  "
          f"(p95={pipe_stats['p95_ms']:.2f} ms,  N={N_RUNS})")
    results["cghvgnet_pipeline_cpu"] = pipe_stats

    hvg_ms  = hvg_stats["mean_ms"]
    inf_ms  = inf_stats["mean_ms"]
    pipe_ms = pipe_stats["mean_ms"]
    overhead = pipe_ms - hvg_ms - inf_ms
    print(f"  Breakdown: HVG={hvg_ms:.1f} + Inference={inf_ms:.1f} + overhead={overhead:.1f} ms")
    results["pipeline_breakdown_ms"] = {
        "hvg":      round(hvg_ms, 2),
        "inference": round(inf_ms, 2),
        "overhead":  round(overhead, 2),
        "total":     round(pipe_ms, 2),
    }

    # ── [6] Memory footprint ─────────────────────────────────────────────────
    print("\n[6] Memory footprint ...")
    cpu_mem_inf  = peak_cpu_memory_mb(do_inference)
    cpu_mem_pipe = peak_cpu_memory_mb(do_pipeline)
    print(f"  Peak RAM (inference only): {cpu_mem_inf:.2f} MB")
    print(f"  Peak RAM (full pipeline):  {cpu_mem_pipe:.2f} MB")
    results["cghvgnet_peak_cpu_ram_mb"]          = round(cpu_mem_inf, 3)
    results["cghvgnet_peak_cpu_ram_pipeline_mb"] = round(cpu_mem_pipe, 3)

    # ── [7] seisbench baselines (optional) ──────────────────────────────────
    if args.seisbench:
        print("\n[7] seisbench baselines (PhaseNet + EQTransformer, CPU) ...")
        try:
            import seisbench.models as sbm

            LEN_PHASENET = 3001   # 30 s @ 100 Hz + 1
            LEN_EQT      = 6000   # 60 s @ 100 Hz

            for name, loader, seq_len in [
                ("phasenet",      lambda: sbm.PhaseNet.from_pretrained("original"),      LEN_PHASENET),
                ("eqtransformer", lambda: sbm.EQTransformer.from_pretrained("original"), LEN_EQT),
            ]:
                print(f"\n  [{name}] loading ...")
                sb_model = loader()
                sb_model.eval()

                n_p  = sum(p.numel() for p in sb_model.parameters())
                r_mb = sum(p.numel() * p.element_size() for p in sb_model.parameters()) / 1024 / 1024
                print(f"    params={n_p:,}   model RAM~{r_mb:.2f} MB")

                x_in = torch.randn(1, 3, seq_len, dtype=torch.float32)

                def _do_sb(m=sb_model, x=x_in):
                    with torch.no_grad():
                        m(x)

                sb_stats = bench_fn(_do_sb, N_WARMUP, N_RUNS)
                print(f"    Inference CPU: {sb_stats['mean_ms']:.2f} +/- {sb_stats['std_ms']:.2f} ms  "
                      f"(p95={sb_stats['p95_ms']:.2f} ms,  N={N_RUNS})")

                sb_ram = peak_cpu_memory_mb(lambda m=sb_model, x=x_in: m(x) if False else _do_sb())
                print(f"    Peak RAM:      {sb_ram:.2f} MB")

                results[f"{name}_inference_cpu"] = sb_stats
                results[f"{name}_model"] = {
                    "parameters":   n_p,
                    "model_ram_mb": round(r_mb, 3),
                    "peak_ram_mb":  round(sb_ram, 3),
                }

        except ImportError:
            print("  seisbench ไม่ได้ติดตั้ง  →  pip install seisbench")
            print("  หรือ: pip install seisbench --extra-index-url https://pypi.org/simple")
        except Exception as e:
            print(f"  seisbench benchmark ล้มเหลว: {e}")
    else:
        print("\n[7] ข้าม seisbench baselines  (เพิ่ม --seisbench เพื่อรัน)")

    # ── [8] Summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("SUMMARY  (Raspberry Pi 4B — CPU only, batch=1)")
    print("=" * 62)
    m = results.get("system", {}).get("Model", "")
    if m:
        print(f"  Device:           {m}")
    print(f"  TorchScript size: {pt_mb:.3f} MB")
    print(f"  Graph (E):        {n_edges} edges")
    print(f"  HVG build:        {hvg_ms:.1f} ms/trace")
    print(f"  GATv2 inference:  {inf_ms:.1f} ms/trace")
    print(f"  Total pipeline:   {pipe_ms:.1f} ms/trace")
    print(f"  Peak RAM (pipe):  {cpu_mem_pipe:.2f} MB")
    if "phasenet_inference_cpu" in results:
        pn = results["phasenet_inference_cpu"]["mean_ms"]
        print(f"  PhaseNet CPU:     {pn:.1f} ms/trace")
    if "eqtransformer_inference_cpu" in results:
        eq = results["eqtransformer_inference_cpu"]["mean_ms"]
        print(f"  EQTransformer CPU:{eq:.1f} ms/trace")
    print("=" * 62)

    # ── Save ─────────────────────────────────────────────────────────────────
    # เก็บไว้ในโฟลเดอร์เดียวกับ scripted model (default: output/latency_benchmark/)
    if args.out:
        out_path = args.out
    else:
        out_dir = os.path.dirname(args.scripted) or "output/latency_benchmark"
        out_path = os.path.join(out_dir, "latency_rpi_fasthvg_results.json")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved -> {out_path}")
    print("Copy this JSON back to the GPU machine to merge with main results.")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CG-HVGNet RPi Latency Benchmark")
    parser.add_argument("--scripted", default=DEFAULT_SCRIPTED,
                        help="path of TorchScript .pt  (default: %(default)s)")
    parser.add_argument("--chunk", default=None,
                        help="path of test .pkl chunk  (default: use synthetic waveform)")
    parser.add_argument("--seisbench", action="store_true",
                        help="เพิ่ม PhaseNet + EQTransformer benchmark (ต้อง pip install seisbench)")
    parser.add_argument("--out", default=None,
                        help="output json path (default: <scripted dir>/latency_rpi_fasthvg_results.json)")
    args = parser.parse_args()
    main(args)
