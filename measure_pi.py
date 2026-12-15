"""Peak process RSS and end-to-end latency on a 60-s window, one fresh process per model.

    python3 measure_pi.py                 # all three, writes output/latency_benchmark/pi_rss.json
    python3 measure_pi.py --runs 3        # quick smoke test
"""
import argparse, json, platform, resource, subprocess, sys, time

import numpy as np

MODELS = ("cghvgnet", "cg_dilated", "cnn1d", "phasenet", "eqtransformer")
SCRIPTED = "./output/latency_benchmark/cghvgnet_scripted.pt"
CNN = "./output/latency_benchmark/cnn1d_scripted.pt"  # capacity-matched 1-D CNN
OUT = "./output/latency_benchmark/pi_rss.json"
N = 6000  # 60 s at 100 Hz


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024 if sys.platform == "darwin" else 1024)  # bytes on macOS, KiB on Linux


def throttled():
    """Raspberry Pi under-voltage/throttle flags; 0x0 is a clean run."""
    try:
        return subprocess.check_output(["vcgencmd", "get_throttled"], text=True).strip().split("=")[1]
    except OSError:
        return None


def make_pipeline(name, args):
    """Returns a callable doing one raw [N, 3] window (columns E, N, Z) -> P/S picks."""
    import torch

    if name in ("cghvgnet", "cg_dilated", "cnn1d"):
        model = torch.jit.load(CNN if name == "cnn1d" else args.scripted, map_location="cpu").eval()
        if name == "cghvgnet":
            from step_latency_rpi import build_hvg_graph  # numba HVG builder

        def build(z):
            if name == "cghvgnet":
                return build_hvg_graph(z)
            # fixed offsets (1, 18): the edge-budget-matched dilated control of graph_variants.py
            i = np.concatenate([np.arange(N - d) for d in (1, 18)])
            j = np.concatenate([np.arange(d, N) for d in (1, 18)])
            e = np.stack([np.r_[i, j], np.r_[j, i]])
            return torch.from_numpy(z), torch.from_numpy(e[:, np.lexsort((e[1], e[0]))])

        def run(wave):
            z = ((wave - wave.mean(0)) / (wave.std(0) + 1e-8)).astype(np.float32)
            with torch.no_grad():
                if name == "cnn1d":
                    logits = model(torch.from_numpy(z))
                else:
                    x, edges = build(z)
                    logits = model(x, edges, torch.zeros(len(x), dtype=torch.long))
            prob = torch.sigmoid(logits).numpy()
            prob.argmax(0)

        return run

    import obspy
    import seisbench.models as sbm

    cls = {"phasenet": sbm.PhaseNet, "eqtransformer": sbm.EQTransformer}[name]
    model = cls.from_pretrained(args.weights).eval()
    def run(wave):  # SeisBench pre-processing, windowing, picking
        model.classify(obspy.Stream([
            obspy.Trace(wave[:, i].copy(), {"sampling_rate": 100.0, "station": "X", "channel": "HH" + c})
            for i, c in enumerate("ENZ")
        ]))

    return run


def measure(name, args):
    import torch

    if args.waves:  # recorded windows, replayed one at a time
        waves = np.load(args.waves).astype(np.float32)
        assert waves.shape[1:] == (N, 3), waves.shape
    else:
        wave = np.random.default_rng(42).normal(0, 0.3, (N, 3)).astype(np.float32)
        wave[:, 2] += 5 * np.exp(-0.5 * ((np.arange(N) - 1200) / 20.0) ** 2).astype(np.float32)
        waves = wave[None]

    run = make_pipeline(name, args)
    loaded = peak_rss_mb()
    for i in range(args.warmup):
        run(waves[i % len(waves)])
    ms = []
    for i in range(len(waves) if args.waves else args.runs):
        w = waves[i % len(waves)]
        t = time.perf_counter()
        run(w)
        ms.append((time.perf_counter() - t) * 1000)
    return {
        "latency_ms_mean": float(np.mean(ms)),
        "latency_ms_std": float(np.std(ms)),
        "latency_ms_p95": float(np.percentile(ms, 95)),
        "latency_ms_max": float(np.max(ms)),
        "rss_loaded_mb": loaded,      # interpreter + libraries + weights
        "rss_peak_mb": peak_rss_mb(),  # the number to report
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "runs": len(ms),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, help="internal: measure one model in this process")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--weights", default="stead")
    ap.add_argument("--scripted", default=SCRIPTED)
    ap.add_argument("--waves", help=".npy [K, 6000, 3] recorded windows; each is processed once")
    args = ap.parse_args()

    if args.model:
        print(json.dumps(measure(args.model, args)))
        return

    results = {"input": args.waves or "synthetic", "throttled_before": throttled(),
               "platform": platform.platform(), "window_samples": N, "weights": args.weights}
    for name in MODELS:
        p = subprocess.run([sys.executable, __file__, "--model", name, *sys.argv[1:]],
                           stdout=subprocess.PIPE, text=True)
        if p.returncode:
            sys.exit(f"{name} failed (see the error above)")
        r = results[name] = json.loads(p.stdout.splitlines()[-1])
        assert r["rss_peak_mb"] >= r["rss_loaded_mb"] > 10, "RSS unit looks wrong"
        print(f"{name:14s} {r['latency_ms_mean']:8.1f} +/- {r['latency_ms_std']:5.1f} ms   "
              f"peak RSS {r['rss_peak_mb']:6.1f} MB (loaded {r['rss_loaded_mb']:.1f})")
    results["throttled_after"] = throttled()
    out = OUT.replace("pi_rss", "pi_replay") if args.waves else OUT
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("saved", out, "throttled:", results["throttled_before"], results["throttled_after"])


if __name__ == "__main__":
    main()
