"""End-to-end latency per 60-s window on the desktop (CPU and GPU), fast numba HVG.

Same pipelines and scope as measure_pi.py (raw window -> z-score -> HVG -> model -> sigmoid -> argmax;
PhaseNet/EQT: SeisBench classify incl. picking), so the numbers sit next to the Pi table.
    py exp_desktop_latency.py                              # synthetic window, 100 runs
    py exp_desktop_latency.py --waves output/latency_benchmark/replay_windows_500.npy
"""
import argparse, json, platform, time
import numpy as np, torch

N = 6000
CKPT = {"cghvgnet": "output/step2_v4_bs64/cg_seed456/best_model.pth",   # the 0.807 model
        "cnn1d": "output/paperB_fulltrain/cnn_seed456/best_model.pth"}   # eager weights: TorchScript traces are CPU-bound


def make_run(name, dev):
    d = torch.device(dev)
    if name in CKPT:
        from step2a_model_design import CG_GAT_Model, CNN1D_Model
        model = (CNN1D_Model if name == "cnn1d" else CG_GAT_Model)(in_channels=3, out_channels=2)
        model.load_state_dict(torch.load(CKPT[name], map_location="cpu"))
        model = model.to(d).eval()
        from step_latency_rpi import build_hvg_graph
        hvg = []

        def run(wave):
            z = ((wave - wave.mean(0)) / (wave.std(0) + 1e-8)).astype(np.float32)
            with torch.no_grad():
                if name == "cnn1d":
                    logits = model(torch.from_numpy(z).to(d))
                else:
                    t = time.perf_counter()
                    x, e = build_hvg_graph(z)
                    hvg.append((time.perf_counter() - t) * 1000)
                    logits = model(x.to(d), e.to(d), torch.zeros(len(x), dtype=torch.long, device=d))
            torch.sigmoid(logits).cpu().numpy().argmax(0)   # .cpu() syncs the GPU

        run.hvg = hvg
        return run
    import obspy, seisbench.models as sbm
    cls = {"phasenet": sbm.PhaseNet, "eqtransformer": sbm.EQTransformer}[name]
    model = cls.from_pretrained("stead").eval().to(d)

    def run(wave):
        model.classify(obspy.Stream([
            obspy.Trace(wave[:, i].copy(), {"sampling_rate": 100.0, "station": "X", "channel": "HH" + c})
            for i, c in enumerate("ENZ")]))
    run.hvg = []
    return run


def measure(name, dev, waves, runs, warmup):
    run = make_run(name, dev)
    for i in range(warmup):
        run(waves[i % len(waves)])
    run.hvg.clear()
    ms = []
    for i in range(runs):
        t = time.perf_counter()
        run(waves[i % len(waves)])
        ms.append((time.perf_counter() - t) * 1000)
    r = {"mean": float(np.mean(ms)), "std": float(np.std(ms)), "median": float(np.median(ms)),
         "p95": float(np.percentile(ms, 95)), "max": float(np.max(ms)), "runs": len(ms)}
    if run.hvg:
        r["hvg_ms_mean"] = float(np.mean(run.hvg))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--waves")
    ap.add_argument("--out", default="output/latency_benchmark/desktop_fast_hvg.json")
    a = ap.parse_args()
    if a.waves:
        waves = np.load(a.waves).astype(np.float32)
        assert waves.shape[1:] == (N, 3), waves.shape
        runs = len(waves)
    else:
        w = np.random.default_rng(42).normal(0, 0.3, (N, 3)).astype(np.float32)
        w[:, 2] += 5 * np.exp(-0.5 * ((np.arange(N) - 1200) / 20.0) ** 2).astype(np.float32)
        waves, runs = w[None], a.runs
    res = {"input": a.waves or "synthetic", "platform": platform.platform(), "torch": torch.__version__,
           "threads": torch.get_num_threads(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for dev in ("cpu", "cuda"):
        for name in ("cghvgnet", "cnn1d", "phasenet", "eqtransformer"):
            r = res.setdefault(dev, {})[name] = measure(name, dev, waves, runs, a.warmup)
            print(f"{dev:5s} {name:14s} {r['mean']:8.1f} +/- {r['std']:5.1f} ms  median {r['median']:.1f} p95 {r['p95']:.1f}"
                  + (f"  (HVG {r['hvg_ms_mean']:.1f})" if "hvg_ms_mean" in r else ""), flush=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print("saved", a.out)


if __name__ == "__main__":
    main()
