# What Does a Graph Neural Network Cost on an Embedded Processor?

Companion code and measurement data for:

> D. Vongpramate and J. Janruang, "What Does a Graph Neural Network Cost on an
> Embedded Processor? A Case Study of Visibility-Graph Seismic Phase Picking,"
> submitted to *Neurocomputing*, 2026.

## Repository structure

```
├── step2a_model_design.py        # CG_GAT_Model and CNN1D_Model definitions
├── graph_variants.py             # Graph topology definitions (HVG, fixed, dilated, FC-6, sparse)
├── exp_desktop_latency.py        # Desktop CPU/GPU latency benchmark
├── exp_desktop_variants.py       # Desktop latency by graph variant (500 replay windows)
├── exp_edge_budget.py            # Edge-budget reduction on Raspberry Pi
├── exp_quantize.py               # INT8 dynamic quantization latency
├── exp_quantize_acc.py           # INT8 quantization accuracy evaluation
├── measure_pi.py                 # Raspberry Pi latency and RSS measurement
├── step_latency_rpi.py           # Numba HVG kernel and Pi benchmark utilities
├── scripts/
│   ├── profile_ops.py            # Per-operator torch.profiler on Pi
│   ├── quant_engine.py           # INT8 engine comparison (onednn vs qnnpack)
│   └── perf_run.py               # perf stat hardware-counter wrapper
├── paper/figures/
│   └── gen_cost_figs.py          # Generate paper figures from JSON results
└── output/                       # Measurement results (JSON, CSV, logs)
    ├── latency_benchmark/        # Desktop and Pi latency data
    ├── paperB_eval/              # Accuracy evaluation (variant_mean_std.csv)
    └── optimization/pi_profile/  # Profiler and perf stat results
```

## Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.0
- PyTorch Geometric
- NumPy, Numba, SeisBench
- STEAD dataset (for accuracy evaluation): https://github.com/smousavi05/STEAD

## Trained weights

Checkpoints are not included in this repository due to size.
The GATv2 model (`cg_seed456`) and CNN model (`cnn_seed456`) can be
reproduced using the training code in the companion structural-analysis
repository.

## Hardware

- Desktop: AMD Ryzen 5 5600X, NVIDIA RTX 3090, 64 GB RAM
- Embedded: Raspberry Pi 4B (Cortex-A72, 4 GB RAM, Raspberry Pi OS Bookworm)

## License

MIT
