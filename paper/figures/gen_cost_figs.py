"""Cost figures of Paper B from the measurement JSON/CSV files (run from the repo root):
    uv run --no-project --with numpy --with matplotlib paper/paper-B/figures/gen_cost_figs.py
"""
import csv, json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

L = "output/latency_benchmark/"; E = "output/paperB_eval/"; OUT = "paper/paper-B/figures/"
dv = json.load(open(L + "desktop_variants.json"))["cpu"]
dr = json.load(open(L + "desktop_fast_hvg_replay.json"))["cpu"]
f1 = {r["variant"]: float(r["macro_mean"]) for r in csv.DictReader(open(E + "out_cg/variant_mean_std.csv"))}
f1["cnn"] = float(next(csv.DictReader(open(E + "out_cnn/variant_mean_std.csv")))["macro_mean"])
f1.update(phasenet=0.947, eqt=0.980)          # step21 protocol (pretrained, val-selected threshold)

names = {"hvg": "HVG", "fixed": "fixed (1,18)", "dilated": "dilated", "fc6": "FC-6"}
fkey = {"hvg": "hvg", "fixed": "dilated_matched", "dilated": "dilated", "fc6": "fc6"}
cnn_ms = dr["cnn1d"]["mean"]

# 1. inference time vs edge count
fig, ax = plt.subplots(figsize=(6, 4.2))
x = np.array([dv[k]["undirected_edges_mean"] for k in names]) / 1000
y = np.array([dv[k]["infer_ms"] for k in names])
m, c = np.polyfit(x, y, 1)
xs = np.linspace(0, 38, 2); ax.plot(xs, m * xs + c, "--", c="gray", label=f"fit: {m:.2f} ms per 1,000 edges + {c:.1f} ms")
ax.scatter(x, y, c="C0", zorder=3)
off = {"hvg": (-1.0, -4.0, "right"), "fixed": (1.0, 1.5, "left"),            # label offsets keep the paired points apart
       "dilated": (-1.0, 3.5, "right"), "fc6": (-1.0, -6.0, "right")}
for k, xi, yi in zip(names, x, y):
    dx, dy, ha = off[k]
    ax.annotate(names[k], (xi, yi), (xi + dx, yi + dy), fontsize=8, ha=ha)
ax.scatter([0], [cnn_ms], marker="^", c="C3", zorder=3); ax.annotate("1-D CNN", (0, cnn_ms), (1, cnn_ms + 2), fontsize=8)
ax.set_xlabel("Undirected edges per trace (thousands)"); ax.set_ylabel("CPU inference time (ms)")
ax.set_xlim(-1, 39); ax.set_ylim(0, 68); ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.savefig(OUT + "fig_edge_scaling.pdf", bbox_inches="tight"); fig.savefig(OUT + "fig_edge_scaling.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# 2. breakdown
fig, ax = plt.subplots(figsize=(6.5, 4))
labs = [names[k] for k in names] + ["1-D CNN"]
g = [dv[k]["graph_ms"] for k in names] + [0]; i = [dv[k]["infer_ms"] for k in names] + [cnn_ms]
ax.bar(labs, g, color="C0", label="graph construction"); ax.bar(labs, i, bottom=g, color="C3", label="network inference")
for j, (a, b) in enumerate(zip(g, i)):
    ax.text(j, a + b + 1, f"{a + b:.1f}", ha="center", fontsize=8)
ax.set_ylabel("CPU latency per window (ms)"); ax.legend(frameon=False); ax.margins(y=0.12)
fig.savefig(OUT + "fig_latency_breakdown.pdf", bbox_inches="tight"); fig.savefig(OUT + "fig_latency_breakdown.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# 3. cost-accuracy
fig, ax = plt.subplots(figsize=(6.5, 4.4))
pts = [(names[k], dv[k]["total_ms"], f1[fkey[k]], "o") for k in names] + [
    ("1-D CNN", cnn_ms, f1["cnn"], "o"), ("PhaseNet", dr["phasenet"]["mean"], f1["phasenet"], "s"),
    ("EQTransformer", dr["eqtransformer"]["mean"], f1["eqt"], "s")]
for lab, t, f, mk in pts:
    ax.scatter(t, f, marker=mk, c="C0" if mk == "o" else "C1", s=45, zorder=3)
    ax.annotate(lab, (t, f), (t + 1.2, f - 0.012), fontsize=8)
ax.set_xlabel("End-to-end CPU latency per window (ms)"); ax.set_ylabel("Macro-F1 (n = 9,925)")
ax.set_xlim(0, 75); ax.set_ylim(0.75, 1.0)
fig.savefig(OUT + "fig_cost_accuracy.pdf", bbox_inches="tight"); fig.savefig(OUT + "fig_cost_accuracy.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("fit", round(m, 2), round(c, 1), {k: round(dv[k]["undirected_edges_mean"]) for k in names})
