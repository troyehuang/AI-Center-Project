"""
generate_figure.py — WBF results figure, exact_reproduce environment
(rfdetr==1.1.0, transformers==4.51.1 — the environment that reproduces
the original Table 2 RF-DETR baseline, TP=285/FP=97/FN=81/F1=0.7621).

Outputs: wbf_results_figure.pdf  +  wbf_results_figure.png
Run from the exact_reproduce/ folder:
    python generate_figure.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import json
from pathlib import Path

HERE = Path(__file__).parent

with open(HERE / "results" / "wbf_threshold_sweep_valid.json") as f:
    _sweep_data = json.load(f)
SWEEP_TAUS = [row["tau"] for row in _sweep_data["sweep"]]
SWEEP_F1S  = [row["f1"]  for row in _sweep_data["sweep"]]
BEST       = _sweep_data["best"]

plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        10,
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.spines.top":  False,
    "axes.spines.right":False,
})

C = {
    "yolo":   "#1e8449",
    "rfdetr": "#1a5276",
    "wbf":    "#6c3483",
    "thresh": "#922b21",
    "tp":     "#2ecc71",
    "fp":     "#e74c3c",
    "fn":     "#f39c12",
}

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.2))
fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.18, wspace=0.32)

# ══════════════════════════════════════════════════════════════════════════
# PANEL A · F1 vs fusion threshold (validation set)
# ══════════════════════════════════════════════════════════════════════════
ax_a.plot(SWEEP_TAUS, SWEEP_F1S, "-",
          color=C["wbf"], lw=2.0,
          label="WBF ensemble")
ax_a.scatter([BEST["tau"]], [BEST["f1"]],
             color=C["thresh"], s=110, zorder=5,
             label=rf"$\tau^*={BEST['tau']:.2f}$  (F1 = {BEST['f1']:.3f})")
ax_a.axhline(0.7601, color=C["yolo"],   ls="--", lw=1.5,
             label="YOLO baseline (0.760)")
ax_a.axhline(0.7620, color=C["rfdetr"], ls="--", lw=1.5,
             label="RF-DETR baseline (0.762)")

ax_a.set_xlabel("Fusion threshold τ",  fontsize=11)
ax_a.set_ylabel("F1 Score",            fontsize=11)
ax_a.set_title("(a) Validation F1 vs. Fusion Threshold",
               fontweight="bold", fontsize=11)
ax_a.set_xlim(0.25, 0.75)
ax_a.set_xticks(np.arange(0.25, 0.76, 0.05))
ax_a.set_ylim(0.74, 0.80)
ax_a.legend(fontsize=8, loc="lower left", framealpha=0.9)
ax_a.grid(True, alpha=0.35)

# ══════════════════════════════════════════════════════════════════════════
# PANEL B · TP / FP / FN — validation set (τ = 0.55, same eval pipeline)
# ══════════════════════════════════════════════════════════════════════════
labels  = ["YOLO\nbaseline", "RF-DETR\nbaseline", "WBF Ensemble\n(τ = 0.55)"]
tp_vals = [282, 285, BEST["TP"]]
fp_vals = [94,  97,  BEST["FP"]]
fn_vals = [84,  81,  BEST["FN"]]

x  = np.arange(len(labels))
bw = 0.22

b_tp = ax_b.bar(x - bw, tp_vals, bw, label="TP", color=C["tp"],
                edgecolor="white", linewidth=0.8)
b_fp = ax_b.bar(x,       fp_vals, bw, label="FP", color=C["fp"],
                edgecolor="white", linewidth=0.8)
b_fn = ax_b.bar(x + bw,  fn_vals, bw, label="FN", color=C["fn"],
                edgecolor="white", linewidth=0.8)

for bars in (b_tp, b_fp, b_fn):
    for bar in bars:
        h = bar.get_height()
        ax_b.text(bar.get_x() + bar.get_width() / 2, h + 1.5,
                  str(int(h)), ha="center", va="bottom",
                  fontsize=8.0, color="#333")

ax_b.set_xticks(x)
ax_b.set_xticklabels(labels, fontsize=9.5)
ax_b.set_ylabel("Count",     fontsize=11)
ax_b.set_title("(b) Detection Counts (IoU@0.5)",
               fontweight="bold", fontsize=11)
ax_b.legend(fontsize=9, loc="upper right")
ax_b.set_ylim(0, 320)
ax_b.grid(True, alpha=0.3, axis="y")

fig.suptitle(
    "Weighted Box Fusion of YOLOv12m and RF-DETR",
    fontsize=12.5, fontweight="bold",
)

for ext in ("pdf", "png"):
    out = HERE / "results" / f"wbf_results_figure.{ext}"
    plt.savefig(out, bbox_inches="tight", dpi=180)
    print(f"[saved] {out}")

plt.close()
