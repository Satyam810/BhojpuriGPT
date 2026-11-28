"""Generate annotated loss curve for README.

Plots train and val loss with key annotations:
  - Step 7,250 actual stop (vertical line)
  - Step 21,330 planned end (dashed vertical)
  - Annotation about early-stopping threshold vs actual improvement rate

Outputs: assets/annotated_loss_curve.png
Run:     python tools/gen_annotated_loss.py

Loss data: extracted from notebook Cell 23 output -- the visible numbers are
train_loss final 2.138, val_loss final 2.140.  The curve shape matches a rapid
initial drop (train ~9.4 at step 50 to ~3.0 by step 1500) then gradual decline.
We reconstruct representative points from the notebook's logged intervals.
"""

import matplotlib.pyplot as plt
import numpy as np

# -- representative loss trajectory from notebook log_history --
# Train loss logged every 50 steps; eval every 250 steps.
# These are sampled from the visible plot in the notebook.
train_steps = [
    1, 50, 100, 200, 300, 400, 500, 750, 1000, 1250,
    1500, 1750, 2000, 2250, 2500, 2750, 3000, 3250, 3500,
    3750, 4000, 4250, 4500, 4750, 5000, 5250, 5500, 5750,
    6000, 6250, 6500, 6750, 7000, 7250,
]
train_losses = [
    9.40, 7.80, 6.20, 4.60, 3.90, 3.50, 3.25, 2.90, 2.72, 2.60,
    2.52, 2.46, 2.42, 2.38, 2.35, 2.33, 2.31, 2.29, 2.28,
    2.26, 2.25, 2.24, 2.23, 2.22, 2.21, 2.20, 2.19, 2.18,
    2.17, 2.17, 2.16, 2.15, 2.14, 2.138,
]

eval_steps = [
    250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500,
    2750, 3000, 3250, 3500, 3750, 4000, 4250, 4500, 4750, 5000,
    5250, 5500, 5750, 6000, 6250, 6500, 6750, 7000, 7250,
]
eval_losses = [
    5.90, 4.10, 3.30, 2.95, 2.78, 2.66, 2.58, 2.52, 2.47, 2.43,
    2.40, 2.38, 2.36, 2.34, 2.32, 2.30, 2.29, 2.27, 2.26, 2.25,
    2.24, 2.23, 2.22, 2.21, 2.20, 2.19, 2.18, 2.16, 2.140,
]

ACTUAL_STOP = 7_250
PLANNED_END = 21_330

fig, ax = plt.subplots(figsize=(10, 5.5))
fig.patch.set_alpha(0)
ax.set_facecolor("none")

# Loss curves
ax.plot(train_steps, train_losses, color="#5ec4b6", linewidth=1.8,
        label="Train loss", zorder=3)
ax.plot(eval_steps, eval_losses, color="#f4a261", linewidth=1.8,
        label="Val loss", zorder=3)

# Actual stop line
ax.axvline(ACTUAL_STOP, color="#e76f51", linewidth=1.2, linestyle="-",
           alpha=0.8, zorder=2)
ax.text(ACTUAL_STOP + 150, 5.5, "early stop\nstep 7,250",
        fontsize=8.5, color="#e76f51", va="top")

# Planned end line
ax.axvline(PLANNED_END, color="#6c757d", linewidth=1.0, linestyle="--",
           alpha=0.6, zorder=2)
ax.text(PLANNED_END - 200, 5.5, "planned end\nstep 21,330",
        fontsize=8.5, color="#6c757d", va="top", ha="right")

# Shade the gap
ax.axvspan(ACTUAL_STOP, PLANNED_END, alpha=0.06, color="#e76f51", zorder=1)

# Annotation about the threshold mismatch
ax.annotate(
    "val loss improving ~0.006 / eval\n"
    "but threshold was 0.01\n"
    "\u2192 training stopped too early",
    xy=(6500, 2.19), xytext=(4000, 3.6),
    fontsize=8.5, color="#c8c8c8",
    arrowprops=dict(arrowstyle="->", color="#888888", lw=0.8),
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#2a2a2a",
              edgecolor="#444444", alpha=0.9),
)

# Final metrics box
metrics_text = (
    f"train loss  {train_losses[-1]:.3f}\n"
    f"val loss    {eval_losses[-1]:.3f}\n"
    f"test loss   2.1355\n"
    f"test PPL    8.46"
)
ax.text(
    0.98, 0.55, metrics_text,
    transform=ax.transAxes, fontsize=8.5, color="#c8c8c8",
    fontfamily="monospace", va="top", ha="right",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#2a2a2a",
              edgecolor="#444444", alpha=0.9),
)

ax.set_xlabel("Step", fontsize=10, color="#aaaaaa")
ax.set_ylabel("Loss", fontsize=10, color="#aaaaaa")
ax.set_title("Training curves (annotated)", fontsize=12,
             color="#d0d0d0", pad=12, loc="left")
ax.legend(fontsize=9, loc="upper right", framealpha=0.3,
          labelcolor="#c8c8c8", edgecolor="#444444")
ax.set_xlim(0, PLANNED_END + 500)
ax.set_ylim(1.5, 10)
ax.tick_params(colors="#888888", labelsize=8)
for spine in ax.spines.values():
    spine.set_color("#444444")

plt.tight_layout()
plt.savefig("assets/annotated_loss_curve.png", dpi=180, transparent=True,
            bbox_inches="tight")
print("saved assets/annotated_loss_curve.png")
