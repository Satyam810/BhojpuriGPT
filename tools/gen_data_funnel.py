"""Generate the data-cleaning funnel chart for README.

Outputs: assets/data_funnel.png
Run:     python tools/gen_data_funnel.py
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# -- verified counts from notebook cells 9-13 --
stages = [
    ("Raw corpus",           386_032),
    ("Quality filter",       357_651),
    ("Repetition filter",    357_246),
    ("Length outliers",       355_459),
    ("Exact dedup",          355_125),
    ("MinHash near-dedup",   344_299),
    ("Train split (90 %)",   309_869),
]

labels = [s[0] for s in stages]
counts = [s[1] for s in stages]
max_c = counts[0]

# Palette: muted teal gradient, darkening as the funnel narrows
colors = [
    "#5ec4b6", "#4fb8ab", "#40ac9f",
    "#33a094", "#279488", "#1c887d", "#127c72",
]

fig, ax = plt.subplots(figsize=(9, 5))
fig.patch.set_alpha(0)
ax.set_facecolor("none")

bar_height = 0.65
y_pos = np.arange(len(labels))[::-1]

bars = ax.barh(y_pos, counts, height=bar_height, color=colors, edgecolor="none")

for bar, count, label in zip(bars, counts, labels):
    pct = count / max_c * 100
    # count label inside bar
    ax.text(
        bar.get_width() - max_c * 0.01,
        bar.get_y() + bar.get_height() / 2,
        f"{count:,}",
        va="center", ha="right",
        fontsize=9, fontweight="bold", color="white",
    )
    # stage label to the left
    ax.text(
        -max_c * 0.01,
        bar.get_y() + bar.get_height() / 2,
        label,
        va="center", ha="right",
        fontsize=9, color="#c8c8c8",
    )
    # delta annotation (drop from previous)
    if label != "Raw corpus" and label != "Train split (90 %)":
        idx = labels.index(label)
        dropped = counts[idx - 1] - count
        if dropped > 0:
            ax.text(
                bar.get_width() + max_c * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"\u2212{dropped:,}",
                va="center", ha="left",
                fontsize=8, color="#888888",
            )

ax.set_xlim(0, max_c * 1.08)
ax.set_yticks([])
ax.set_xticks([])
ax.spines[:].set_visible(False)
ax.set_title(
    "386 K docs in \u2192 310 K train docs out",
    fontsize=12, color="#d0d0d0", pad=12, loc="left",
)

plt.tight_layout()
plt.savefig("assets/data_funnel.png", dpi=180, transparent=True, bbox_inches="tight")
print("saved assets/data_funnel.png")
