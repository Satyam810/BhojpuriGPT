"""Generate parameter-breakdown donut chart for README.

Outputs: assets/param_breakdown.png
Run:     python tools/gen_param_breakdown.py

Component counts verified from LlamaForCausalLM config:
  - Embeddings (input, tied): vocab_size * hidden_size = 12000 * 256 = 3,072,000
  - Attention (per layer): Q(256*256) + K(256*128) + V(256*128) + O(256*256)
        = 65536 + 32768 + 32768 + 65536 = 196,608  x 4 layers = 786,432
  - MLP (per layer): gate(256*704) + up(256*704) + down(704*256)
        = 180224 + 180224 + 180224 = 540,672  x 4 layers = 2,162,688
  - RMSNorm: (input_layernorm + post_attention_layernorm) * 4 layers + final_norm
        = (256 + 256) * 4 + 256 = 2,304
  Total: 3,072,000 + 786,432 + 2,162,688 + 2,304 = 6,023,424
"""

import matplotlib.pyplot as plt
import numpy as np

components = {
    "Embeddings\n3.07 M (51.0 %)": 3_072_000,
    "MLP (SwiGLU)\n2.16 M (35.9 %)":  2_162_688,
    "Attention (GQA)\n786 K (13.1 %)":  786_432,
    "RMSNorm\n2.3 K (< 0.1 %)":          2_304,
}

labels = list(components.keys())
sizes = list(components.values())
colors = ["#5ec4b6", "#f4a261", "#e76f51", "#6c757d"]
explode = (0.03, 0.03, 0.03, 0.06)

fig, ax = plt.subplots(figsize=(6, 6))
fig.patch.set_alpha(0)

wedges, texts, autotexts = ax.pie(
    sizes,
    labels=labels,
    colors=colors,
    explode=explode,
    autopct="",
    startangle=140,
    pctdistance=0.75,
    wedgeprops=dict(width=0.38, edgecolor="none"),
    textprops=dict(fontsize=9, color="#c8c8c8"),
)

# Center text
ax.text(0, 0.06, "6,023,424", fontsize=16, fontweight="bold",
        ha="center", va="center", color="#e0e0e0")
ax.text(0, -0.1, "parameters", fontsize=10,
        ha="center", va="center", color="#888888")

ax.set_title("Where the parameters live", fontsize=12, color="#d0d0d0", pad=16)

plt.tight_layout()
plt.savefig("assets/param_breakdown.png", dpi=180, transparent=True, bbox_inches="tight")
print("saved assets/param_breakdown.png")
