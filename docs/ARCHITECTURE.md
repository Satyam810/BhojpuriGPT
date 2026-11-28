# Model Architecture (`LlamaForCausalLM` — ~6.0M Parameters)

![BhojpuriGPT Architecture](../assets/architecture.svg)

## Design Choices
* **RoPE (`theta=10,000`):** Encodes relative token positions directly in attention queries/keys without learned positional embeddings.
* **RMSNorm (`eps=1e-5`):** Normalizes activations without mean-centering, reducing compute overhead.
* **SwiGLU (`intermediate_size=704`):** Gated linear unit with SiLU activation; `704 ≈ 2.75 × 256` balances expressivity and parameter budget.
* **Grouped-Query Attention (`8` Q heads, `4` KV heads):** Shares key/value projections across pairs of query heads (`head_dim = 32`).
* **Tied Embeddings (`tie_word_embeddings=True`):** Shares the `12,000 × 256` input embedding matrix with the LM output head, saving `~3.07M` parameters.

## Parameter Breakdown
| Component | Shape / Formula | Approx. Params |
| :--- | :--- | :---: |
| Token Embeddings (tied with LM head) | `12,000 × 256` | ~3.07M |
| 4× Attention Blocks (Q, K, V, O) | `4 × (256×256 + 2×256×128 + 256×256)` | ~0.79M |
| 4× SwiGLU MLP Blocks (gate, up, down) | `4 × (3 × 256 × 704)` | ~2.16M |
| RMSNorm Layers (`2×4 + 1`) | `9 × 256` | ~2.3K |
| **Total** | | **~6.0M** |

## Tokens-per-Parameter Ratio
With **34,923,264** training tokens and **~6.0M** parameters, the run has **5.8 tokens per parameter** — below the Chinchilla ~20:1 compute-optimal guideline, reflecting the fixed size of the curated Bhojpuri corpus.
