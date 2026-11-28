# Experiment Log

## Run 001 — Baseline From-Scratch Pretraining (Tesla T4)
* **Date:** `[TODO: Colab run date]`
* **Hardware:** Google Colab Tesla T4 (15.6 GB VRAM), `fp16=True`, `gradient_checkpointing=True`
* **Data:** `Satyam810/BhojpuriCorpus` (`INCLUDE_NC_LICENSED_SOURCES=True`) → `344,299` docs after cleaning/dedup → `45,473` train blocks (`34,923,264` tokens), `2,529` val blocks, `2,492` test blocks (`768` seq len).
* **Schedule:** Planned `15` epochs (`21,330` optimizer steps), `lr=2e-4` cosine, `warmup=5%`, `batch=8 × grad_accum=4` (effective batch `32`).
* **Outcome:** Early stopping (`patience=4`, `threshold=0.01`) halted training at **step 7,250** (epoch ~5/15).
  * Final train loss: **2.138**
  * Final val loss: **2.140** (train/val gap: `0.002`)
  * Held-out test loss: **2.1355** | Test perplexity: **8.46** (12K vocab, token-level)
  * Test BPC / Tokenizer fertility: **not yet measured** (run `src/evaluate.py` with `raw_test` on disk)

### Key Diagnostic Finding
Validation loss was still decreasing by roughly `~0.006` per 250-step evaluation when `EarlyStoppingCallback(threshold=0.01)` terminated the run. The model is **undertrained** rather than converged or overfitting. Future runs should set `early_stopping_threshold=0.0` (or disable early stopping) to complete the full cosine decay.

## Future Runs
| Run ID | Change vs. Baseline | Final Step | Val Loss | Test PPL | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `run-001` | Baseline (6.0M, random init, `threshold=0.01`) | 7,250 / 21,330 | 2.140 | 8.46 | Stopped early while improving |
| `run-002` | `[TODO: e.g. threshold=0.0, full 15 epochs]` | — | — | — | Planned |
