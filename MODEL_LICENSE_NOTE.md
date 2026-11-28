# Model License & Data Provenance Note

## 1. Source Code & Documentation
All training scripts (`src/`), notebooks (`notebooks/`), and documentation (`docs/`, `README.md`) in this repository are licensed under the **Apache License 2.0** (`LICENSE`).

## 2. Trained Model Weights (Non-Commercial / ShareAlike-Affected)
The baseline 6.0M-parameter `BhojpuriGPT` pretraining run was trained with `INCLUDE_NC_LICENSED_SOURCES = True` on `Satyam810/BhojpuriCorpus`. Because approximately 22% of the underlying corpus records originate from **CC BY-NC-SA 4.0** sources (`jnu_bhltr` and `iit_bhu`), any model weights produced by this configuration should be treated as **non-commercial (NC)** and **ShareAlike-affected (SA)**.

Other records in `Satyam810/BhojpuriCorpus` are governed by `CC0 1.0`, `CC-BY-4.0`, and `CC BY-SA 4.0`, which carry attribution and ShareAlike obligations where applicable.

## 3. Training a Commercial-Safe Variant
To train a variant that excludes `CC BY-NC-SA 4.0` sources, set:

```python
INCLUDE_NC_LICENSED_SOURCES = False
```

in `src/config.py` (or pass `--exclude-nc` to `src/data_prep.py`). Note that `CC BY-SA 4.0` sources (`wikipedia`, `ud_bhtb`) remain included unless explicitly filtered.

*Disclaimer: This note is provided for transparency and research convenience only and does not constitute legal advice.*
