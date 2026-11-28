# BhojpuriGPT

**Pretraining a Bhojpuri language model from scratch — a research walkthrough of the LLM lifecycle.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square)](requirements.txt)
[![Transformers](https://img.shields.io/badge/Transformers-5.0%2B-FFD21E?style=flat-square)](requirements.txt)
[![Code License](https://img.shields.io/badge/Code-Apache%202.0-blue?style=flat-square)](LICENSE)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Satyam810%2FBhojpuriCorpus-yellow?style=flat-square)](https://huggingface.co/datasets/Satyam810/BhojpuriCorpus)
[![Status](https://img.shields.io/badge/Status-Research%20%7C%20Stage%201%20(Pretraining)-orange?style=flat-square)](#llm-lifecycle-roadmap)

---

## TL;DR

| Model | Params | Train Tokens | Test Loss / PPL | Hardware | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `LlamaForCausalLM` (random init) | **~6.0M** | **34,923,264** (`45,473 × 768`) | **2.1355 / 8.46** (12K vocab) | Tesla T4 (15.6 GB) | Base LM (stopped at step 7,250 / 21,330) |

> **Scope:** This repository documents a single from-scratch pretraining experiment on [`Satyam810/BhojpuriCorpus`](https://huggingface.co/datasets/Satyam810/BhojpuriCorpus) ([GitHub docs](https://github.com/Satyam810/BhojpuriCorpus)). It is a **research and educational walkthrough**, not a finished assistant or production model.

---

## Why This Project

Bhojpuri (`bho`, Devanagari script) is spoken by tens of millions of people yet lacks open, reproducible pretraining baselines. Building on [BhojpuriCorpus](https://github.com/Satyam810/BhojpuriCorpus), this project tests how far a small (~6.0M) decoder-only Transformer trained from random initialization gets on ~35M curated Bhojpuri tokens—and documents every step of the LLM lifecycle honestly, including what failed or stopped early.

---

## LLM Lifecycle Roadmap

```mermaid
flowchart LR
    A["1. Data Curation\n[DONE]"] --> B["2. Tokenizer\n[DONE]"]
    B --> C["3. Architecture\n[DONE]"]
    C --> D["4. Pretraining\n[DONE v1]"]
    D --> E["5. Evaluation\n[DONE v1]"]
    E --> F["6. Continual Pretraining\n[PLANNED]"]
    F --> G["7. SFT\n[PLANNED]"]
    G --> H["8. Alignment\n[PLANNED]"]
    H --> I["9. Deployment\n[PLANNED]"]
```

| Stage | Status | What It Does & Why It Matters |
| :--- | :--- | :--- |
| **1. Data Curation** | **DONE** | Filter noise, deduplicate, and split `90/5/5` before tokenizing to prevent leakage ([`src/data_prep.py`](src/data_prep.py)) |
| **2. Tokenizer** | **DONE** | Train a 12K byte-level BPE tokenizer strictly on the train split ([`src/train_tokenizer.py`](src/train_tokenizer.py)) |
| **3. Architecture** | **DONE** | Size a LLaMA-style causal LM (~6.0M) to match the corpus budget ([`src/config.py`](src/config.py)) |
| **4. Pretraining** | **DONE (v1)** | Next-token prediction from random init on 34.92M tokens ([`src/train.py`](src/train.py)) |
| **5. Evaluation** | **DONE (v1)** | Measure held-out test perplexity and inspect qualitative generations ([`src/evaluate.py`](src/evaluate.py)) |
| **6. Continual Pretraining** | **PLANNED** | Initialize from a small Hindi checkpoint instead of random weights |
| **7. Supervised Fine-Tuning** | **PLANNED** | Train on Bhojpuri instruction/response pairs to follow user requests |
| **8. Alignment** | **PLANNED** | Preference tuning (DPO/RLHF) for helpfulness and safety |
| **9. Deployment** | **PLANNED** | Quantization, serving, and public Hugging Face weights release |

See [`docs/LIFECYCLE.md`](docs/LIFECYCLE.md) for a plain-language walkthrough of each stage.

---

## Data Pipeline

![Data Curation Pipeline](assets/pipeline.svg)

| Stage | Rule / Threshold | Documents Remaining | Rationale |
| :--- | :--- | :---: | :--- |
| Raw Corpus | `Satyam810/BhojpuriCorpus` | **386,032** | Starting multi-source corpus |
| Quality Filter | NFC, HTML/URL/citation strip, len `≥20`, Devanagari `≥50%`, word len `≤25` | **357,651** | Remove boilerplate, non-Devanagari, and corrupted tokens |
| Repetition Filter | Unique word ratio `≥0.30` (for docs `>15` words) | **357,246** | Drop degenerate repetitive loops |
| Length Outliers | Drop `>99.5`th percentile (`~4,957` chars) | **355,459** | Prevent extreme-length documents from skewing batches |
| Exact Dedup | Lowercased whitespace-collapsed exact match | **355,125** | Remove identical strings |
| MinHash Near-Dedup | 3-word shingles, `64` perms, Jaccard threshold `0.75` (`-10,826`) | **344,299** | Remove templated/near-duplicate web pages |
| `90/5/5` Split & Pack | `309,869` train / `17,214` val / `17,216` test → `768`-token blocks | **45,473 / 2,529 / 2,492 blocks** | Split *before* tokenizing/packing to prevent leakage |

---

## Tokenizer

* **Type & Vocab:** Byte-level BPE, `vocab_size=12,000`, `min_frequency=5`, special tokens `[PAD]`, `[UNK]`, `[BOS]`, `[EOS]`.
* **Design Rationale:** Byte-level BPE guarantees zero `<unk>` tokens on Devanagari text while keeping the `12,000 × 256` embedding table (~3.07M params) proportional to a 34.92M-token corpus.
* **Measured Fertility (tokens/word):** *Not yet measured* (run `src/evaluate.py` / tokenizer inspection on the saved split to compute).

---

## Architecture

![BhojpuriGPT Architecture](assets/architecture.svg)

* **Model:** `LlamaForCausalLM` (`hidden=256`, `intermediate=704`, `4` layers, `8` attention heads, `4` KV heads via GQA, RoPE `θ=10,000`, RMSNorm, SwiGLU, `attention_dropout=0.1`, `max_position_embeddings=768`, `tie_word_embeddings=True`).
* **Why LLaMA-style:** Modern pre-norm (`RMSNorm`), gated MLP (`SwiGLU`), `RoPE`, and `GQA` offer strong parameter efficiency; tying input/output embeddings saves ~3.07M parameters (~51% of the ~6.0M total).
* **Tokens-per-Parameter:** **5.8** (`34.92M / 6.0M`), below the ~20:1 Chinchilla guideline due to corpus size constraints. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Training Setup & Reproducibility

* **Hardware & Precision:** Google Colab Tesla T4 (`15.6 GB` VRAM), `fp16=True`, `gradient_checkpointing=True`, `seed=42`.
* **Optimizer & Schedule:** `adamw_torch`, `lr=2e-4`, cosine decay, `warmup_steps=0.05` (5%, `transformers` v5), `weight_decay=0.1`, `max_grad_norm=1.0`.
* **Batch & Eval:** `per_device_train_batch_size=8 × gradient_accumulation_steps=4` (effective batch `32`), eval/save every `250` steps, `EarlyStoppingCallback(patience=4, threshold=0.01)`.

---

## Results

![BhojpuriGPT Training Curves](assets/loss_curves.png)

* **Run Outcome:** Stopped at **step 7,250** of a planned **21,330** (epoch ~5/15).
* **Losses & Perplexity:** Final train loss **2.138** · Final val loss **2.140** (gap `0.002`) · Held-out test loss **2.1355** · Held-out test perplexity **8.46**.
* **Test Bits-Per-Character (BPC) & Downstream Benchmarks:** *Not yet measured* (token-level perplexity `8.46` is tied to the 12K BPE vocabulary and is not directly comparable across different tokenizers).
* **Honest Diagnostic Finding:** Validation loss was still decreasing by `~0.006` per 250-step eval when `EarlyStoppingCallback(early_stopping_threshold=0.01)` halted training. The model is **undertrained / capacity-limited**, not converged and not overfit. See [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).

---

## Sample Generations

Unedited outputs from the saved notebook (`temperature=0.8`, `top_p=0.9`, `repetition_penalty=1.2`, `max_new_tokens=120`). *Note: No toxicity filtering was applied to the corpus or generator; one `"गंगा नदी एगो"` sample in the notebook that cut off mid-vulgar-word is omitted here.*

| Prompt | Model Output (Unedited) |
| :--- | :--- |
| `भोजपुरी भाषा बहुत` | `भोजपुरी भाषा बहुते बड़हन किस्मत में बा. एह रूप से, आ प्रकृति दुनों से जुड़ल लोग, चाहे उ लोग आपन-आपन सभ्यो आधार पर प्रमाण पत्रिका से हो सकेला.` |
| `हमरा गाँव में` | `हमरा गाँव में संबोधन के शिक्षा व्यवस्था देवे के चाहीं.` |
| `पटना शहर भारत के` | `पटना शहर भारत के बिहार राज्य में एक ठो कसबा बाटे।` |
| `महात्मा गाँधी के जन्म` | `महात्मा गाँधी के जन्मोत्सव में कहलें कि पृथ्वी पर एह समाज में विकास के बढ़ावा देवे खातिर तुरते बा, एही से कवनों तरह के कल्याण आ नौसेना के रूप में ले सकेला.` |

* **What works:** Natural Bhojpuri morphology, suffixes (`बहुते`, `देवे के चाहीं`, `बाटे`), and locally grammatical clauses.
* **What fails:** Long-range coherence breaks down, and factual claims hallucinate (e.g., describing Patna as a small town / *कसबा*, or drifting into unrelated nouns like *नौसेना*).

---

## Limitations & Roadmap

* **Limitations:** Undertrained (stopped at step 7,250/21,330), tiny scale (6.0M params, 12K vocab), `CC BY-NC-SA 4.0` training data, no safety/toxicity filtering, no downstream benchmarks, and single run/seed (`42`). See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).
* **Next Steps:**
  * [ ] Rerun with `early_stopping_threshold=0.0` (or larger patience) to complete the full 15-epoch cosine schedule
  * [ ] Continual pretraining from a small Hindi checkpoint on `BhojpuriCorpus`
  * [ ] Larger vocab / model size ablations & downstream Bhojpuri evaluation
  * [ ] SFT on Bhojpuri instruction data & public weights release on Hugging Face (`[TODO: HF weights link once uploaded]`)

---

## Quickstart

```bash
git clone https://github.com/Satyam810/BhojpuriGPT.git
cd BhojpuriGPT
pip install -r requirements.txt

# 1. Clean, deduplicate, and split BhojpuriCorpus (pass --exclude-nc for commercial-safe data)
python -m src.data_prep --project-dir outputs

# 2. Train 12K BPE tokenizer on raw_train
python -m src.train_tokenizer --project-dir outputs

# 3. Train, evaluate, and generate (or run notebooks/BhojpuriGPT_Full_Training_v2.ipynb on Colab)
python -m src.train --project-dir outputs --early-stop-threshold 0.0
python -m src.evaluate --project-dir outputs
python -m src.generate --model-dir outputs/final_model --prompt "भोजपुरी भाषा बहुत"
```

---

## Licensing, Citation & Contact

* **Code:** Apache License 2.0 ([`LICENSE`](LICENSE)).
* **Model Weights:** This run used `INCLUDE_NC_LICENSED_SOURCES = True`, which includes `CC BY-NC-SA 4.0` sources (`jnu_bhltr`, `iit_bhu`; ~22% of `BhojpuriCorpus`). Resulting weights should be treated as **non-commercial and ShareAlike-affected** (see [`MODEL_LICENSE_NOTE.md`](MODEL_LICENSE_NOTE.md)). Set `INCLUDE_NC_LICENSED_SOURCES = False` (or `--exclude-nc`) to train without `CC BY-NC-SA 4.0` sources. *(Not legal advice.)*

```bibtex
@misc{kumar2026bhojpurigpt,
  author       = {Satyam Kumar},
  title        = {BhojpuriGPT: Pretraining a Bhojpuri Language Model from Scratch},
  year         = {2026},
  howpublished = {\url{https://github.com/Satyam810/BhojpuriGPT}}
}
```

* **Author:** Satyam Kumar — GitHub: [@Satyam810](https://github.com/Satyam810) · Dataset: [Satyam810/BhojpuriCorpus](https://huggingface.co/datasets/Satyam810/BhojpuriCorpus)
