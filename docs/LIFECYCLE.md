# The LLM Lifecycle: From Raw Text to Deployed Model

This repository uses **BhojpuriGPT** as a concrete, end-to-end teaching walkthrough of how a Large Language Model is built from scratch, and where this experiment sits in the full lifecycle.

| Stage | Status | What It Does | Implementation in This Repo |
| :--- | :--- | :--- | :--- |
| 1. Data Curation | **DONE** | Collect, normalize, filter, and deduplicate raw text | [BhojpuriCorpus](https://github.com/Satyam810/BhojpuriCorpus) + [`src/data_prep.py`](../src/data_prep.py) |
| 2. Tokenizer Training | **DONE** | Learn subword vocabulary strictly on the train split | [`src/train_tokenizer.py`](../src/train_tokenizer.py) |
| 3. Architecture Design | **DONE** | Size decoder-only Transformer to corpus budget (~6.0M) | [`src/config.py`](../src/config.py) · [`ARCHITECTURE.md`](ARCHITECTURE.md) |
| 4. Pretraining (Base LM) | **DONE (v1)** | Next-token prediction from random init (stopped at step 7,250) | [`src/train.py`](../src/train.py) |
| 5. Intrinsic Evaluation | **DONE (v1)** | Measure held-out test loss (2.1355), PPL (8.46), and generations | [`src/evaluate.py`](../src/evaluate.py) · [`src/generate.py`](../src/generate.py) |
| 6. Continual Pretraining | **PLANNED** | Start from a small Hindi checkpoint instead of random init | — |
| 7. Supervised Fine-Tuning | **PLANNED** | Train on Bhojpuri instruction/response pairs | — |
| 8. Alignment (DPO/RLHF) | **PLANNED** | Align outputs for helpfulness, safety, and refusal | — |
| 9. Deployment & Serving | **PLANNED** | Quantization, inference server, and public HF weights | — |

## Why Each Stage Matters
1. **Data Curation:** Raw web dumps contain HTML noise, repetition, and near-duplicates. Splitting `90/5/5` *before* tokenization prevents data leakage into validation/test splits.
2. **Tokenizer:** A 12K byte-level BPE tokenizer avoids out-of-vocabulary `<unk>` tokens on Devanagari Unicode while keeping embedding parameters compact (`12,000 × 256 = 3.07M`, ~51% of the model).
3. **Pretraining:** Causal language modeling teaches grammar, morphology, and world facts—not instruction following.
4. **Continual Pretraining vs. From-Scratch:** On ~35M tokens, initializing from a closely related Hindi model avoids spending capacity re-learning Devanagari script structure.
5. **SFT & Alignment:** Required to turn a next-token base model into an assistant that follows instructions safely.
