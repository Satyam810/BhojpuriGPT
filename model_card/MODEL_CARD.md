---
language:
- bho
license: other
datasets:
- Satyam810/BhojpuriCorpus
tags:
- bhojpuri
- llama
- causal-lm
- pretraining
- low-resource
- indic-nlp
---

# Model Card for BhojpuriGPT (6.0M Research Baseline)

## Model Summary
BhojpuriGPT is a 6.0M-parameter `LlamaForCausalLM` base language model pretrained from random initialization on `Satyam810/BhojpuriCorpus` (34,923,264 packed training tokens, 12K byte-level BPE vocabulary). It is a **research and educational demonstration** of Stage 1 (causal LM pretraining) in the LLM lifecycle—not a production or instruction-following model.

## Intended Use & Out-of-Scope Uses
* **Intended Use:** Low-resource NLP research, studying from-scratch pretraining dynamics, and educational walkthroughs of LLM data/training pipelines.
* **Out-of-Scope Uses:** Production deployment, factual QA, medical/legal/high-stakes decisions, or commercial use (due to `CC BY-NC-SA 4.0` training data).

## Training Data & Licensing
* **Dataset:** `Satyam810/BhojpuriCorpus` (386,032 raw rows → 344,299 cleaned/deduped docs → 309,869 train / 17,214 val / 17,216 test).
* **Licensing:** Training included `CC BY-NC-SA 4.0` sources (`jnu_bhltr`, `iit_bhu`; ~22% of the corpus). Resulting weights should be treated as **non-commercial and ShareAlike-affected**. Code is Apache 2.0. *(Not legal advice.)*

## Evaluation
* **Held-out Test Loss:** `2.1355` (45,473 train blocks / 2,529 val / 2,492 test, 768-token blocks)
* **Held-out Test Perplexity:** `8.46` (token-level, 12K vocab; not comparable across different tokenizers)
* **Test BPC / Downstream Benchmarks:** Not yet measured.
* **Training Diagnostic:** Stopped at step 7,250 of 21,330 via `EarlyStoppingCallback(patience=4, threshold=0.01)` while val loss was still decreasing (`~0.006`/eval). Model is undertrained.

## Biases, Risks & Limitations
* No toxicity, profanity, or PII filtering was applied; sample generations confirmed that unfiltered prompts can produce vulgar continuations.
* Exhibits factual hallucinations and loses coherence over long passages.
