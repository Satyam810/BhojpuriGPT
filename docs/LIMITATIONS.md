# Limitations & Known Risks

1. **Undertrained Run:** Early stopping (`threshold=0.01`) halted training at step 7,250 of 21,330 while validation loss was still decreasing (`~0.006` per eval).
2. **Small Model & Data Scale:** ~6.0M parameters trained on 34.92M tokens (`5.8` tokens/param) is sufficient for surface Bhojpuri morphology and short phrases, not multi-paragraph coherence or factual reliability.
3. **Factual Hallucination:** The base model frequently invents entities, locations, and events (e.g., mixing unrelated cities or institutions).
4. **No Safety or Toxicity Filtering:** No profanity, toxicity, or PII filtering was applied to the pretraining corpus or generation pipeline; unfiltered prompts can produce vulgar continuations.
5. **Non-Commercial Data Contamination:** Training included `CC BY-NC-SA 4.0` sources (`jnu_bhltr`, `iit_bhu`, ~22% of the corpus), making the resulting weights non-commercial and ShareAlike-affected.
6. **No Downstream Benchmarks:** Only held-out next-token perplexity (`8.46`) is measured; downstream tasks (QA, classification, translation) are not yet measured.
7. **Single Seed / Single Run:** Reported metrics come from a single run (`seed=42`) without multi-seed variance estimates.
