> **भोजपुरी भाषा बहुत**
>
> भोजपुरी भाषा बहुते बड़हन किस्मत में बा. एह रूप से, आ प्रकृति
> दुनों से जुड़ल लोग, चाहे उ लोग आपन-आपन सभ्यो आधार पर
> प्रमाण पत्रिका से हो सकेला.

<sub>Unedited output of a 6M-parameter model trained from random initialization on 35M Bhojpuri tokens. The word forms and sentence endings look like Bhojpuri. The meaning drifts after the first clause.</sub>

# BhojpuriGPT

A small research experiment: pretraining a Bhojpuri language model from scratch on my own corpus, with every decision and every mistake written down.

[![Code: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue?style=flat-square)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-Satyam810%2FBhojpuriCorpus-yellow?style=flat-square)](https://huggingface.co/datasets/Satyam810/BhojpuriCorpus)
[![Status](https://img.shields.io/badge/Status-pretraining_phase_done-teal?style=flat-square)](#lifecycle-at-a-glance)

[Run summary](#run-summary) · [Lifecycle](#lifecycle-at-a-glance) · [Data](#data) · [Tokenizer](#tokenizer) · [Model](#model) · [Training](#training-and-the-early-stop) · [Samples](#samples) · [Mistakes](#mistakes-and-gaps) · [Reproduce](#reproduce) · [Licence](#licence)

---

## Why this exists

I built [BhojpuriCorpus](https://github.com/Satyam810/BhojpuriCorpus) first, because Bhojpuri has very little open text for training models. This repository asks the next question: what does that data actually buy you? The answer here is a small base model, a loss curve, a perplexity number, and a list of things I would do differently.

<!-- Optional: add one or two sentences here on why Bhojpuri matters to you personally. -->

This is a base model for next-token prediction. It does not follow instructions, answer questions or hold a conversation. Those need later stages that are not built yet.

---

## Run summary

```
6.0M parameters   34.9M training tokens   12K BPE vocabulary
1 x Tesla T4      about 1 h 40 min        seed 42

test loss 2.1355    test perplexity 8.46    train/val gap 0.002
stopped at step 7,250 of a planned 21,330 (epoch 5 of 15)
```

The perplexity is token-level and tied to this 12K vocabulary, so it cannot be compared with figures reported against other tokenizers. A train/val gap of 0.002 rules out overfitting. The early stop, explained below, shows the model was not finished learning either.

---

## Lifecycle at a glance

Building a language model takes nine steps. This repository covers the first five, which together make up the **pretraining phase**. Steps 6 to 9 are the **adaptation phase** and are planned, not started.

```mermaid
flowchart LR
    subgraph P1["Pretraining phase (this repo)"]
        direction LR
        A["1 Data"]:::done --> B["2 Tokenizer"]:::done --> C["3 Architecture"]:::done --> D["4 Pretraining"]:::done --> E["5 Evaluation"]:::done
    end
    subgraph P2["Adaptation phase (planned)"]
        direction LR
        F["6 Continual pretraining"]:::todo --> G["7 SFT"]:::todo --> H["8 Alignment"]:::todo --> I["9 Deployment"]:::todo
    end
    E --> F
    classDef done fill:#1f6f5c,stroke:#1f6f5c,color:#ffffff
    classDef todo fill:none,stroke:#888888,stroke-dasharray:4 3
```

| # | Step | What it means | Status |
|:-:|:--|:--|:--|
| 1 | Data | Clean, deduplicate and split the corpus | Done |
| 2 | Tokenizer | Learn a vocabulary from the training split | Done |
| 3 | Architecture | Choose a model size that fits the data | Done |
| 4 | Pretraining | Learn to predict the next token from random weights | Done, stopped early |
| 5 | Evaluation | Held-out loss and perplexity, plus reading samples | Partly done |
| 6 | Continual pretraining | Start from an existing Hindi model and keep training on Bhojpuri | Planned |
| 7 | Supervised fine-tuning (SFT) | Train on instruction and response pairs so it follows requests | Planned |
| 8 | Alignment | Preference tuning for helpfulness and safety | Planned |
| 9 | Deployment | Quantize, serve and publish the weights | Planned |

Step 5 is partly done because I have held-out loss and perplexity but not bits per character or any downstream task. The [gaps section](#mistakes-and-gaps) lists what is missing.

---

## Data

The input is the 386,032 documents of [`Satyam810/BhojpuriCorpus`](https://huggingface.co/datasets/Satyam810/BhojpuriCorpus). That corpus was already cleaned and deduplicated when I published it, so what follows is a second, training-specific pass done in the notebook.

<img src="assets/data_funnel.png" alt="Documents remaining after each cleaning step" width="700">

1. **Quality filter, 357,651 left.** Normalize to NFC, decode HTML entities, remove URLs and bracketed citation numbers, and cut trailing reference sections (a marker such as *संदर्भ* or *बाहरी कड़ी* is honoured only in the last 20% of a document, so ordinary sentences are not truncated). Then drop documents under 20 characters, under 50% Devanagari, or containing a word longer than 25 characters.
2. **Repetition filter, 357,246 left.** For documents over 15 words, require at least 30% unique words.
3. **Length outliers, 355,459 left.** Drop everything above the 99.5th percentile, about 4,957 characters.
4. **Exact deduplication, 355,125 left.** Lowercase, collapse whitespace, compare strings.
5. **Near-deduplication, 344,299 left.** MinHash with LSH over 3-word shingles, 64 permutations, Jaccard threshold 0.75. This removed 10,826 near-copies that exact matching had missed.

The split is 90/5/5 and happens before tokenizing, so no document appears in more than one split: 309,869 train, 17,214 validation and 17,216 test documents. Each split is then concatenated with an end-of-sequence token between documents and cut into 768-token blocks, giving **45,473 / 2,529 / 2,492 blocks**. The training set is 45,473 × 768 = **34,923,264 tokens**.

---

## Tokenizer

Byte-level BPE trained on the training split only: 12,000 tokens, minimum frequency 5, and four special tokens (`[PAD]`, `[UNK]`, `[BOS]`, `[EOS]`).

Byte-level means any Devanagari string can be encoded without an unknown token. The cost is that rare characters break into several byte tokens, which spends context length. I kept the vocabulary small because the embedding table already makes up half of this model (see below), and a larger one would take capacity away from the layers.

One measured result: across all three splits, the 344,299 cleaned documents pack into 50,494 blocks of 768 tokens, which is 38,779,392 tokens. That count includes one end-of-sequence token per document and drops the partial block at the end of each split. The 1.35× multiplier I used for the corpus README gave 24.97M tokens for all 386,032 documents, so that estimate was too low even before counting the 41,733 documents this pass removed.

---

## Model

A standard `LlamaForCausalLM`, configured by hand and initialized randomly.

| Component | Parameters | Share |
|:--|--:|--:|
| Embeddings (tied with the output layer), 12,000 × 256 | 3,072,000 | 51.0% |
| MLP, 4 layers (SwiGLU, 3 × 256 × 704 each) | 2,162,688 | 35.9% |
| Attention, 4 layers (Q, K, V, O each) | 786,432 | 13.1% |
| RMSNorm | 2,304 | <0.1% |
| **Total** | **6,023,424** | |

<img src="assets/param_breakdown.png" alt="Parameter breakdown" width="420">

Settings: 4 layers, hidden size 256, intermediate size 704, 8 attention heads sharing 4 key/value heads (grouped-query attention), rotary position embeddings with θ = 10,000, RMSNorm, SwiGLU, attention dropout 0.1, context length 768.

Half the model is a lookup table. Tying the input and output embeddings is what keeps it that small: untying them would add another 3.07M parameters and take the model to about 9.1M. The ratio of data to parameters is 5.8 tokens per parameter overall, or 11.8 per non-embedding parameter. The Chinchilla guideline of roughly 20 tokens per parameter was not reachable with this corpus, and I kept the model anyway so the shortfall would show up in the results.

---

## Training and the early stop

AdamW, learning rate 2e-4 with cosine decay and 5% warmup, weight decay 0.1, gradient clipping at 1.0, effective batch size 32 (8 × 4 accumulation), fp16, gradient checkpointing. Evaluation and checkpointing every 250 steps. Early stopping with patience 4 and an improvement threshold of 0.01.

<img src="assets/annotated_loss_curve.png" alt="Training and validation loss with the early-stop point marked" width="720">

The run planned 21,330 steps (15 epochs). It ended at step 7,250, about a third of the way through the cosine schedule. The notebook printed "done training", so `trainer.train()` returned normally and no session crashed. The cause is the early-stopping callback, and the validation losses show how:

```
step    val loss    gain over previous eval
6000    2.1762      0.0070
6250    2.1658      0.0103   <- last gain above 0.01
6500    2.1587      0.0071
6750    2.1524      0.0064
7000    2.1463      0.0061
7250    2.1401      0.0062   <- fourth miss in a row, training stops
```

Validation loss was still falling steadily. Each step of progress was just smaller than the threshold I had set, so patience ran out while the model was still improving. Final numbers: train loss 2.138, validation loss 2.140, test loss 2.1355, test perplexity 8.46. This is an undertrained model, not a converged one.

---

## Samples

Seven of eight prompts are shown. The eighth produced a vulgar fragment and is left out, because the corpus has no toxicity filter. Sampling: temperature 0.8, top-p 0.9, repetition penalty 1.2, up to 120 new tokens. Outputs are unedited. The English gists are my own rough translations, written to help non-readers follow the critique.

**`भोजपुरी भाषा बहुत`**
> भोजपुरी भाषा बहुते बड़हन किस्मत में बा. एह रूप से, आ प्रकृति दुनों से जुड़ल लोग, चाहे उ लोग आपन-आपन सभ्यो आधार पर प्रमाण पत्रिका से हो सकेला.

Word endings look right (*बहुते*, *जुड़ल*, *सकेला*). The meaning is lost after the first clause.

*Rough gist: "The Bhojpuri language is in very great fortune. In this way, people connected with nature, whether on their own basis, could be from a certificate journal." Fluent shape, no meaning.*

**`हमरा गाँव में`**
> हमरा गाँव में संबोधन के शिक्षा व्यवस्था देवे के चाहीं.

A well-formed sentence with the modal *चाहीं* in place, though *संबोधन* (address) is an odd opening noun.

*Rough gist: "In my village, the education system of 'address' ought to be given."*

**`एक दिन के बात बा`**
> एक दिन के बात बाद में खुलेआम भीड़ जुटल बा.

Grammatical, and it drifts into a news-line register.

*Rough gist: "It's a matter of one day. Later a crowd gathered openly."*

**`राम आ सीता`**
> राम आ सीतामढ़ी में पिछला दौर के भोजपुरी पट्टी पटना जंक्शन के दुसरका हैदराबाद चहुँप गइल. एह मौका पर मिस पिपराइच के लापरवाही समाजवादी नेता लोग के कहना बा कि एहिजा से ऊ विवेचना भइला का चलते दुनू जने के प्

*सीता* became *सीतामढ़ी*, a real town in Bihar, followed by a chain of place names. It stops mid-word at the token limit.

*Rough gist: "Ram and Sitamarhi ... in the last round, the Bhojpuri belt, Patna Junction's other Hyderabad reached. On this occasion, Miss Pipraich's negligence, socialist leaders say ..." Place names and news words with no thread.*

**`पटना शहर भारत के`**
> पटना शहर भारत के बिहार राज्य में एक ठो कसबा बाटे।

Correct Bhojpuri, wrong fact: Patna is the state capital, and the output calls it a *कसबा* (small town).

*Gist: "Patna city is a town in the state of Bihar, India."*

**`महात्मा गाँधी के जन्म`**
> महात्मा गाँधी के जन्मोत्सव में कहलें कि पृथ्वी पर एह समाज में विकास के बढ़ावा देवे खातिर तुरते बा, एही से कवनों तरह के कल्याण आ नौसेना के रूप में ले सकेला.

Starts on topic, then wanders from development to the navy (*नौसेना*).

*Rough gist: "Gandhi's birth celebration ... said that to promote development in this society on earth is immediate, so any kind of welfare and the navy can take it."*

**`भोजपुरी भाषा के इतिहास`**
> भोजपुरी भाषा के इतिहास से लोग आ आपन मान्यता देला।

Short, well-formed, and it claims very little.

*Gist: "From the history of the Bhojpuri language, people give their recognition."*

Across all seven, inflection and word order are mostly right, coherence lasts about one sentence, and facts are unreliable.

---

## Mistakes and gaps

**What went wrong**

- **The early-stopping threshold ended the run too soon.** This is the biggest mistake in the experiment, and it is why the model is undertrained.
- **The original notebook's resume cell used `json` without importing it.** It only fails when resuming from a checkpoint, so it stayed hidden on the first run.
- **The corpus README's token estimate was low.** I multiplied words by 1.35. The measured tokenizer gives a higher count, as the tokenizer section shows.

**What I have not measured**

- Tokens per word and characters per token on the test split.
- Bits per character, which would make the perplexity comparable across tokenizers, plus a character-trigram baseline to anchor the 8.46. [`tools/measure_metrics.py`](tools/measure_metrics.py) computes all of these from the saved tokenizer and splits.
- Any downstream task. Perplexity says how well the model predicts held-out text, not whether it is useful.

**Limits of this single run**

- One run, one seed (42), one learning rate. I cannot say how much of the result is luck, or whether 2e-4 was a good choice.
- No toxicity filtering on the corpus. One of eight generations contained a vulgar word.
- The weights carry a non-commercial restriction (see [Licence](#licence)).

---

## What comes next

1. **Finish the schedule.** Set the early-stopping threshold to 0.0 and let all 21,330 steps run. At the observed 1.23 steps per second on a T4 that is roughly 4.8 hours.
2. **Measure the missing numbers.** Fertility, bits per character, then the full-corpus token count.
3. **Continual pretraining.** Start from a small Hindi checkpoint instead of random weights and train on the same corpus. Hindi and Bhojpuri share a script and much vocabulary, so I expect better fluency from the same data. This is a hypothesis I have not tested.
4. **Supervised fine-tuning.** Turn the base model into one that follows requests, using Bhojpuri instruction data.
5. **Alignment.** Preference tuning for safety and helpfulness. The vulgar generation is a concrete reason this step matters.
6. **Release.** Publish weights on Hugging Face with a model card, and train a commercial-safe variant without the non-commercial sources.

---

## Reproduce

**Reported configuration** (early-stopping threshold 0.01). GPU type, fp16 and library versions mean a rerun should land close to the reported numbers, not on them exactly:

```bash
git clone https://github.com/Satyam810/BhojpuriGPT.git
cd BhojpuriGPT
pip install -r requirements.txt

python -m src.data_prep       --project-dir outputs
python -m src.train_tokenizer --project-dir outputs
python -m src.train           --project-dir outputs --early-stop-threshold 0.01
python -m src.evaluate        --project-dir outputs
python -m src.generate        --model-dir outputs/final_model --prompt "भोजपुरी भाषा बहुत"
```

The same run lives in [`notebooks/BhojpuriGPT_Full_Training_v2.ipynb`](notebooks/BhojpuriGPT_Full_Training_v2.ipynb) for Google Colab with a T4. It saves data and checkpoints to Drive and resumes if the session disconnects.

**Experiment 2** (full schedule): run the same commands with `--early-stop-threshold 0.0`. Do not compare its numbers with the table above as if they came from the same run.

**Commercial-safe data:** add `--exclude-nc` to `data_prep`, or set `INCLUDE_NC_LICENSED_SOURCES = False` in the notebook.

<details>
<summary>Full hyperparameter list</summary>

| Setting | Value |
|:--|:--|
| Optimizer | `adamw_torch` |
| Learning rate / schedule | 2e-4, cosine |
| Warmup | 5% of steps |
| Weight decay | 0.1 |
| Gradient clipping | 1.0 |
| Per-device batch × accumulation | 8 × 4 = 32 |
| Precision | fp16 |
| Gradient checkpointing | on |
| Eval / save interval | every 250 steps |
| Early stopping | patience 4, threshold 0.01 |
| Checkpoints kept | 2, best by validation loss |
| Seed | 42 |
| Hardware | Tesla T4, 15.6 GB |

</details>

---

## Licence

The **code** is released under the [Apache License 2.0](LICENSE).

The **weights** from this run were trained with `INCLUDE_NC_LICENSED_SOURCES = True`, which includes two CC BY-NC-SA 4.0 sources (`jnu_bhltr` and `iit_bhu`, about 22% of the corpus). Treat the weights as non-commercial and ShareAlike-affected. See [`MODEL_LICENSE_NOTE.md`](MODEL_LICENSE_NOTE.md). This is not legal advice.

---

## References and credits

- Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla), [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
- Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*, [arXiv:2302.13971](https://arxiv.org/abs/2302.13971)
- Su et al., *RoFormer: Rotary Position Embedding*, [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- Ainslie et al., *GQA: Grouped-Query Attention*, [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- Shazeer, *GLU Variants Improve Transformer* (SwiGLU), [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)
- Zhang and Sennrich, *Root Mean Square Layer Normalization*, [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)

Built with Hugging Face `transformers`, `tokenizers` and `datasets`, and `datasketch` for MinHash. The text comes from the public sources listed in the [BhojpuriCorpus README](https://github.com/Satyam810/BhojpuriCorpus).

GitHub's "Cite this repository" button reads [`CITATION.cff`](CITATION.cff). BibTeX:

```bibtex
@misc{kumar2026bhojpurigpt,
  author       = {Satyam Kumar},
  title        = {{BhojpuriGPT}: Pretraining a Bhojpuri Language Model from Scratch},
  year         = {2026},
  howpublished = {\url{https://github.com/Satyam810/BhojpuriGPT}}
}
```

---

<div align="center">

**Satyam Kumar**

[GitHub](https://github.com/Satyam810) &nbsp;·&nbsp; [LinkedIn](https://www.linkedin.com/in/satyamlpu/) &nbsp;·&nbsp; [Email](mailto:satyamvatsa810@gmail.com) &nbsp;·&nbsp; [BhojpuriCorpus](https://github.com/Satyam810/BhojpuriCorpus)

<sub>If this is useful for your work, a star helps others find it.</sub>

</div>
