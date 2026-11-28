"""Data cleaning, MinHash deduplication, splitting, and block packing."""

import argparse
import html
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
from datasketch import MinHash, MinHashLSH
from datasets import Dataset, DatasetDict, load_dataset
from transformers import PreTrainedTokenizerFast

from src import config

BOILERPLATE_MARKERS = ["संदर्भ", "बाहरी कड़ी", "इहो देखीं", "टीका"]
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
CITATION_PATTERN = re.compile(r"\[\s*\d{1,3}\s*\]")


def clean_text(text: str) -> str:
    """Normalize Unicode, strip URLs/citations, and trim trailing wiki boilerplate."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = html.unescape(text)
    text = URL_PATTERN.sub(" ", text)
    text = CITATION_PATTERN.sub(" ", text)
    search_start = int(len(text) * 0.8)
    cut_at = len(text)
    for marker in BOILERPLATE_MARKERS:
        idx = text.find(marker, search_start)
        if idx != -1:
            cut_at = min(cut_at, idx)
    text = text[:cut_at]
    return re.sub(r"\s+", " ", text).strip()


def is_reasonable_quality(text: str) -> bool:
    """Filter short, non-Devanagari, or malformed-token documents."""
    if not isinstance(text, str):
        return False
    t = text.strip()
    if len(t) < config.MIN_TEXT_CHARS:
        return False
    devanagari_chars = sum(1 for c in t if "\u0900" <= c <= "\u097F")
    if devanagari_chars / max(len(t), 1) < config.MIN_DEVANAGARI_RATIO:
        return False
    if any(len(w) > config.MAX_WORD_LENGTH for w in t.split()):
        return False
    return True


def is_not_too_repetitive(
    text: str, min_unique_ratio: float = config.REPETITION_MIN_UNIQUE_RATIO
) -> bool:
    """Drop documents with excessive word repetition."""
    words = text.split()
    if len(words) <= 15:
        return True
    return len(set(words)) / len(words) >= min_unique_ratio


def get_minhash(text: str, num_perm: int = config.MINHASH_NUM_PERM) -> MinHash:
    """Compute a word 3-gram MinHash signature."""
    m = MinHash(num_perm=num_perm)
    words = text.split()
    for i in range(len(words) - 2):
        m.update(" ".join(words[i : i + 3]).encode("utf8"))
    return m


def prepare_splits(
    include_nc: bool = config.INCLUDE_NC_LICENSED_SOURCES,
    max_raw_docs: int | None = None,
    seed: int = config.SEED,
) -> tuple[Dataset, Dataset, Dataset]:
    """Load BhojpuriCorpus, apply all cleaning/dedup filters, and split 90/5/5."""
    random.seed(seed)
    dataset = load_dataset(config.DATASET_NAME)
    raw_data = dataset["train"] if isinstance(dataset, DatasetDict) else dataset
    if max_raw_docs is not None:
        raw_data = raw_data.select(range(min(max_raw_docs, len(raw_data))))

    cleaned = [clean_text(t) for t in raw_data[config.TEXT_COLUMN]]
    if not include_nc:
        keep_mask = [s not in config.NC_SOURCES for s in raw_data[config.SOURCE_COLUMN]]
        cleaned = [t for t, k in zip(cleaned, keep_mask) if k]

    candidates = [t for t in cleaned if is_reasonable_quality(t)]
    candidates = [t for t in candidates if is_not_too_repetitive(t)]

    lengths = np.array([len(t) for t in candidates])
    cutoff = np.percentile(lengths, config.LENGTH_OUTLIER_PERCENTILE)
    candidates = [t for t in candidates if len(t) <= cutoff]

    seen: set[str] = set()
    unique_texts: list[str] = []
    for text in candidates:
        key = re.sub(r"\s+", " ", text.strip().lower())
        if key not in seen:
            seen.add(key)
            unique_texts.append(text)

    lsh = MinHashLSH(threshold=config.NEAR_DEDUP_THRESHOLD, num_perm=config.MINHASH_NUM_PERM)
    deduped: list[str] = []
    for i, text in enumerate(unique_texts):
        mh = get_minhash(text)
        if not lsh.query(mh):
            lsh.insert(f"d{i}", mh)
            deduped.append(text)

    random.shuffle(deduped)
    n = len(deduped)
    train_end = int(n * config.TRAIN_RATIO)
    val_end = train_end + int(n * config.VAL_RATIO)

    train_ds = Dataset.from_dict({config.TEXT_COLUMN: deduped[:train_end]})
    val_ds = Dataset.from_dict({config.TEXT_COLUMN: deduped[train_end:val_end]})
    test_ds = Dataset.from_dict({config.TEXT_COLUMN: deduped[val_end:]})
    return train_ds, val_ds, test_ds


def pack_splits(
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
    hf_tokenizer: PreTrainedTokenizerFast,
    clean_data_dir: Path,
    block_size: int = config.BLOCK_SIZE,
) -> tuple[Dataset, Dataset, Dataset]:
    """Tokenize splits, concatenate with EOS, pack into fixed blocks, and save to disk."""
    eos_id = hf_tokenizer.eos_token_id

    def tokenize_fn(examples):
        return hf_tokenizer(examples[config.TEXT_COLUMN], truncation=False)

    def group_texts(examples):
        concatenated: list[int] = []
        for ids in examples["input_ids"]:
            concatenated.extend(ids)
            concatenated.append(eos_id)
        total_len = (len(concatenated) // block_size) * block_size
        blocks = [concatenated[i : i + block_size] for i in range(0, total_len, block_size)]
        return {"input_ids": blocks}

    packed = []
    for name, ds in [("packed_train", train_ds), ("packed_val", val_ds), ("packed_test", test_ds)]:
        tok = ds.map(tokenize_fn, batched=True, remove_columns=[config.TEXT_COLUMN])
        blk = tok.map(group_texts, batched=True, batch_size=1000, remove_columns=tok.column_names)
        blk.save_to_disk(str(clean_data_dir / name))
        packed.append(blk)

    return packed[0], packed[1], packed[2]


def main() -> None:
    """CLI entrypoint for cleaning, splitting, and saving raw text splits."""
    parser = argparse.ArgumentParser(description="Clean and split BhojpuriCorpus.")
    parser.add_argument("--project-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--exclude-nc", action="store_true", help="Exclude CC BY-NC-SA 4.0 sources.")
    parser.add_argument("--max-raw-docs", type=int, default=None, help="Cap raw docs for smoke tests.")
    args = parser.parse_args()

    paths = config.ProjectPaths(args.project_dir)
    paths.ensure()

    train_ds, val_ds, test_ds = prepare_splits(
        include_nc=not args.exclude_nc,
        max_raw_docs=args.max_raw_docs,
    )
    train_ds.save_to_disk(str(paths.clean_data_dir / "raw_train"))
    val_ds.save_to_disk(str(paths.clean_data_dir / "raw_val"))
    test_ds.save_to_disk(str(paths.clean_data_dir / "raw_test"))
    print(f"Saved splits: train={len(train_ds):,}, val={len(val_ds):,}, test={len(test_ds):,}")


if __name__ == "__main__":
    main()
