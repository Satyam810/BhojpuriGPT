"""Train a 12K byte-level BPE tokenizer strictly on the training split."""

import argparse
from pathlib import Path

from datasets import Dataset, load_from_disk
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

from src import config


def train_bpe_tokenizer(
    train_dataset: Dataset,
    tokenizer_dir: Path,
    vocab_size: int = config.VOCAB_SIZE,
    min_frequency: int = config.MIN_FREQUENCY,
) -> PreTrainedTokenizerFast:
    """Train byte-level BPE on train_dataset and save as PreTrainedTokenizerFast."""
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    def corpus_iter():
        for i in range(0, len(train_dataset), 1000):
            yield train_dataset[i : i + 1000][config.TEXT_COLUMN]

    bpe_trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=config.SPECIAL_TOKENS,
        show_progress=True,
    )
    tok.train_from_iterator(corpus_iter(), trainer=bpe_trainer)

    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="[PAD]",
        unk_token="[UNK]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        model_max_length=config.MAX_SEQ_LENGTH,
    )
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    hf_tokenizer.save_pretrained(str(tokenizer_dir))
    return hf_tokenizer


def main() -> None:
    """CLI entrypoint to train tokenizer from saved raw_train split."""
    parser = argparse.ArgumentParser(description="Train 12K BPE tokenizer on BhojpuriCorpus.")
    parser.add_argument("--project-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--vocab-size", type=int, default=config.VOCAB_SIZE)
    args = parser.parse_args()

    paths = config.ProjectPaths(args.project_dir)
    train_ds = load_from_disk(str(paths.clean_data_dir / "raw_train"))
    tok = train_bpe_tokenizer(train_ds, paths.tokenizer_dir, vocab_size=args.vocab_size)
    print(f"Tokenizer saved to {paths.tokenizer_dir} (vocab_size={len(tok)})")


if __name__ == "__main__":
    main()
