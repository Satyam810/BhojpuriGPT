"""Evaluate a trained BhojpuriGPT checkpoint on the held-out packed test split."""

import argparse
import math
from pathlib import Path

from datasets import load_from_disk
from transformers import (
    DataCollatorForLanguageModeling,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
)

from src import config


def main() -> None:
    """Compute held-out test loss, token-level perplexity, and optional BPC."""
    parser = argparse.ArgumentParser(description="Evaluate BhojpuriGPT on packed_test.")
    parser.add_argument("--project-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--model-dir", type=Path, default=None, help="Defaults to <project-dir>/final_model.")
    args = parser.parse_args()

    paths = config.ProjectPaths(args.project_dir)
    model_dir = args.model_dir or paths.final_model_dir

    model = LlamaForCausalLM.from_pretrained(str(model_dir))
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(model_dir))
    packed_test = load_from_disk(str(paths.clean_data_dir / "packed_test"))

    eval_trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(paths.checkpoint_dir / "test_eval"),
            per_device_eval_batch_size=config.BATCH_SIZE,
            report_to="none",
        ),
        eval_dataset=packed_test,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    results = eval_trainer.evaluate()
    test_loss = results["eval_loss"]
    test_ppl = math.exp(test_loss)
    print(f"test_loss={test_loss:.4f} | test_perplexity={test_ppl:.2f}")

    # Compute bits-per-character if raw_test is available on disk
    raw_test_dir = paths.clean_data_dir / "raw_test"
    if raw_test_dir.exists():
        raw_test = load_from_disk(str(raw_test_dir))
        total_chars = sum(len(t) for t in raw_test[config.TEXT_COLUMN])
        total_test_tokens = len(packed_test) * config.BLOCK_SIZE
        bpc = (test_loss / math.log(2)) * (total_test_tokens / max(total_chars, 1))
        print(f"test_bpc={bpc:.4f}")


if __name__ == "__main__":
    main()
