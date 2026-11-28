"""Pretrain BhojpuriGPT (6.0M LlamaForCausalLM) from random initialization."""

import argparse
import gc
import glob
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from datasets import load_from_disk
from transformers import (
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from src import config


class LossGapMonitor(TrainerCallback):
    """Log warning messages for wide train/val loss gaps or stalled high loss."""

    def __init__(self) -> None:
        self.last_train_loss: float | None = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.last_train_loss = logs["loss"]

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics or self.last_train_loss is None:
            return
        eval_loss = metrics.get("eval_loss")
        if eval_loss is None:
            return
        gap = eval_loss - self.last_train_loss
        if gap > 0.6:
            print(f"  [LossGapMonitor] val loss {gap:.2f} above train loss")
        elif eval_loss > 4.5 and state.global_step > 1500:
            print(f"  [LossGapMonitor] both losses still >4.5 at step {state.global_step}")


def find_compatible_checkpoint(checkpoint_dir: Path, vocab_size: int) -> str | bool:
    """Return latest checkpoint matching hidden_size and vocab_size, else False."""
    checkpoints = sorted(
        glob.glob(str(checkpoint_dir / "checkpoint-*")),
        key=lambda p: int(p.split("-")[-1]),
    )
    for ckpt in reversed(checkpoints):
        state_file = os.path.join(ckpt, "trainer_state.json")
        config_file = os.path.join(ckpt, "config.json")
        if not (os.path.isfile(state_file) and os.path.isfile(config_file)):
            continue
        with open(config_file, encoding="utf-8") as f:
            ckpt_cfg = json.load(f)
        if ckpt_cfg.get("hidden_size") == config.HIDDEN_SIZE and ckpt_cfg.get("vocab_size") == vocab_size:
            return ckpt
    return False


def save_loss_plot(history: list[dict], output_path: Path) -> None:
    """Plot train and validation loss curves from Trainer log_history."""
    train_steps, train_losses = [], []
    eval_steps, eval_losses = [], []
    for entry in history:
        if "loss" in entry and "eval_loss" not in entry:
            train_steps.append(entry["step"])
            train_losses.append(entry["loss"])
        if "eval_loss" in entry:
            eval_steps.append(entry["step"])
            eval_losses.append(entry["eval_loss"])

    plt.figure(figsize=(9, 5))
    if train_steps:
        plt.plot(train_steps, train_losses, label="train loss")
    if eval_steps:
        plt.plot(eval_steps, eval_losses, label="validation loss")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.title("BhojpuriGPT training curves")
    plt.legend()
    plt.savefig(str(output_path), dpi=120, bbox_inches="tight")
    plt.close()


def main() -> None:
    """CLI entrypoint for training BhojpuriGPT."""
    parser = argparse.ArgumentParser(description="Train BhojpuriGPT from scratch.")
    parser.add_argument("--project-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--max-steps", type=int, default=-1, help="Override max steps (e.g. 1 for smoke test).")
    parser.add_argument("--early-stop-threshold", type=float, default=config.EARLY_STOP_THRESHOLD)
    parser.add_argument("--no-fp16", action="store_true", help="Disable fp16 (required on CPU).")
    args = parser.parse_args()

    set_seed(config.SEED)
    paths = config.ProjectPaths(args.project_dir)
    paths.ensure()

    packed_train = load_from_disk(str(paths.clean_data_dir / "packed_train"))
    packed_val = load_from_disk(str(paths.clean_data_dir / "packed_val"))
    hf_tokenizer = PreTrainedTokenizerFast.from_pretrained(str(paths.tokenizer_dir))

    llama_cfg = LlamaConfig(
        vocab_size=len(hf_tokenizer),
        hidden_size=config.HIDDEN_SIZE,
        intermediate_size=config.INTERMEDIATE_SIZE,
        num_hidden_layers=config.NUM_LAYERS,
        num_attention_heads=config.NUM_ATTENTION_HEADS,
        num_key_value_heads=config.NUM_KV_HEADS,
        max_position_embeddings=config.MAX_SEQ_LENGTH,
        rms_norm_eps=config.RMS_NORM_EPS,
        rope_parameters={"rope_type": "default", "rope_theta": config.ROPE_THETA},
        attention_dropout=config.ATTENTION_DROPOUT,
        tie_word_embeddings=config.TIE_WORD_EMBEDDINGS,
        pad_token_id=hf_tokenizer.pad_token_id,
        bos_token_id=hf_tokenizer.bos_token_id,
        eos_token_id=hf_tokenizer.eos_token_id,
    )
    model = LlamaForCausalLM(llama_cfg)
    print(f"Model parameters: {model.num_parameters() / 1e6:.2f}M")

    use_fp16 = torch.cuda.is_available() and not args.no_fp16
    training_args = TrainingArguments(
        output_dir=str(paths.checkpoint_dir),
        num_train_epochs=config.NUM_EPOCHS,
        max_steps=args.max_steps,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRAD_ACCUM_STEPS,
        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        warmup_steps=config.WARMUP_RATIO,
        lr_scheduler_type="cosine",
        max_grad_norm=config.MAX_GRAD_NORM,
        fp16=use_fp16,
        optim="adamw_torch",
        gradient_checkpointing=True,
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=config.EVAL_STEPS,
        save_steps=config.SAVE_STEPS,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        eval_accumulation_steps=4,
        logging_steps=config.LOGGING_STEPS,
        logging_first_step=True,
        report_to="none",
        push_to_hub=False,
        dataloader_pin_memory=torch.cuda.is_available(),
        remove_unused_columns=False,
        seed=config.SEED,
    )

    callbacks = [LossGapMonitor()]
    if args.max_steps < 0:
        callbacks.insert(
            0,
            EarlyStoppingCallback(
                early_stopping_patience=config.EARLY_STOP_PATIENCE,
                early_stopping_threshold=args.early_stop_threshold,
            ),
        )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=packed_train,
        eval_dataset=packed_val,
        data_collator=DataCollatorForLanguageModeling(tokenizer=hf_tokenizer, mlm=False),
        callbacks=callbacks,
    )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    resume_from = find_compatible_checkpoint(paths.checkpoint_dir, len(hf_tokenizer))
    trainer.train(resume_from_checkpoint=resume_from)
    trainer.save_model(str(paths.final_model_dir))
    hf_tokenizer.save_pretrained(str(paths.final_model_dir))
    trainer.save_state()
    save_loss_plot(trainer.state.log_history, paths.checkpoint_dir / "loss_curves.png")
    print(f"Saved final model to {paths.final_model_dir}")


if __name__ == "__main__":
    main()
