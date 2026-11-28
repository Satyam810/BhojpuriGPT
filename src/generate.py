"""Generate Bhojpuri text from a trained BhojpuriGPT checkpoint."""

import argparse
from pathlib import Path

import torch
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast

DEFAULT_PROMPTS = [
    "भोजपुरी भाषा बहुत",
    "हमरा गाँव में",
    "पटना शहर भारत के",
    "भोजपुरी भाषा के इतिहास",
]


def generate_text(
    model: LlamaForCausalLM,
    tokenizer: PreTrainedTokenizerFast,
    prompt: str,
    max_new_tokens: int = 120,
    temperature: float = 0.8,
    top_p: float = 0.9,
) -> str:
    """Sample a continuation for a single Bhojpuri prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)


def main() -> None:
    """CLI entrypoint for text generation."""
    parser = argparse.ArgumentParser(description="Generate text with BhojpuriGPT.")
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/final_model"))
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt; runs defaults if omitted.")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LlamaForCausalLM.from_pretrained(str(args.model_dir)).to(device)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(args.model_dir))
    model.eval()

    prompts = [args.prompt] if args.prompt else DEFAULT_PROMPTS
    for p in prompts:
        print("prompt:", p)
        print("output:", generate_text(model, tokenizer, p, args.max_new_tokens, args.temperature, args.top_p))
        print()


if __name__ == "__main__":
    main()
