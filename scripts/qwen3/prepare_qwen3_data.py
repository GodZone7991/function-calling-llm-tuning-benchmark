"""
Prepare ToolACE data for Qwen3 fine-tuning.
- Loads raw ToolACE-Qwen-cleaned from HuggingFace
- Filters refusal patterns from assistant turns (same 537-example filter as Qwen2.5)
- Formats with Qwen3 tokenizer + apply_chat_template(tools=tools, enable_thinking=False)
- Saves train/val splits
"""
import json
import re
from datasets import load_dataset
from transformers import AutoTokenizer

REFUSAL_PATTERNS = [
    "[no need to ask]",
    "i need more information",
    "could you clarify",
    "the following parameters are required",
    "lacks the required parameters",
    "please provide",
    "i need the",
    "request additional",
]


def has_refusal(conversations):
    """Check if any assistant turn contains a refusal pattern."""
    for turn in conversations:
        if turn.get("role") == "assistant":
            content = turn.get("content", "") or ""
            content_lower = content.lower()
            for pattern in REFUSAL_PATTERNS:
                if pattern in content_lower:
                    return True
    return False


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--output-train", default="./data/qwen3_train_filtered")
    parser.add_argument("--output-val", default="./data/qwen3_val")
    parser.add_argument("--max-length", type=int, default=16000)
    parser.add_argument("--test-size", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    print("Loading ToolACE-Qwen-cleaned dataset...")
    ds = load_dataset("tryumanshow/ToolACE-Qwen-cleaned", split="train")
    print(f"Total raw examples: {len(ds)}")

    # Filter refusals on raw conversations (before formatting)
    keep_indices = []
    filtered_count = 0
    for i, example in enumerate(ds):
        conversations = json.loads(example["conversations"])
        if has_refusal(conversations):
            filtered_count += 1
        else:
            keep_indices.append(i)

    print(f"Filtered {filtered_count} refusal examples ({filtered_count/len(ds)*100:.1f}%)")
    ds = ds.select(keep_indices)
    print(f"Remaining: {len(ds)}")

    # Format with Qwen3 tokenizer (thinking disabled)
    def format_example(example):
        tools = json.loads(example["tools"])
        conversations = json.loads(example["conversations"])
        text = tokenizer.apply_chat_template(
            conversations,
            tokenize=False,
            tools=tools,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        return {"text": text}

    print("Formatting with Qwen3 chat template (thinking disabled)...")
    ds = ds.map(format_example, num_proc=4)

    # Filter excessively long examples
    before = len(ds)
    ds = ds.filter(lambda x: len(x["text"]) < args.max_length)
    print(f"Filtered {before - len(ds)} examples exceeding {args.max_length} chars")

    # Train/val split (same seed as Qwen2.5 for consistency)
    split = ds.train_test_split(test_size=args.test_size, seed=args.seed)
    split["train"].save_to_disk(args.output_train)
    split["test"].save_to_disk(args.output_val)

    print(f"\nQwen3 train: {len(split['train'])}, val: {len(split['test'])}")
    print(f"Saved to {args.output_train} and {args.output_val}")

    # Verify a sample
    sample = split["train"][0]["text"]
    print(f"\n=== Sample (first 500 chars) ===")
    print(sample[:500])


if __name__ == "__main__":
    main()
