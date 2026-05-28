"""Filter ToolACE training data to remove clarification/refusal examples.
Only checks assistant turns, not user/system content.
"""
import re
from datasets import load_from_disk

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

ASSISTANT_RE = re.compile(
    r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", re.DOTALL
)

def get_refusal_match(text):
    """Return (assistant_content, matched_pattern) if any assistant turn
    contains a refusal pattern, else (None, None)."""
    for m in ASSISTANT_RE.finditer(text):
        content = m.group(1).lower()
        for p in REFUSAL_PATTERNS:
            if p in content:
                return m.group(1).strip(), p
    return None, None

def main():
    ds = load_from_disk("./data/qwen_train")
    original_count = len(ds)
    print(f"Original count: {original_count}")

    removed_indices = []
    removed_samples = []
    for i, example in enumerate(ds):
        assistant_text, pattern = get_refusal_match(example["text"])
        if assistant_text is not None:
            removed_indices.append(i)
            if len(removed_samples) < 3:
                removed_samples.append((assistant_text, pattern))

    keep_indices = [i for i in range(original_count) if i not in set(removed_indices)]
    filtered = ds.select(keep_indices)

    print(f"Removed: {len(removed_indices)}")
    print(f"Kept: {len(filtered)}")
    print(f"Percentage removed: {len(removed_indices) / original_count * 100:.1f}%")

    print(f"\n--- Sample removed examples (assistant turn that triggered removal) ---")
    for i, (text, pattern) in enumerate(removed_samples):
        print(f"\n[{i+1}] matched pattern: \"{pattern}\"")
        print(f"    assistant: {text[:200]}")

    filtered.save_to_disk("./data/qwen_train_filtered")
    print(f"\nFiltered dataset saved to ./data/qwen_train_filtered")

if __name__ == "__main__":
    main()
