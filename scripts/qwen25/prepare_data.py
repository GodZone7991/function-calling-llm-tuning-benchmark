"""
Prepare ToolACE data for fine-tuning.
- For Qwen: use ToolACE-Qwen-cleaned (already in correct format)
- For Llama: convert original ToolACE to Llama chat format
"""
import json
import re
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer


def prepare_qwen_data():
    """Load pre-cleaned ToolACE for Qwen-2.5."""
    ds = load_dataset("tryumanshow/ToolACE-Qwen-cleaned", split="train")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

    def format_example(example):
        tools = json.loads(example["tools"])
        conversations = json.loads(example["conversations"])
        text = tokenizer.apply_chat_template(
            conversations,
            tokenize=False,
            tools=tools,
            add_generation_prompt=False,
        )
        return {"text": text}

    ds = ds.map(format_example, num_proc=4)

    # Filter out excessively long examples
    ds = ds.filter(lambda x: len(x["text"]) < 16000)

    # Train/val split
    split = ds.train_test_split(test_size=0.02, seed=42)
    split["train"].save_to_disk("./data/qwen_train")
    split["test"].save_to_disk("./data/qwen_val")

    print(f"Qwen train: {len(split['train'])}, val: {len(split['test'])}")
    return split


def parse_toolace_function_call(text):
    """Parse ToolACE bracket notation: [FuncName(param1='val1', param2=42)]"""
    pattern = r'\[(\w+)\((.*?)\)\]'
    matches = re.findall(pattern, text, re.DOTALL)
    tool_calls = []
    for func_name, args_str in matches:
        # Parse arguments
        args = {}
        if args_str.strip():
            # Simple key=value parsing
            for part in re.split(r',\s*(?=\w+=)', args_str):
                if '=' in part:
                    key, val = part.split('=', 1)
                    key = key.strip()
                    val = val.strip().strip("'\"")
                    # Try to parse as number/bool
                    try:
                        val = json.loads(val)
                    except (json.JSONDecodeError, ValueError):
                        pass
                    args[key] = val
        tool_calls.append({
            "function": {"name": func_name, "arguments": json.dumps(args)}
        })
    return tool_calls


def extract_tools_from_system(system_text):
    """Extract function definitions from ToolACE system prompts."""
    # ToolACE system prompts contain function schemas in a specific format
    tools = []
    # Look for function definitions between markers
    func_pattern = r"Function:\n(.*?)(?=Function:|$)"
    blocks = re.split(r'(?=\nFunction:)', system_text)

    # Simplified: just pass the whole system prompt as context
    return system_text


def prepare_llama_data():
    """Convert original ToolACE to Llama-3.1 chat format."""
    ds = load_dataset("Team-ACE/ToolACE", split="train")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3.1-8B-Instruct")

    def format_example(example):
        messages = [{"role": "system", "content": example["system"]}]

        for turn in example["conversations"]:
            role = turn["from"]
            content = turn["value"]

            if role == "user":
                messages.append({"role": "user", "content": content})
            elif role == "assistant":
                # Check if it contains function calls
                if '[' in content and '(' in content:
                    tool_calls = parse_toolace_function_call(content)
                    if tool_calls:
                        messages.append({
                            "role": "assistant",
                            "content": content,  # Keep original format for Llama
                        })
                    else:
                        messages.append({"role": "assistant", "content": content})
                else:
                    messages.append({"role": "assistant", "content": content})
            elif role == "tool":
                messages.append({"role": "assistant", "content": f"Tool result: {content}"})

        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        return {"text": text, "messages": messages}

    ds = ds.map(format_example, num_proc=4)
    ds = ds.filter(lambda x: len(x["text"]) < 16000)

    split = ds.train_test_split(test_size=0.02, seed=42)
    split["train"].save_to_disk("./data/llama_train")
    split["test"].save_to_disk("./data/llama_val")

    print(f"Llama train: {len(split['train'])}, val: {len(split['test'])}")
    return split


if __name__ == "__main__":
    print("=== Preparing Qwen data ===")
    prepare_qwen_data()
    print("\n=== Preparing Llama data ===")
    prepare_llama_data()
