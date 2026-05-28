"""
Evaluate on ToolACE holdout set.
Extracts the prompt (everything up to the last assistant turn),
sends to SGLang, compares response to the expected assistant output.
"""
import json
import os
import re
import requests
from datasets import load_from_disk
from openai import OpenAI


def extract_prompt_and_expected(text):
    """Split a formatted training example into prompt messages and expected response."""
    # Split on <|im_start|> to get turns
    turns = re.split(r'<\|im_start\|>', text)
    messages = []
    expected = None

    for turn in turns:
        turn = turn.strip()
        if not turn:
            continue
        # Remove trailing <|im_end|>
        turn = turn.replace('<|im_end|>', '').strip()

        if turn.startswith('system\n'):
            content = turn[len('system\n'):]
            messages.append({"role": "system", "content": content})
        elif turn.startswith('user\n'):
            content = turn[len('user\n'):]
            messages.append({"role": "user", "content": content})
        elif turn.startswith('assistant\n'):
            content = turn[len('assistant\n'):]
            # Keep building messages until the last assistant turn
            expected = content
            messages.append({"role": "assistant", "content": content})
        elif turn.startswith('tool\n'):
            content = turn[len('tool\n'):]
            messages.append({"role": "tool", "content": content})

    if not expected or not messages:
        return None, None

    # Find the last user message - everything up to that is the prompt
    last_user_idx = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            last_user_idx = i
            break

    if last_user_idx is None:
        return None, None

    # Prompt is everything up to and including the last user message
    prompt_messages = messages[:last_user_idx + 1]
    # Expected is the assistant response after the last user message
    expected_response = messages[last_user_idx + 1]["content"] if last_user_idx + 1 < len(messages) else expected

    return prompt_messages, expected_response


def extract_tool_calls(text):
    """Extract tool call names from text."""
    calls = set()

    # <tool_call>{"name": "X", ...}</tool_call>
    pattern = r'<tool_call>\s*(\{.*?\})\s*</tool_call>'
    for match in re.findall(pattern, text, re.DOTALL):
        try:
            parsed = json.loads(match)
            if "name" in parsed:
                calls.add(parsed["name"])
        except json.JSONDecodeError:
            pass

    # Also check for function names in bracket notation
    bracket = r'\[(\w[\w.]*)\('
    for match in re.findall(bracket, text):
        calls.add(match)

    return calls


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--api-base", default="http://localhost:30000")
    parser.add_argument("--max-samples", type=int, default=200)
    args = parser.parse_args()

    client = OpenAI(base_url=f"{args.api_base}/v1", api_key="dummy")
    val = load_from_disk("/home/rvasiliev39/scripts/data/qwen_val")

    correct_calls = 0
    made_a_call = 0
    evaluated = 0
    samples_with_tool_calls = 0

    for i, item in enumerate(val):
        if i >= args.max_samples:
            break

        text = item["text"]
        prompt_messages, expected = extract_prompt_and_expected(text)

        if not prompt_messages or not expected:
            continue

        # Only evaluate samples where the expected response is a tool call
        expected_tools = extract_tool_calls(expected)
        if not expected_tools:
            continue

        samples_with_tool_calls += 1

        try:
            # Filter out tool/assistant messages that SGLang might not handle
            clean_messages = [m for m in prompt_messages if m["role"] in ("system", "user")]

            response = client.chat.completions.create(
                model="default",
                messages=clean_messages,
                max_tokens=512,
                temperature=0,
            )

            response_text = response.choices[0].message.content or ""
            response_tools = extract_tool_calls(response_text)

            evaluated += 1

            if response_tools:
                made_a_call += 1

            # Check if the model called the right function(s)
            if expected_tools & response_tools:  # At least one matching tool call
                correct_calls += 1

            if (evaluated) % 25 == 0:
                call_rate = made_a_call / max(evaluated, 1)
                acc = correct_calls / max(evaluated, 1)
                print(f"  [{evaluated}] Call rate: {made_a_call}/{evaluated} = {call_rate:.1%} | Correct: {correct_calls}/{evaluated} = {acc:.1%}")

        except Exception as e:
            print(f"  Error on sample {i}: {e}")
            evaluated += 1

    call_rate = made_a_call / max(evaluated, 1)
    accuracy = correct_calls / max(evaluated, 1)

    print(f"\n{'='*60}")
    print(f"ToolACE Holdout Evaluation")
    print(f"{'='*60}")
    print(f"Model: {args.model_name}")
    print(f"Samples with tool calls: {samples_with_tool_calls}")
    print(f"Evaluated: {evaluated}")
    print(f"Made a function call: {made_a_call}/{evaluated} = {call_rate:.1%}")
    print(f"Correct function name: {correct_calls}/{evaluated} = {accuracy:.1%}")
    print(f"{'='*60}")

    os.makedirs("./eval_results", exist_ok=True)
    with open(f"./eval_results/{args.model_name}_toolace.json", "w") as f:
        json.dump({
            "model": args.model_name,
            "call_rate": call_rate,
            "accuracy": accuracy,
            "made_call": made_a_call,
            "correct": correct_calls,
            "evaluated": evaluated,
        }, f, indent=2)


if __name__ == "__main__":
    main()
