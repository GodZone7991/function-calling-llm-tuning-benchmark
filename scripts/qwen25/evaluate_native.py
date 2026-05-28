"""
BFCL evaluation with native tools support.
Adds --native-tools mode that uses OpenAI tools= API parameter
to match Qwen's training format (<tools> XML block).
"""
import json
import os
import re
import requests
import time
import traceback
from openai import OpenAI


def wait_for_server(url, timeout=300):
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = requests.get(f"{url}/health")
            if r.status_code == 200:
                print(f"Server ready in {time.time() - start:.0f}s")
                return True
        except requests.ConnectionError:
            pass
        time.sleep(5)
    raise TimeoutError(f"Server not ready after {timeout}s")


def load_bfcl_data():
    bfcl_dir = os.path.expanduser("~/fc-env/lib/python3.12/site-packages/bfcl_eval/data")
    q_file = os.path.join(bfcl_dir, "BFCL_v4_simple_python.json")
    a_file = os.path.join(bfcl_dir, "possible_answer", "BFCL_v4_simple_python.json")

    questions = {}
    with open(q_file) as f:
        for line in f:
            item = json.loads(line.strip())
            questions[item["id"]] = item

    answers = {}
    with open(a_file) as f:
        for line in f:
            item = json.loads(line.strip())
            answers[item["id"]] = item["ground_truth"]

    print(f"Loaded {len(questions)} questions, {len(answers)} answers")
    return questions, answers


# --- Schema sanitization for native tools mode ---

def sanitize_type(t):
    """Convert BFCL types to valid JSON Schema types."""
    mapping = {
        "dict": "object",
        "float": "number",
        "tuple": "array",
        "any": "string",
    }
    return mapping.get(t, t)


def sanitize_property(pdef):
    """Clean a single property definition for OpenAI tools format."""
    if not isinstance(pdef, dict):
        return {"type": "string"}

    clean = {}
    ptype = pdef.get("type", "string")
    clean["type"] = sanitize_type(ptype)

    if "description" in pdef and pdef["description"]:
        clean["description"] = str(pdef["description"])

    if "enum" in pdef:
        clean["enum"] = pdef["enum"]

    if "items" in pdef:
        items = pdef["items"]
        if isinstance(items, dict):
            clean["items"] = sanitize_property(items)
        else:
            clean["items"] = {"type": "string"}

    return clean


def bfcl_funcs_to_openai_tools(funcs):
    """Convert BFCL function definitions to OpenAI tools format.
    Passes function names as-is (including dots) — SGLang accepts them.
    """
    tools = []
    for func in funcs:
        params = func.get("parameters", {})
        properties = {}
        required = params.get("required", [])

        for pname, pdef in params.get("properties", {}).items():
            properties[pname] = sanitize_property(pdef)

        tool = {
            "type": "function",
            "function": {
                "name": func["name"],
                "description": func.get("description", "") or "",
                "parameters": {
                    "type": "object",
                    "properties": properties,
                }
            }
        }
        if required:
            tool["function"]["parameters"]["required"] = required

        tools.append(tool)
    return tools


# --- Response extraction ---

def extract_function_call(response_text):
    """Extract function calls from model text response.
    Only: JSON, <tool_call> XML, bracket [func()] notation. No generic fallback.
    """
    calls = []

    # 1. Try JSON parsing
    try:
        parsed = json.loads(response_text)
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict):
                    if "name" in item:
                        calls.append({"name": item["name"], "arguments": item.get("arguments", {})})
                    elif "function" in item:
                        fn = item["function"]
                        calls.append({"name": fn.get("name", ""), "arguments": fn.get("arguments", {})})
        elif isinstance(parsed, dict):
            if "name" in parsed:
                calls.append({"name": parsed["name"], "arguments": parsed.get("arguments", {})})
        if calls:
            return calls
    except (json.JSONDecodeError, TypeError):
        pass

    # 2. Try <tool_call>JSON</tool_call> format (Qwen native)
    tool_call_pattern = r'<tool_call>\s*(\{.*?\})\s*</tool_call>'
    matches = re.findall(tool_call_pattern, response_text, re.DOTALL)
    for match in matches:
        try:
            parsed = json.loads(match)
            args = parsed.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            calls.append({"name": parsed.get("name", ""), "arguments": args})
        except json.JSONDecodeError:
            pass
    if calls:
        return calls

    # 3. Try bracket notation: [FuncName(param1='val1', param2=42)]
    bracket_pattern = r'\[(\w[\w.]*)\((.*?)\)\]'
    matches = re.findall(bracket_pattern, response_text, re.DOTALL)
    for func_name, args_str in matches:
        args = {}
        if args_str.strip():
            for part in re.split(r',\s*(?=\w+=)', args_str):
                if '=' in part:
                    key, val = part.split('=', 1)
                    key = key.strip()
                    val = val.strip().strip("'\"")
                    try:
                        val = json.loads(val)
                    except (json.JSONDecodeError, ValueError):
                        pass
                    args[key] = val
        calls.append({"name": func_name, "arguments": args})
    if calls:
        return calls

    # No structured format matched. No generic fallback.
    return []


def extract_from_tool_calls(message):
    """Extract function calls from OpenAI tool_calls response field."""
    calls = []
    if not message.tool_calls:
        return calls
    for tc in message.tool_calls:
        args = tc.function.arguments
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        calls.append({"name": tc.function.name, "arguments": args})
    return calls


# --- Scoring ---

def normalize_numeric(val):
    """Recursively convert ints to floats in nested structures for comparison."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, list):
        return [normalize_numeric(v) for v in val]
    if isinstance(val, dict):
        return {k: normalize_numeric(v) for k, v in val.items()}
    return val


def values_match(actual, av):
    """Compare values with normalization for booleans, lists, int/float, etc."""
    if actual == av:
        return True
    # Case-insensitive string comparison (True vs true)
    if str(actual).lower() == str(av).lower():
        return True
    # Numeric normalization (handles [3, 2, -4] vs [3.0, 2.0, -4.0])
    try:
        if normalize_numeric(actual) == normalize_numeric(av):
            return True
    except (TypeError, ValueError):
        pass
    # JSON normalization (dict ordering, spacing)
    try:
        if json.dumps(actual, sort_keys=True) == json.dumps(av, sort_keys=True):
            return True
    except (TypeError, ValueError):
        pass
    # Float comparison for scalars
    try:
        if float(actual) == float(av):
            return True
    except (ValueError, TypeError):
        pass
    return False


def names_match(call_name, gt_name, strict=True):
    """Match function names. Strict=exact. Loose=suffix on last dotted component."""
    if call_name == gt_name:
        return True
    if strict:
        return False
    gt_suffix = gt_name.rsplit(".", 1)[-1]
    call_suffix = call_name.rsplit(".", 1)[-1]
    return call_suffix == gt_suffix


def score_response(extracted_calls, ground_truth, strict_name=True):
    """Score extracted function calls against ground truth."""
    if not ground_truth or not extracted_calls:
        return False

    for gt_call in ground_truth:
        gt_func_name = list(gt_call.keys())[0]
        gt_params = gt_call[gt_func_name]

        matched = False
        for call in extracted_calls:
            if names_match(call["name"], gt_func_name, strict=strict_name):
                args = call.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}

                param_match = True
                for param_name, acceptable_values in gt_params.items():
                    if param_name not in args:
                        if "" in acceptable_values or len(acceptable_values) == 0:
                            continue
                        param_match = False
                        break

                    actual = args[param_name]
                    value_matched = False
                    for av in acceptable_values:
                        if av == "":
                            continue
                        if values_match(actual, av):
                            value_matched = True
                            break
                    if not value_matched and "" not in acceptable_values:
                        param_match = False
                        break

                if param_match:
                    matched = True
                    break

        if not matched:
            return False

    return True


# --- Main ---

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, help="Model path (for server) or label")
    parser.add_argument("--model-name", default=None, help="Override model name for results files")
    parser.add_argument("--api-base", default="http://localhost:30000")
    parser.add_argument("--max-samples", type=int, default=400)
    parser.add_argument("--native-tools", action="store_true",
                        help="Use OpenAI tools= API parameter (matches Qwen training format)")
    args = parser.parse_args()

    model_name = args.model_name or os.path.basename(args.model_path.rstrip("/"))
    mode_label = "native" if args.native_tools else "text"

    client = OpenAI(base_url=f"{args.api_base}/v1", api_key="dummy")
    questions, answers = load_bfcl_data()

    test_ids = sorted(set(questions.keys()) & set(answers.keys()))[:args.max_samples]
    print(f"Evaluating {model_name} on {len(test_ids)} samples (mode={mode_label})...")

    strict_total = 0
    loose_total = 0
    name_match_total = 0
    evaluated = 0
    api_errors = 0
    results = []

    for i, test_id in enumerate(test_ids):
        try:
            item = questions[test_id]
            gt = answers[test_id]

            funcs = item.get("function", [])
            if isinstance(funcs, str):
                funcs = json.loads(funcs)

            question = item.get("question", [])
            if isinstance(question, str):
                question = [[{"role": "user", "content": question}]]

            # Build user messages
            user_messages = []
            if isinstance(question, list) and len(question) > 0:
                turns = question[0] if isinstance(question[0], list) else question
                for turn in turns:
                    if isinstance(turn, dict):
                        user_messages.append(turn)
                    else:
                        user_messages.append({"role": "user", "content": str(turn)})

            if args.native_tools:
                # Native tools mode: pass tools via API parameter
                tools = bfcl_funcs_to_openai_tools(funcs) if funcs else None
                try:
                    response = client.chat.completions.create(
                        model="default",
                        messages=user_messages,
                        tools=tools,
                        max_tokens=512,
                        temperature=0,
                    )
                except Exception as e:
                    # Schema validation error — count as incorrect
                    api_errors += 1
                    evaluated += 1
                    if api_errors <= 5:
                        print(f"  API error on {test_id}: {e}")
                    elif api_errors == 6:
                        print(f"  ... suppressing further API errors")
                    results.append({
                        "id": test_id, "strict_correct": False, "loose_correct": False,
                        "error": str(e)[:200],
                    })
                    continue

                msg = response.choices[0].message
                extracted = extract_from_tool_calls(msg)
                if not extracted:
                    # Fall back to content parsing
                    response_text = msg.content or ""
                    extracted = extract_function_call(response_text)
                response_text = msg.content or "(tool_calls)"
            else:
                # Text-based mode: tools in system prompt
                messages = []
                if funcs:
                    messages.append({
                        "role": "system",
                        "content": f"You are a helpful assistant. You have access to the following tools:\n{json.dumps(funcs, indent=2)}\n\nWhen you need to call a function, output it as: [function_name(param1=value1, param2=value2)]"
                    })
                messages.extend(user_messages)

                response = client.chat.completions.create(
                    model="default",
                    messages=messages,
                    max_tokens=512,
                    temperature=0,
                )
                response_text = response.choices[0].message.content or ""
                extracted = extract_function_call(response_text)

            # Score
            gt_func_names = [list(g.keys())[0] for g in gt]
            name_correct = any(
                any(c["name"] == gt_name for c in extracted)
                for gt_name in gt_func_names
            ) if extracted else False

            is_strict = score_response(extracted, gt, strict_name=True)
            is_loose = score_response(extracted, gt, strict_name=False)

            if name_correct:
                name_match_total += 1
            if is_strict:
                strict_total += 1
            if is_loose:
                loose_total += 1
            evaluated += 1

            results.append({
                "id": test_id,
                "name_correct": name_correct,
                "strict_correct": is_strict,
                "loose_correct": is_loose,
                "response": response_text[:300],
                "extracted": [{"name": c["name"], "args": str(c.get("arguments", {}))[:100]} for c in extracted],
                "ground_truth": str(gt)[:200],
            })

            if (i + 1) % 50 == 0:
                print(f"  [{i+1}/{len(test_ids)}] Strict: {strict_total}/{evaluated} = {strict_total/max(evaluated,1):.1%} | Loose: {loose_total}/{evaluated} = {loose_total/max(evaluated,1):.1%}")

        except Exception as e:
            print(f"  Error on {test_id}: {e}")
            traceback.print_exc()
            evaluated += 1

    strict_acc = strict_total / max(evaluated, 1)
    loose_acc = loose_total / max(evaluated, 1)
    name_acc = name_match_total / max(evaluated, 1)

    print(f"\n{'='*60}")
    print(f"BFCL Evaluation Results ({mode_label} mode)")
    print(f"{'='*60}")
    print(f"Model: {model_name}")
    print(f"Mode: {mode_label}")
    print(f"Samples evaluated: {evaluated}")
    if api_errors:
        print(f"API errors (counted as incorrect): {api_errors}")
    print(f"Name accuracy (exact): {name_match_total}/{evaluated} = {name_acc:.1%}")
    print(f"Strict accuracy: {strict_total}/{evaluated} = {strict_acc:.1%}")
    print(f"Loose accuracy: {loose_total}/{evaluated} = {loose_acc:.1%}")
    print(f"{'='*60}")

    os.makedirs("./eval_results", exist_ok=True)
    out_file = f"./eval_results/{model_name}_{mode_label}_results.json"
    with open(out_file, "w") as f:
        json.dump({
            "model": args.model_path,
            "model_name": model_name,
            "mode": mode_label,
            "name_accuracy": name_acc,
            "strict_accuracy": strict_acc,
            "loose_accuracy": loose_acc,
            "name_correct": name_match_total,
            "strict_correct": strict_total,
            "loose_correct": loose_total,
            "api_errors": api_errors,
            "total": evaluated,
            "details": results,
        }, f, indent=2)
    print(f"Results saved to {out_file}")


if __name__ == "__main__":
    main()
