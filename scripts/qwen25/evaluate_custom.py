"""
Custom BFCL evaluation for Qwen-2.5-7B fine-tuned model.
Loads BFCL v4 simple_python test data, sends to SGLang server, scores with AST matching.
"""
import json
import os
import re
import subprocess
import time
import requests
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


def start_sglang_server(model_path, port=30000):
    cmd = [
        "python3", "-m", "sglang.launch_server",
        "--model-path", model_path,
        "--host", "0.0.0.0",
        "--port", str(port),
        "--mem-fraction-static", "0.85",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    wait_for_server(f"http://localhost:{port}")
    return proc


def load_bfcl_data():
    """Load BFCL v4 simple_python questions and answers."""
    bfcl_dir = os.path.expanduser("~/fc-env/lib/python3.12/site-packages/bfcl_eval/data")

    # Load questions
    q_file = os.path.join(bfcl_dir, "BFCL_v4_simple_python.json")
    questions = {}
    with open(q_file) as f:
        for line in f:
            item = json.loads(line.strip())
            questions[item["id"]] = item

    # Load answers
    a_file = os.path.join(bfcl_dir, "possible_answer", "BFCL_v4_simple_python.json")
    answers = {}
    with open(a_file) as f:
        for line in f:
            item = json.loads(line.strip())
            answers[item["id"]] = item["ground_truth"]

    print(f"Loaded {len(questions)} questions, {len(answers)} answers")
    return questions, answers


def extract_function_call(response_text):
    """Extract function name and arguments from model response."""
    calls = []

    # Try JSON parsing first (tool call format)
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

    # Try <tool_call>JSON</tool_call> format (Qwen native — must come before bracket notation)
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

    # Try bracket notation: [FuncName(param1='val1', param2=42)]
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

    # Try to find function_name(args) pattern in text
    func_pattern = r'(\w[\w.]*)\s*\(\s*(.*?)\s*\)'
    matches = re.findall(func_pattern, response_text)
    for func_name, args_str in matches:
        # Skip common non-function words
        if func_name.lower() in ('if', 'for', 'while', 'return', 'print', 'the', 'a', 'is', 'e'):
            continue
        args = {}
        if args_str.strip():
            for part in re.split(r',\s*', args_str):
                if '=' in part:
                    key, val = part.split('=', 1)
                    args[key.strip()] = val.strip().strip("'\"")
        calls.append({"name": func_name, "arguments": args})
    if calls:
        return calls

    return []


def score_response(extracted_calls, ground_truth, loose=False):
    """Score extracted function calls against ground truth.
    Ground truth format: [{"func_name": {"param": [acceptable_values]}}]
    """
    if not ground_truth or not extracted_calls:
        return False

    for gt_call in ground_truth:
        # gt_call is like {"calculate_triangle_area": {"base": [10], "height": [5]}}
        gt_func_name = list(gt_call.keys())[0]
        gt_params = gt_call[gt_func_name]

        # Find matching function call
        matched = False
        for call in extracted_calls:
            # Check name: exact match first, then substring if loose=True
            name_ok = call["name"] == gt_func_name
            if not name_ok and loose:
                name_ok = gt_func_name in call["name"] or call["name"] in gt_func_name
            if name_ok:
                # Check parameters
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
                        if str(actual) == str(av):
                            value_matched = True
                            break
                        try:
                            if float(actual) == float(av):
                                value_matched = True
                                break
                        except (ValueError, TypeError):
                            pass
                    if not value_matched and "" not in acceptable_values:
                        param_match = False
                        break

                if param_match:
                    matched = True
                    break

        if not matched:
            return False

    return True


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--max-samples", type=int, default=400)
    parser.add_argument("--loose", action="store_true", help="Use loose name matching (substring) with parameter validation")
    parser.add_argument("--model-name", default=None, help="Override output filename (instead of auto-generated from path)")
    parser.add_argument("--no-think", action="store_true", help="Disable thinking mode for Qwen3 models")
    args = parser.parse_args()

    server = None
    api_base = args.api_base or f"http://localhost:{args.port}"

    try:
        r = requests.get(f"{api_base}/health")
        if r.status_code == 200:
            print("Server already running")
    except requests.ConnectionError:
        print(f"Starting SGLang server for {args.model_path}...")
        server = start_sglang_server(args.model_path, args.port)

    try:
        client = OpenAI(base_url=f"{api_base}/v1", api_key="dummy")

        questions, answers = load_bfcl_data()

        # Match questions with answers
        test_ids = sorted(set(questions.keys()) & set(answers.keys()))[:args.max_samples]
        print(f"Evaluating on {len(test_ids)} samples...")

        correct_total = 0
        name_match_total = 0
        evaluated = 0
        results = []

        for i, test_id in enumerate(test_ids):
            try:
                item = questions[test_id]
                gt = answers[test_id]

                # Build messages
                funcs = item.get("function", [])
                if isinstance(funcs, str):
                    funcs = json.loads(funcs)

                question = item.get("question", [])
                if isinstance(question, str):
                    question = [[{"role": "user", "content": question}]]

                # question is [[{role, content}]]
                messages = []
                if funcs:
                    messages.append({
                        "role": "system",
                        "content": f"You are a helpful assistant. You have access to the following tools:\n{json.dumps(funcs, indent=2)}\n\nWhen you need to call a function, output it as: [function_name(param1=value1, param2=value2)]"
                    })

                if isinstance(question, list) and len(question) > 0:
                    turns = question[0] if isinstance(question[0], list) else question
                    for turn in turns:
                        if isinstance(turn, dict):
                            messages.append(turn)
                        else:
                            messages.append({"role": "user", "content": str(turn)})

                extra = {}
                if args.no_think:
                    extra['chat_template_kwargs'] = {'enable_thinking': False}
                response = client.chat.completions.create(
                    model="default",
                    messages=messages,
                    max_tokens=512,
                    temperature=0,
                    extra_body=extra if extra else None,
                )

                response_text = response.choices[0].message.content or ""
                extracted = extract_function_call(response_text)

                # Check if function name is correct (exact match only)
                gt_func_names = [list(g.keys())[0] for g in gt]
                name_correct = any(
                    any(c["name"] == gt_name for c in extracted)
                    for gt_name in gt_func_names
                ) if extracted else False

                # Full score (name + params)
                is_correct = score_response(extracted, gt, loose=args.loose)

                if name_correct:
                    name_match_total += 1
                if is_correct:
                    correct_total += 1
                evaluated += 1

                results.append({
                    "id": test_id,
                    "name_correct": name_correct,
                    "full_correct": is_correct,
                    "response": response_text[:300],
                    "extracted": [{"name": c["name"], "args": str(c.get("arguments", {}))[:100]} for c in extracted],
                    "ground_truth": str(gt)[:200],
                })

                if (i + 1) % 50 == 0:
                    print(f"  [{i+1}/{len(test_ids)}] Name accuracy: {name_match_total}/{evaluated} = {name_match_total/max(evaluated,1):.1%} | Full accuracy: {correct_total}/{evaluated} = {correct_total/max(evaluated,1):.1%}")

            except Exception as e:
                print(f"  Error on {test_id}: {e}")
                evaluated += 1

        # Final report
        print(f"\n{'='*60}")
        print(f"BFCL Evaluation Results")
        print(f"{'='*60}")
        print(f"Model: {args.model_path}")
        print(f"Samples evaluated: {evaluated}")
        print(f"Function name accuracy: {name_match_total}/{evaluated} = {name_match_total/max(evaluated,1):.1%}")
        mode = "loose" if args.loose else "strict"
        print(f"Full accuracy ({mode}, name+params): {correct_total}/{evaluated} = {correct_total/max(evaluated,1):.1%}")
        print(f"{'='*60}")

        # Save results
        os.makedirs("./eval_results", exist_ok=True)
        if args.model_name:
            output_name = args.model_name
        else:
            parts = args.model_path.rstrip("/").split("/")
            output_name = "_".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
            mode_suffix = "_loose" if args.loose else "_strict"
            output_name = output_name + mode_suffix
        with open(f"./eval_results/{output_name}_results.json", "w") as f:
            json.dump({
                "model": args.model_path,
                "name_accuracy": name_match_total / max(evaluated, 1),
                "full_accuracy": correct_total / max(evaluated, 1),
                "name_correct": name_match_total,
                "full_correct": correct_total,
                "total": evaluated,
                "details": results,
            }, f, indent=2)
        print(f"Results saved to ./eval_results/{output_name}_results.json")

    finally:
        if server:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
