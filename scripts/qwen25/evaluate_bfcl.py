"""
Evaluate fine-tuned model on BFCL Python subset.
Starts a local vLLM/SGLang server and runs BFCL eval against it.
"""
import subprocess
import time
import argparse
import requests
import json
import signal
import sys
import os


def wait_for_server(url, timeout=300):
    """Wait for serving endpoint to be ready."""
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
    """Start SGLang server in background."""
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


def run_bfcl_eval(model_name, api_base, test_category="simple_python"):
    """Run BFCL evaluation against a local OpenAI-compatible endpoint."""
    # BFCL expects an OpenAI-compatible API
    os.environ["OPENAI_API_KEY"] = "dummy"
    os.environ["OPENAI_BASE_URL"] = f"{api_base}/v1"

    # Generate responses
    subprocess.run([
        "bfcl", "generate",
        "--model", model_name,
        "--test-category", test_category,
        "--num-threads", "1",
        "--backend", "openai",
    ], check=True)

    # Score
    subprocess.run([
        "bfcl", "evaluate",
        "--model", model_name,
        "--test-category", test_category,
    ], check=True)

    print(f"\nResults saved to score/{model_name}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, help="Path to merged model")
    parser.add_argument("--model-name", required=True, help="Name for BFCL results")
    parser.add_argument("--port", type=int, default=30000)
    args = parser.parse_args()

    server = None
    try:
        print(f"Starting SGLang server for {args.model_path}...")
        server = start_sglang_server(args.model_path, args.port)

        print("Running BFCL evaluation (Python subset)...")
        run_bfcl_eval(
            model_name=args.model_name,
            api_base=f"http://localhost:{args.port}",
            test_category="simple_python",
        )
    finally:
        if server:
            server.terminate()
            server.wait()
