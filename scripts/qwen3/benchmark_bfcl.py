"""
Benchmark with real BFCL function-calling prompts.
Loads 50 random BFCL v4 simple_python samples for realistic prompt lengths.
"""
import asyncio
import time
import json
import random
import argparse
import os
import numpy as np
from openai import AsyncOpenAI


def load_bfcl_prompts(n=50, seed=42):
    """Load n random BFCL samples, format as chat messages with tool defs in system prompt."""
    bfcl_dir = os.path.expanduser("~/fc-env/lib/python3.12/site-packages/bfcl_eval/data")
    q_file = os.path.join(bfcl_dir, "BFCL_v4_simple_python.json")

    with open(q_file) as f:
        items = [json.loads(line.strip()) for line in f]

    rng = random.Random(seed)
    samples = rng.sample(items, min(n, len(items)))

    prompts = []
    for item in samples:
        funcs = item.get("function", [])
        if isinstance(funcs, str):
            funcs = json.loads(funcs)

        question = item.get("question", [])
        if isinstance(question, str):
            question = [[{"role": "user", "content": question}]]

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

        prompts.append({"messages": messages})

    return prompts


async def single_request(client, prompt, request_id, extra_body=None):
    """Make a single request and measure timing."""
    start = time.perf_counter()
    first_token_time = None
    tokens_generated = 0

    try:
        kwargs = dict(
            model="default",
            messages=prompt["messages"],
            max_tokens=256,
            temperature=0,
            stream=True,
        )
        if extra_body:
            kwargs["extra_body"] = extra_body

        stream = await client.chat.completions.create(**kwargs)

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                tokens_generated += 1

        end = time.perf_counter()

        return {
            "request_id": request_id,
            "ttft": (first_token_time - start) if first_token_time else None,
            "total_latency": end - start,
            "tokens_generated": tokens_generated,
            "tpot": (end - first_token_time) / max(tokens_generated - 1, 1) if first_token_time and tokens_generated > 1 else None,
            "success": True,
        }
    except Exception as e:
        return {
            "request_id": request_id,
            "error": str(e),
            "success": False,
            "total_latency": time.perf_counter() - start,
        }


async def run_benchmark(api_base, concurrency, num_requests, prompts, extra_body=None):
    """Run benchmark at specified concurrency level."""
    client = AsyncOpenAI(base_url=f"{api_base}/v1", api_key="dummy")
    semaphore = asyncio.Semaphore(concurrency)

    async def bounded_request(prompt, rid):
        async with semaphore:
            return await single_request(client, prompt, rid, extra_body)

    # Warmup
    warmup_tasks = [
        bounded_request(prompts[i % len(prompts)], -1)
        for i in range(min(10, concurrency))
    ]
    await asyncio.gather(*warmup_tasks)

    # Measured run
    tasks = [
        bounded_request(prompts[i % len(prompts)], i)
        for i in range(num_requests)
    ]

    start = time.perf_counter()
    results = await asyncio.gather(*tasks)
    wall_time = time.perf_counter() - start

    return results, wall_time


def report(results, wall_time, concurrency):
    """Generate benchmark report and return metrics dict."""
    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    ttfts = [r["ttft"] for r in successful if r["ttft"] is not None]
    latencies = [r["total_latency"] for r in successful]
    tpots = [r["tpot"] for r in successful if r["tpot"] is not None]
    total_tokens = sum(r["tokens_generated"] for r in successful)

    if not ttfts or not tpots:
        print(f"  concurrency={concurrency}: no valid results ({len(failed)} failed)")
        return None

    print(f"  c={concurrency:>2}: {total_tokens/wall_time:>7.0f} tok/s | "
          f"TTFT p50={np.percentile(ttfts,50)*1000:>6.1f}ms p99={np.percentile(ttfts,99)*1000:>6.1f}ms | "
          f"TPOT p50={np.percentile(tpots,50)*1000:>5.1f}ms | "
          f"Lat p99={np.percentile(latencies,99)*1000:>7.1f}ms | "
          f"{len(successful)}/{len(results)} ok")

    return {
        "concurrency": concurrency,
        "throughput_tok_s": round(total_tokens / wall_time, 1),
        "req_s": round(len(successful) / wall_time, 2),
        "ttft_p50_ms": round(np.percentile(ttfts, 50) * 1000, 1),
        "ttft_p99_ms": round(np.percentile(ttfts, 99) * 1000, 1),
        "tpot_p50_ms": round(np.percentile(tpots, 50) * 1000, 1),
        "tpot_p99_ms": round(np.percentile(tpots, 99) * 1000, 1),
        "latency_p99_ms": round(np.percentile(latencies, 99) * 1000, 1),
        "success_rate": round(len(successful) / len(results), 4),
        "total_tokens": total_tokens,
        "wall_time_s": round(wall_time, 2),
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-base", default="http://localhost:30000")
    parser.add_argument("--num-requests", type=int, default=200)
    parser.add_argument("--num-prompts", type=int, default=50)
    parser.add_argument("--config-name", default="baseline", help="Label for results file")
    parser.add_argument("--output-dir", default="./eval_results/qwen3")
    parser.add_argument("--no-think", action="store_true", help="Disable Qwen3 thinking mode")
    args = parser.parse_args()

    extra_body = None
    if args.no_think:
        extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

    print(f"Loading {args.num_prompts} BFCL prompts...")
    prompts = load_bfcl_prompts(n=args.num_prompts)
    print(f"Loaded {len(prompts)} prompts")

    all_results = {}
    concurrency_levels = [1, 8, 16, 32, 64]

    print(f"\nBenchmark: {args.config_name}")
    print("-" * 100)

    for concurrency in concurrency_levels:
        results, wall_time = await run_benchmark(
            args.api_base, concurrency, args.num_requests, prompts, extra_body
        )
        metrics = report(results, wall_time, concurrency)
        if metrics:
            all_results[str(concurrency)] = metrics

    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(args.output_dir, f"bench_{args.config_name}.json")
    with open(out_file, "w") as f:
        json.dump({"config": args.config_name, "results": all_results}, f, indent=2)
    print(f"\nResults saved to {out_file}")


if __name__ == "__main__":
    asyncio.run(main())
