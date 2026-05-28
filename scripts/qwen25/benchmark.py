"""
Benchmark the served model under production-like concurrency.
Measures TTFT, TPOT, throughput, and p99 latency.
"""
import asyncio
import time
import json
import argparse
import numpy as np
from openai import AsyncOpenAI


# Sample function-calling prompts for benchmarking
BENCHMARK_PROMPTS = [
    {
        "messages": [
            {"role": "system", "content": "You are a financial assistant. You have access to these functions: get_account_balance(account_id: str), transfer_funds(from_account: str, to_account: str, amount: float, currency: str), get_transaction_history(account_id: str, start_date: str, end_date: str)"},
            {"role": "user", "content": "Check the balance of account ACC-12345"},
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a financial assistant. You have access to these functions: detect_fraud(transaction_id: str), flag_suspicious_activity(account_id: str, reason: str), get_risk_score(account_id: str)"},
            {"role": "user", "content": "Check the risk score for account ACC-99887 and flag it if suspicious"},
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a financial assistant. You have access to these functions: get_exchange_rate(from_currency: str, to_currency: str), convert_amount(amount: float, from_currency: str, to_currency: str)"},
            {"role": "user", "content": "Convert 5000 EUR to USD"},
        ]
    },
]


async def single_request(client, prompt, request_id):
    """Make a single request and measure timing."""
    start = time.perf_counter()
    first_token_time = None
    tokens_generated = 0

    try:
        stream = await client.chat.completions.create(
            model="default",
            messages=prompt["messages"],
            max_tokens=256,
            temperature=0,
            stream=True,
        )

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


async def run_benchmark(api_base, concurrency, num_requests):
    """Run benchmark at specified concurrency level."""
    client = AsyncOpenAI(base_url=f"{api_base}/v1", api_key="dummy")
    semaphore = asyncio.Semaphore(concurrency)

    async def bounded_request(prompt, rid):
        async with semaphore:
            return await single_request(client, prompt, rid)

    tasks = [
        bounded_request(BENCHMARK_PROMPTS[i % len(BENCHMARK_PROMPTS)], i)
        for i in range(num_requests)
    ]

    start = time.perf_counter()
    results = await asyncio.gather(*tasks)
    wall_time = time.perf_counter() - start

    return results, wall_time


def report(results, wall_time, concurrency):
    """Generate benchmark report."""
    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    ttfts = [r["ttft"] for r in successful if r["ttft"] is not None]
    latencies = [r["total_latency"] for r in successful]
    tpots = [r["tpot"] for r in successful if r["tpot"] is not None]
    total_tokens = sum(r["tokens_generated"] for r in successful)

    print(f"\n{'='*60}")
    print(f"BENCHMARK RESULTS (concurrency={concurrency})")
    print(f"{'='*60}")
    print(f"Requests:     {len(results)} total, {len(successful)} ok, {len(failed)} failed")
    print(f"Wall time:    {wall_time:.2f}s")
    print(f"Throughput:   {total_tokens / wall_time:.1f} tokens/s")
    print(f"Req/s:        {len(successful) / wall_time:.2f}")
    print()
    print(f"TTFT (Time to First Token):")
    print(f"  p50:  {np.percentile(ttfts, 50)*1000:.1f} ms")
    print(f"  p90:  {np.percentile(ttfts, 90)*1000:.1f} ms")
    print(f"  p99:  {np.percentile(ttfts, 99)*1000:.1f} ms")
    print(f"  mean: {np.mean(ttfts)*1000:.1f} ms")
    print()
    print(f"TPOT (Time Per Output Token):")
    print(f"  p50:  {np.percentile(tpots, 50)*1000:.1f} ms")
    print(f"  p90:  {np.percentile(tpots, 90)*1000:.1f} ms")
    print(f"  p99:  {np.percentile(tpots, 99)*1000:.1f} ms")
    print(f"  mean: {np.mean(tpots)*1000:.1f} ms")
    print()
    print(f"End-to-End Latency:")
    print(f"  p50:  {np.percentile(latencies, 50)*1000:.1f} ms")
    print(f"  p90:  {np.percentile(latencies, 90)*1000:.1f} ms")
    print(f"  p99:  {np.percentile(latencies, 99)*1000:.1f} ms")
    print(f"  mean: {np.mean(latencies)*1000:.1f} ms")
    print(f"{'='*60}\n")

    return {
        "concurrency": concurrency,
        "throughput_tok_s": total_tokens / wall_time,
        "req_s": len(successful) / wall_time,
        "ttft_p50_ms": np.percentile(ttfts, 50) * 1000,
        "ttft_p99_ms": np.percentile(ttfts, 99) * 1000,
        "tpot_p50_ms": np.percentile(tpots, 50) * 1000,
        "tpot_p99_ms": np.percentile(tpots, 99) * 1000,
        "latency_p50_ms": np.percentile(latencies, 50) * 1000,
        "latency_p99_ms": np.percentile(latencies, 99) * 1000,
        "success_rate": len(successful) / len(results),
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-base", default="http://localhost:30000")
    parser.add_argument("--num-requests", type=int, default=200)
    args = parser.parse_args()

    all_results = {}

    # Test at multiple concurrency levels
    for concurrency in [1, 4, 8, 16, 32]:
        print(f"\nRunning benchmark with concurrency={concurrency}...")
        results, wall_time = await run_benchmark(
            args.api_base, concurrency, args.num_requests
        )
        metrics = report(results, wall_time, concurrency)
        all_results[concurrency] = metrics

    # Save results
    with open("benchmark_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("Results saved to benchmark_results.json")


if __name__ == "__main__":
    asyncio.run(main())
