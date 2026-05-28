"""Collect all experiment results into a single report."""
import json
import os
import glob


def collect():
    report = {
        "training": {},
        "bfcl": {},
        "benchmark": {},
    }

    # Training results (from wandb or trainer_state.json)
    for exp_dir in glob.glob("./outputs/*/"):
        name = os.path.basename(exp_dir.rstrip("/"))
        state_file = os.path.join(exp_dir, "trainer_state.json")
        if os.path.exists(state_file):
            with open(state_file) as f:
                state = json.load(f)
            report["training"][name] = {
                "best_eval_loss": state.get("best_metric"),
                "total_steps": state.get("global_step"),
                "epochs": state.get("epoch"),
            }

    # BFCL scores from evaluate_custom.py output
    for score_file in glob.glob("./eval_results/*_results.json"):
        model_name = os.path.basename(score_file).replace("_results.json", "")
        with open(score_file) as f:
            data = json.load(f)
        report["bfcl"][model_name] = {
            "model": data.get("model", model_name),
            "full_accuracy": data.get("full_accuracy", 0),
            "name_accuracy": data.get("name_accuracy", 0),
            "full_correct": data.get("full_correct", 0),
            "total": data.get("total", 0),
        }

    # Benchmark results
    if os.path.exists("benchmark_results.json"):
        with open("benchmark_results.json") as f:
            report["benchmark"] = json.load(f)

    # Print summary
    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)

    print("\n--- BFCL Python Accuracy ---")
    print(f"  {'Model':40s}  {'Full':>8s}  {'Name':>8s}  {'Correct':>10s}")
    print(f"  {'-'*40}  {'-'*8}  {'-'*8}  {'-'*10}")
    for name, m in sorted(report["bfcl"].items()):
        print(f"  {name:40s}  {m['full_accuracy']:7.1%}  {m['name_accuracy']:7.1%}  {m['full_correct']}/{m['total']}")

    print("\n--- Training ---")
    for name, metrics in sorted(report["training"].items()):
        loss = metrics.get("best_eval_loss", "N/A")
        print(f"  {name:40s}  best_eval_loss={loss}")

    print("\n--- Serving Benchmark ---")
    if report["benchmark"]:
        for conc, metrics in sorted(report["benchmark"].items(), key=lambda x: int(x[0])):
            print(f"  concurrency={conc:>2s}  "
                  f"throughput={metrics['throughput_tok_s']:.0f} tok/s  "
                  f"TTFT_p99={metrics['ttft_p99_ms']:.0f}ms  "
                  f"latency_p99={metrics['latency_p99_ms']:.0f}ms")

    with open("final_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nFull report saved to final_report.json")


if __name__ == "__main__":
    collect()
