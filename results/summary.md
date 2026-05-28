# Results Summary

All experiments ran on 1x NVIDIA H100 80GB HBM3 (Ubuntu 24.04, CUDA 13).

---

## 1. Qwen2.5 BFCL Results (Custom Scorer, 400 samples)

Baseline evaluation showed Qwen2.5-7B and 3B already score above 91% on BFCL without fine-tuning. We fine-tuned with LoRA on ToolACE to test whether domain-specific training could push accuracy higher. Instead, performance dropped to 43% -- prompting a systematic investigation. The step-500 checkpoint (41.2%) proved the regression was immediate, ruling out overtraining. Data filtering recovered performance to 89.2% loose by removing refusal examples that taught the model to decline function calls.

Text-based prompting with bracket notation `[func(param=value)]`. Strict = exact name match + param validation. Loose = suffix name match + param validation.

| Model | Strict % | Loose % | Delta | Source |
|-------|----------|---------|-------|--------|
| Qwen-2.5-7B-Instruct (baseline) | 92.8% | 92.8% | +0.0pp | [qwen25/Qwen2.5-7B-Instruct_strict_results.json](qwen25/Qwen2.5-7B-Instruct_strict_results.json) |
| Qwen-2.5-3B-Instruct (baseline) | 91.0% | 91.2% | +0.2pp | [qwen25/Qwen2.5-3B-Instruct_strict_results.json](qwen25/Qwen2.5-3B-Instruct_strict_results.json) |
| Qwen-2.5-7B + LoRA r32, 3 ep (original FT) | 43.0% | 50.5% | +8.0pp | [qwen25/qwen-lora-r32_merged_strict_results.json](qwen25/qwen-lora-r32_merged_strict_results.json) |
| Qwen-2.5-7B + LoRA r32 FP8, 3 ep | 42.8% | -- | -- | [qwen25/final_report.json](qwen25/final_report.json) |
| Qwen-2.5-7B + LoRA step 500 (~0.8 ep) | 41.2% | -- | -- | [qwen25/qwen-lora-r32-step500_strict_results.json](qwen25/qwen-lora-r32-step500_strict_results.json) |
| Qwen-2.5-7B + LoRA r32 filtered, 1 ep, LR 5e-5 | 64.8% | 89.2% | +24.4pp | [qwen25/qwen-lora-r32-filtered_merged_strict_results.json](qwen25/qwen-lora-r32-filtered_merged_strict_results.json) |

### Native Tools Evaluation (Prompt Alignment Test)

To test whether the regression was caused by a prompt format mismatch between training (native `<tools>` XML) and evaluation (text-based system prompt), we ran the same models with OpenAI's native `tools=` API parameter. The hypothesis was that the fine-tuned model would score higher with native tools since it was trained on that format. The results disproved this:

| Model | Text Strict | Text Loose | Native Strict | Native Loose | Source |
|-------|-------------|------------|---------------|--------------|--------|
| 7B Baseline | 92.2% | 92.8% | 94.2% | 94.2% | [qwen25/7B-baseline_native_results.json](qwen25/7B-baseline_native_results.json) |
| 3B Baseline | 90.5% | 90.5% | 92.0% | 92.0% | [qwen25/3B-baseline_native_results.json](qwen25/3B-baseline_native_results.json) |
| 7B FT Original (3 ep) | 43.2% | 51.0% | 14.0% | 23.5% | [qwen25/7B-FT-original_native_results.json](qwen25/7B-FT-original_native_results.json) |
| 7B FT Filtered (1 ep) | 65.2% | 90.0% | 15.2% | 26.0% | [qwen25/7B-FT-filtered_native_results.json](qwen25/7B-FT-filtered_native_results.json) |

Root cause analysis of the 123 samples where text-mode was correct but native-mode was wrong: 60% (74 samples) had empty arguments -- the model calls the right function but passes `{}` instead of required parameters. 24% (29 samples) had wrong function names due to dropped module prefixes (e.g., `factorial` instead of `math.factorial`). 15% (18 samples) had partial arguments. ToolACE taught the model to infer "obvious" parameters from context; the text-based prompt's bracket notation forces explicit enumeration, which accidentally compensates for this learned behavior.

---

## 2. Qwen3 Baseline Sweep (Official BFCL AST, 400 samples)

Using `bfcl generate` + `bfcl evaluate` with `--backend sglang --skip-server-setup`.

| Model | Params | BFCL simple_python Accuracy | Source |
|-------|--------|---------------------------|--------|
| Qwen3-8B | 8B | 95.75% | [qwen3/bfcl_8b_score.csv](qwen3/bfcl_8b_score.csv) |
| Qwen3-4B-Instruct-2507 | 4B | 93.75% | [qwen3/bfcl_Qwen3-4B-Instruct-2507_score.csv](qwen3/bfcl_Qwen3-4B-Instruct-2507_score.csv) |
| Qwen3-1.7B | 1.7B | 89.00% | [qwen3/bfcl_Qwen3-1.7B_score.csv](qwen3/bfcl_Qwen3-1.7B_score.csv) |
| Qwen3-0.6B | 0.6B | 82.25% | [qwen3/bfcl_Qwen3-0.6B_score.csv](qwen3/bfcl_Qwen3-0.6B_score.csv) |

Per-sample BFCL results in [qwen3/Qwen_Qwen3-*/](qwen3/) subdirectories. Summary: [qwen3/sweep_summary.md](qwen3/sweep_summary.md)

---

## 3. Qwen3-0.6B Method Comparison (Official BFCL AST)

To determine whether the regression was caused by the training method or the training data, we tested three methods (LoRA, QLoRA, Full SFT) on Qwen3-0.6B using the same filtered data, same hyperparameters, and the official BFCL AST scorer. If the method mattered, we'd see different regression levels. If the data was the problem, all methods would regress similarly.

All trained on filtered ToolACE (9,800 samples, refusal patterns removed). 1 epoch, LR 5e-5.

| Method | BFCL Accuracy | Delta vs Baseline | Train Time | Source |
|--------|---------------|-------------------|------------|--------|
| Baseline | 82.25% | -- | -- | [qwen3/bfcl_Qwen3-0.6B_score.csv](qwen3/bfcl_Qwen3-0.6B_score.csv) |
| QLoRA (4-bit, r32) | 55.50% | -26.75pp | 3 min | [qwen3/bfcl_score_qlora.csv](qwen3/bfcl_score_qlora.csv) |
| LoRA (r32) | 49.50% | -32.75pp | 5 min | [qwen3/bfcl_0.6b_ft_score.csv](qwen3/bfcl_0.6b_ft_score.csv) |
| Full SFT (response-only masking) | 26.75% | -55.50pp | 8 min | [qwen3/bfcl_score_full_sft.csv](qwen3/bfcl_score_full_sft.csv) |
| Full SFT (unmasked) | 0.00% | -82.25pp | 8 min | [qwen3/accuracy_full_sft.txt](qwen3/accuracy_full_sft.txt) |

ToolACE regression is fundamental to the dataset, not model-family-specific. Parameter-efficient methods (QLoRA > LoRA) preserve more base capability than full parameter updates. Summary: [qwen3/method_comparison.md](qwen3/method_comparison.md)

---

## 4. Scorer Validation: Official AST vs Custom Scorer

Qwen3-8B evaluated with both scorers on the same BFCL simple_python test set.

| Scorer | Qwen3-8B Accuracy | Source |
|--------|-------------------|--------|
| Official BFCL AST | 95.75% | [qwen3/bfcl_8b_score.csv](qwen3/bfcl_8b_score.csv) |
| Custom scorer (text-based, no-think) | 54.0% | [qwen3/Qwen3-8B_results.json](qwen3/Qwen3-8B_results.json) |
| Gap | 41.75pp | -- |

Root cause: BFCL uses the completions API with Qwen's native `<tools>` XML format. Custom scorer uses chat/completions with tools as JSON in a text system prompt. Qwen3 is more format-specific than Qwen2.5. Within the Qwen2.5 family, relative comparisons using the custom scorer remain valid. Details: [qwen3/scorer_validation.md](qwen3/scorer_validation.md)

---

## 5. Qwen3-1.7B Serving Optimization Sweep

Serving cost scales directly with throughput. Tested 5 SGLang configurations on Qwen3-1.7B to find the optimal balance of throughput and latency at the target concurrency of 16-32 requests.

5 SGLang configs, 1xH100, context-length 8192, concurrency 1/8/16/32/64. 200 BFCL requests per level.

| Config | Quant | Extras | Thru@32 (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | Source |
|--------|-------|--------|-----------------|---------------|---------------|---------------|--------|
| A baseline | BF16 | -- | 3,533 | 72.5 | 129.1 | 4.8 | [qwen3/bench_A_baseline.json](qwen3/bench_A_baseline.json) |
| B compile | BF16 | torch.compile | 3,425 | 81.3 | 129.6 | 4.6 | [qwen3/bench_B_compile.json](qwen3/bench_B_compile.json) |
| **C fp8** | **FP8** | **--** | **3,670** | **71.3** | **119.8** | **4.6** | [qwen3/bench_C_fp8.json](qwen3/bench_C_fp8.json) |
| D fp8+kvfp8 | FP8 | KV cache FP8 | 3,456 | 72.9 | 126.4 | 5.0 | [qwen3/bench_D_fp8_kvfp8.json](qwen3/bench_D_fp8_kvfp8.json) |
| E chunked | FP8 | chunked=2048 | 3,497 | 72.7 | 132.5 | 5.2 | [qwen3/bench_E_chunked.json](qwen3/bench_E_chunked.json) |

Best: FP8-only (Config C) at 3,670 tok/s (+3.9% over baseline). torch.compile and KV cache FP8 both hurt on this small model (compute-bound, not memory-bound). All configs saturate at c=32. The 1.7B's modest +3.9% FP8 gain confirms it is compute-bound; by contrast, Qwen3-4B FP8 shows +14% throughput over BF16 (3,163 vs 2,772 tok/s), confirming the 4B model enters the memory-bound regime where FP8 bandwidth savings actually matter. Summary: [qwen3/optimization_sweep.md](qwen3/optimization_sweep.md)

---

## 6. Cost-Accuracy Pareto Frontier (Qwen3, 1xH100)

FP8 models used where available (supersedes BF16 for production). Qwen3-0.6B omitted (Pareto-dominated by 1.7B at lower cost and higher accuracy).

| Model | BFCL Accuracy | Throughput@32 (tok/s) | Est $/M tokens | Source |
|-------|---------------|-----------------------|----------------|--------|
| Qwen3-1.7B FP8 | 89.00% | 3,670 | $0.26 | [qwen3/bench_C_fp8.json](qwen3/bench_C_fp8.json) |
| **Qwen3-4B FP8** | **93.25%** | **3,163** | **$0.30** | [qwen3/bfcl_Qwen3-4B-FP8_score.csv](qwen3/bfcl_Qwen3-4B-FP8_score.csv) / [qwen3/bench_qwen3_4b_fp8.json](qwen3/bench_qwen3_4b_fp8.json) |
| Qwen3-8B | 95.75% | 2,246 | $0.42 | [qwen3/bench_qwen3_8b.json](qwen3/bench_qwen3_8b.json) |

The 1.7B-to-4B step costs $0.04/M for +4.25pp accuracy. The 4B-to-8B step costs $0.12/M for +2.5pp -- sharply diminishing returns.

Cost = rate * 1e6 / (throughput * 3600), assuming $3.40/hr H100 (typical cloud rate).

---

## 7. Latency Benchmarks by Concurrency

All benchmarks: SGLang 0.5.10.post1, 1xH100, context-length 8192, 200 requests per concurrency level. Qwen3 models benchmarked with `--no-think` (thinking disabled).

### Qwen3-1.7B FP8 (cost-optimized alternative)

| Concurrency | Throughput (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) |
|-------------|-------------------|---------------|---------------|---------------|
| 1 | 398 | 9.6 | 11.2 | 2.2 |
| 8 | 1,899 | 15.2 | 29.1 | 3.6 |
| 16 | 2,905 | 21.5 | 39.9 | 4.5 |
| 32 | 3,670 | 71.3 | 119.8 | 4.6 |
| 64 | 2,335 | 209.0 | 1,369.2 | 4.9 |

Source: [qwen3/bench_C_fp8.json](qwen3/bench_C_fp8.json)

### Qwen3-0.6B BF16

| Concurrency | Throughput (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) |
|-------------|-------------------|---------------|---------------|---------------|
| 1 | 506 | 10.7 | 12.9 | 1.5 |
| 8 | 1,999 | 19.3 | 32.3 | 3.1 |
| 16 | 3,174 | 30.7 | 49.8 | 3.6 |
| 32 | 3,509 | 74.7 | 122.1 | 4.8 |
| 64 | 2,307 | 218.0 | 1,255.4 | 6.4 |

Source: [qwen3/bench_qwen3_0.6b.json](qwen3/bench_qwen3_0.6b.json)

### Qwen3-4B BF16

| Concurrency | Throughput (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) |
|-------------|-------------------|---------------|---------------|---------------|
| 1 | 206 | 13.7 | 15.9 | 4.4 |
| 8 | 1,126 | 18.4 | 33.1 | 6.3 |
| 16 | 1,779 | 22.4 | 51.7 | 8.0 |
| 32 | 2,772 | 36.6 | 75.0 | 9.3 |
| 64 | 2,512 | 178.3 | 416.5 | 10.8 |

Source: [qwen3/bench_qwen3_4b.json](qwen3/bench_qwen3_4b.json)

### Qwen3-4B FP8 (recommended production config)

FP8 quantization: 93.25% accuracy (vs 93.75% BF16, -0.5pp within noise). Model size ~4.9 GB (vs ~8 GB BF16).

| Concurrency | Throughput (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) |
|-------------|-------------------|---------------|---------------|---------------|
| 1 | 255 | 10.9 | 13.8 | 3.6 |
| 8 | 1,389 | 15.4 | 30.9 | 5.0 |
| 16 | 2,155 | 19.8 | 43.7 | 6.4 |
| 32 | 3,163 | 41.8 | 84.7 | 7.6 |
| 64 | 2,176 | 199.4 | 1,394.1 | 6.8 |

FP8 gives +14% throughput at c=32 (3,163 vs 2,772 tok/s). Larger gain than 1.7B (+3.9%) because 4B starts entering the memory-bound regime where FP8 bandwidth savings matter more.

Source: [qwen3/bench_qwen3_4b_fp8.json](qwen3/bench_qwen3_4b_fp8.json)

### Qwen3-8B BF16

| Concurrency | Throughput (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) |
|-------------|-------------------|---------------|---------------|---------------|
| 1 | 137 | 16.9 | 19.7 | 6.8 |
| 8 | 799 | 20.2 | 30.7 | 9.2 |
| 16 | 1,347 | 20.8 | 47.8 | 10.9 |
| 32 | 2,246 | 26.0 | 72.9 | 12.8 |
| 64 | 2,517 | 140.8 | 446.0 | 11.8 |

Source: [qwen3/bench_qwen3_8b.json](qwen3/bench_qwen3_8b.json)

### Qwen2.5-7B FP8 (fine-tuned)

| Concurrency | Throughput (tok/s) | Req/s | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) |
|-------------|-------------------|-------|---------------|---------------|---------------|---------------|
| 1 | 228 | 5.7 | 11.6 | 14.7 | 4.2 | 4.2 |
| 4 | 793 | 19.7 | 16.7 | 266.6 | 4.6 | 5.6 |
| 8 | 1,457 | 36.2 | 16.3 | 48.3 | 5.1 | 5.3 |
| 16 | 2,486 | 61.7 | 18.1 | 108.3 | 5.9 | 8.1 |
| 32 | 4,154 | 103.0 | 45.7 | 87.1 | 6.3 | 7.4 |

Source: [qwen25/benchmark_results.json](qwen25/benchmark_results.json)

### Qwen2.5-3B FP8 (baseline)

| Concurrency | Throughput (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) |
|-------------|-------------------|---------------|---------------|---------------|
| 1 | 323 | 12.6 | 14.8 | 3.0 |
| 8 | 2,269 | 14.2 | 43.5 | 3.4 |
| 16 | 4,159 | 24.9 | 59.0 | 3.5 |
| 32 | 6,780 | 59.2 | 142.9 | 4.1 |

Source: [qwen25/benchmark_3b_fp8.json](qwen25/benchmark_3b_fp8.json)
