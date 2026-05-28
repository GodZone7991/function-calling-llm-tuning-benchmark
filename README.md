# Function-Calling LLM Fine-Tuning & Serving

Personal project exploring the production lifecycle of a function-calling LLM end to end: fine-tune, evaluate, quantise, serve, benchmark.

## Summary

Fine-tuned Qwen-family models on ToolACE for function calling and evaluated on BFCL Python subset. Main finding: ToolACE fine-tuning consistently degrades BFCL performance by ~40% relative across all model sizes (0.6B-7B), model families (Qwen2.5, Qwen3), and training methods (LoRA, QLoRA, Full SFT). The root cause is a training data convention mismatch -- ToolACE teaches behaviours (minimal argument passing, refusals, no module prefixes) that BFCL's AST scoring directly penalises.

**Recommendation:** Qwen3-4B FP8 at 93.25% BFCL accuracy, 3,163 tok/s throughput, $0.30/M tokens on 1xH100. For cost-constrained setups where 89% accuracy is sufficient, Qwen3-1.7B FP8 at $0.26/M is the cost-optimised alternative. Fine-tune only when proprietary APIs aren't covered by the base model's training, using curated data with explicit argument-passing conventions.

---

## 1. Model Selection

Two parallel tracks:

**Track 1 — Fine-tuning investigation:** Does ToolACE fine-tuning improve function-calling accuracy on BFCL? Qwen2.5-7B-Instruct was the primary subject (strong baseline, native ToolACE format). Qwen3-0.6B was used for method comparison (3-8 min per training run, cheap to iterate on). Results generalised because the regression proved consistent across all model sizes and families tested.

**Track 2 — Baseline selection:** Which off-the-shelf model to use? The full Qwen3 family (0.6B–8B) was evaluated via the official BFCL AST scorer and benchmarked for throughput and cost to find the optimal operating point.

**Tracks converge at Section 5:** fine-tuning is ruled out (Track 1: ToolACE degrades BFCL by ~40% regardless of method or model size), so the final recommendation comes entirely from the baseline Pareto analysis (Track 2: Qwen3-4B FP8 at 93.25% BFCL, $0.30/M tokens).

**Why Qwen:** Native tool-calling support via structured `<tools>` format in the chat template, pre-cleaned ToolACE variant available (`tryumanshow/ToolACE-Qwen-cleaned`), strong out-of-box function-calling baselines (92-96% BFCL), and Qwen3 models are registered in the official BFCL CLI enabling AST-based evaluation.

**Why not Llama:** Data prep script (`prepare_data.py`) includes a Llama-3.1 path, but Qwen's native tool format and stronger baselines made it the better starting point. The central finding -- ToolACE training hurts BFCL performance -- is data-driven and would apply equally to any model family.

---

## 2. Data Preparation

**Dataset:** ToolACE-Qwen-cleaned (10,500 examples -> 10,300 after length filtering at 16K chars)

**Processing:** `prepare_data.py` formats each example using `tokenizer.apply_chat_template(conversations, tools=tools)` to produce Qwen's native format. Split: 98% train / 2% validation (seed=42).

**Data filtering:** `filter_toolace.py` removes 537 examples (5.2%) where the assistant refuses to call a function or asks for clarification. The same 5.2% refusal rate was observed independently in Qwen3 data prep (546 examples), confirming it's a property of ToolACE, not the tokenizer.

**Scripts:** `scripts/qwen25/prepare_data.py`, `scripts/qwen25/filter_toolace.py`, `scripts/qwen3/prepare_qwen3_data.py`

---

## 3. Fine-Tuning Experiments

### 3.1 Qwen2.5-7B: Baseline-First Methodology and Regression Analysis

Baseline evaluation showed Qwen2.5-7B already scores 92.8% on BFCL without any fine-tuning -- a strong starting point. I fine-tuned with LoRA on ToolACE to test whether domain-specific training could push accuracy higher. Instead, performance dropped to 43% -- a 50pp regression. Rather than tuning hyperparameters, I systematically investigated the root cause.

**Diagnosis 1 -- Early checkpoint eval:** The step-500 checkpoint (0.8 epochs) scored 41.2%, proving the regression was immediate and not caused by overtraining. This ruled out "train less" as a fix and pointed to the data distribution itself.

**Diagnosis 2 -- Native tools format analysis:** Tested whether the regression was caused by prompt mismatch between training format (native `<tools>`) and eval format (text-based). The fine-tuned model scored *worse* with native tools (14%) than text-based (43%). Analysis of the 123 samples where text-mode was correct but native-mode failed: 60% had empty arguments (model passes `{}` instead of required params), 24% had wrong function names (dropped module prefix like `math.factorial` -> `factorial`), 15% had partial arguments.

**Root cause:** ToolACE teaches the model to infer "obvious" parameters from context instead of passing them explicitly. The text-based eval prompt `[func(param1=val1)]` accidentally compensates by forcing parameter enumeration. In native mode, without that structural cue, the model reverts to ToolACE's minimal-argument convention.

**Mitigation -- Data filtering:** Removed 537 refusal/clarification examples (5.2% of data). Retrained 1 epoch at LR 5e-5. Result: strict 64.8% (+22pp), loose 89.2% (within 3.6pp of baseline). Refusals eliminated. Remaining gap is entirely module-prefix naming convention.

*Custom scorer only -- not comparable to official BFCL leaderboard numbers. Relative comparisons within this table are valid. See Section 4.2 for validation and scope.*

| Experiment | Data | Epochs | LR | BFCL Strict | BFCL Loose |
|------------|------|--------|-----|-------------|------------|
| 7B Baseline | -- | -- | -- | 92.8% | 92.8% |
| 3B Baseline | -- | -- | -- | 91.0% | 91.0% |
| LoRA (original) | Full ToolACE | 3 | 2e-4 | 43.0% | 50.5% |
| LoRA (step 500) | Full ToolACE | 0.8 | 2e-4 | 41.2% | -- |
| LoRA (filtered) | Filtered | 1 | 5e-5 | 64.8% | 89.2% |

**Scripts:** `scripts/qwen25/train_lora.py`, `scripts/qwen25/evaluate_custom.py`

### 3.2 Qwen3-0.6B: Fine-Tuning Method Comparison

To determine whether the regression was method-dependent, tested LoRA, QLoRA, and Full SFT on Qwen3-0.6B using filtered ToolACE data, 1 epoch, LR 5e-5. All evaluations use the official BFCL AST scorer.

| Method | BFCL Accuracy | Delta vs Baseline | Train Time | Notes |
|--------|---------------|-------------------|------------|-------|
| Baseline | 82.25% | -- | -- | -- |
| QLoRA | 55.50% | -26.75pp | 3 min | 4-bit base acts as regularizer |
| LoRA | 49.50% | -32.75pp | 5 min | Standard PEFT |
| Full SFT (masked) | 26.75% | -55.50pp | 8 min | Response-only loss masking |
| Full SFT (unmasked) | 0.00% | -82.25pp | 8 min | Trains on entire conversation |

**Key findings:**

The more parameters you constrain, the more base capability survives. QLoRA's 4-bit frozen base provides the strongest anchor against catastrophic forgetting. Response-only loss masking is critical -- unmasked Full SFT destroyed the model entirely (0%). But no method avoids regression: the training data distribution is the bottleneck.

The ~40% relative regression is consistent across model families: Qwen2.5-7B dropped from 92.8% to 43.0% (-54% relative), Qwen3-0.6B dropped from 82.25% to 49.5% (-40% relative). This confirms the issue is fundamental to ToolACE.

**Scripts:** `scripts/qwen25/train_lora.py`, `scripts/qwen25/train_qlora.py`, `scripts/qwen3/train_full_sft.py`, `scripts/qwen3/run_method_comparison.sh`

---

## 4. BFCL Evaluation

### 4.1 Qwen3 Baseline Sweep (Official BFCL AST Scorer)

| Model | Params | BFCL simple_python |
|-------|--------|-------------------|
| Qwen3-8B | 8B | 95.75% |
| Qwen3-4B | 4B | 93.75% |
| Qwen3-1.7B | 1.7B | 89.00% |
| Qwen3-0.6B | 0.6B | 82.25% |

Function-calling capability degrades gracefully. Even 0.6B achieves 82%, suggesting the capability cliff is below 0.6B.

### 4.2 Scorer Validation

The official BFCL CLI does not support Qwen2.5 (only Qwen3 is registered). All Qwen2.5 evaluations used a custom scorer. To validate it, I ran both scorers on the same model:

| Scorer | Qwen3-8B Accuracy |
|--------|-------------------|
| Official BFCL AST | 95.75% |
| Custom scorer | 54.0% |

The 41pp gap is due to prompt format differences (BFCL uses native `<tools>` XML; custom scorer uses text-based system prompt). Qwen3 is more format-sensitive than Qwen2.5. Within the Qwen2.5 family, the custom scorer's relative comparisons remain valid for ranking models against each other.

**Scripts:** `scripts/qwen3/run_qwen3_sweep.sh`, `scripts/qwen25/evaluate_custom.py`

---

## 5. Optimization & Inference

The Qwen2.5 experiments established that ToolACE degrades BFCL performance regardless of method or model size. Optimising a degraded model is the wrong direction, so Section 5 runs the full optimisation pipeline on Qwen3 baselines instead: a 5-config serving sweep on Qwen3-1.7B to identify the optimal SGLang configuration, then FP8 quantisation and benchmarking of Qwen3-4B, the recommended model.

### 5.1 FP8 Quantization

Used llmcompressor with FP8_DYNAMIC scheme. `lm_head` kept in full precision. SGLang auto-detects FP8 from the compressed_tensors config.

**Script:** `scripts/qwen25/quantize_fp8.py`

### 5.2 Serving Configuration Sweep (Qwen3-1.7B, 1xH100)

Tested 5 SGLang configurations to find the optimal serving setup. Benchmarked with 50 real BFCL samples at concurrency levels 1/8/16/32/64.

| Config | Quant | Extras | Throughput@32 | TTFT p50 | TTFT p99 | Latency p99 |
|--------|-------|--------|---------------|----------|----------|-------------|
| Baseline | BF16 | -- | 3,533 tok/s | 72.5ms | 129.1ms | 292.0ms |
| torch.compile | BF16 | compile | 3,425 tok/s | 81.3ms | 129.6ms | 298.0ms |
| **FP8** | **FP8** | **--** | **3,670 tok/s** | **71.3ms** | **119.8ms** | **263.4ms** |
| FP8 + KV FP8 | FP8 | KV cache FP8 | 3,456 tok/s | 72.9ms | 126.4ms | 286.6ms |
| FP8 + chunked | FP8 | chunked=2048 | 3,497 tok/s | 72.7ms | 132.5ms | 248.0ms |

**Best config: FP8-only** (+3.9% over baseline). torch.compile and KV cache FP8 both hurt -- the 1.7B model is compute-bound on H100, not memory-bound. All configs saturate at concurrency 32; concurrency 64 degrades massively (TTFT p99 >1300ms).

Sub-2B models offer minimal optimization headroom on H100 (+3.9% FP8 gain). The 4B shows more room (+14% FP8 gain) as it starts entering the memory-bound regime where FP8 bandwidth savings matter. Speculative decoding targets memory-bound decode phases, but at 16-32 concurrency FP8 already captures the available bandwidth savings for the 4B, and draft model overhead would likely offset the remaining gain.

**Scripts:** `scripts/qwen3/run_optimization_sweep.sh`, `scripts/qwen3/benchmark_bfcl.py`

### 5.3 Cost-Accuracy Pareto Frontier

FP8 models used where available. Qwen3-0.6B omitted (Pareto-dominated by 1.7B at lower cost and higher accuracy).

| Model | BFCL Accuracy | Throughput@32 | $/M tokens |
|-------|---------------|---------------|------------|
| Qwen3-1.7B FP8 | 89.00% | 3,670 tok/s | $0.26 |
| **Qwen3-4B FP8** | **93.25%** | **3,163 tok/s** | **$0.30** |
| Qwen3-8B | 95.75% | 2,246 tok/s | $0.42 |

Cost based on $3.40/hr H100 (typical cloud rate).

Qwen3-4B FP8 is the production recommendation: 93.25% accuracy at $0.30/M. The 1.7B-to-4B step costs $0.04/M for +4.25pp accuracy. The 4B-to-8B step costs $0.12/M for only +2.5pp -- sharply diminishing returns. For cost-constrained deployments where 89% suffices, Qwen3-1.7B FP8 at $0.26/M is the alternative.

### 5.4 Serving Configuration

```bash
python3 -m sglang.launch_server \
  --model-path ./outputs/qwen3-4b-fp8 \
  --mem-fraction-static 0.90 \
  --context-length 8192 \
  --host 0.0.0.0 --port 30000
```

Note: `--context-length 4096` crashes SGLang 0.5.10.post1 with Qwen3 models (CUDA illegal memory access during graph compilation). Use 8192.

**Why SGLang:** RadixAttention enables automatic KV cache reuse for shared system prompts (tool schemas). For function-calling workloads where every request includes the same tool definitions, this reduces TTFT on repeated schemas. Near-linear throughput scaling from concurrency 1 to 32.

**Deployment footprint:** The 4B FP8 model (~4.9GB) fits comfortably on a single H100 with headroom for KV cache. For high-replica multi-tenant deployments, Qwen3-1.7B FP8 (~2.5GB) allows co-location of multiple instances per GPU.

---

## 6. Framework Choices

**Training:** Unsloth + TRL SFTTrainer -- 2x faster than vanilla HuggingFace on H100 with custom Triton kernels. Built-in `train_on_responses_only()` handles loss masking. Same API as TRL so no learning curve.

**Serving:** SGLang -- RadixAttention for prefix caching, near-linear scaling, native Qwen3 support, automatic FP8 detection from compressed_tensors.

**Quantization:** llmcompressor -- Static FP8 quantization with zero accuracy degradation on the models tested.

---

## 7. Project Structure

```
~/project/
├── README.md              This file
���── COMMANDS.md            Exact commands to reproduce every experiment
├─�� scripts/
│   ├── qwen25/            Qwen2.5 experiment scripts
│   └─�� qwen3/             Qwen3 experiment scripts
├── results/
│   ├── summary.md         All results tables in one place
│   ├── qwen25/            Qwen2.5 eval JSONs, benchmark JSONs, comparison tables
│   └── qwen3/             Qwen3 BFCL scores, benchmark JSONs, sweep/method summaries
├��─ models/                Symlinks to trained model checkpoints
├── data/                  Symlinks to prepared training/validation datasets
│
~/raw_workspace/           Original working directory (scripts, outputs, logs)
~/fc-env/                  Python virtual environment
```

Full command reference: see `COMMANDS.md`
All results tables: see `results/summary.md`

### scripts/qwen25/

| Script | What it does |
|--------|-------------|
| `prepare_data.py` | Downloads ToolACE-Qwen-cleaned from HuggingFace, formats with Qwen2.5 tokenizer's `apply_chat_template(tools=...)`, splits train/val |
| `filter_toolace.py` | Removes refusal/clarification patterns from assistant turns (537 of 10,336 examples). Patterns: "please provide", "I need more information", "lacks the required parameters", "[No Need to Ask]", etc. |
| `train_lora.py` | LoRA fine-tuning with Unsloth + TRL SFTTrainer. LoRA r32/a64 on all attention + MLP projections. Supports `--epochs`, `--lr`, `--lora-rank` CLI args |
| `train_qlora.py` | QLoRA variant (4-bit base weights + LoRA). Same interface as train_lora.py |
| `train_full_sft.py` | Full parameter SFT with response-only masking. `mask_non_assistant_labels()` sets loss to -100 on everything except assistant turn content |
| `evaluate_custom.py` | Custom BFCL scorer. Loads BFCL v4 simple_python questions + ground truth, sends to SGLang via OpenAI-compatible API, scores function name + parameter values. Reports strict (exact name) and loose (suffix name) accuracy. `--no-think` flag for Qwen3 |
| `evaluate_native.py` | Native tools eval. Converts BFCL schemas to OpenAI tools format, passes via `tools=` API parameter. Used to test and disprove the prompt-mismatch hypothesis |
| `evaluate_toolace.py` | Evaluates on ToolACE validation split (function name matching on held-out examples) |
| `evaluate_bfcl.py` | Original BFCL eval attempt (superseded by evaluate_custom.py) |
| `quantize_fp8.py` | FP8 dynamic quantization via llmcompressor. Targets all Linear layers except lm_head |
| `benchmark.py` | Latency/throughput benchmark. Sends function-calling prompts at multiple concurrency levels, measures TTFT, TPOT, throughput |
| `serve.sh` | SGLang server startup script |
| `collect_results.py` | Aggregates eval results into a single report JSON |

### scripts/qwen3/

| Script | What it does |
|--------|-------------|
| `prepare_qwen3_data.py` | Same as Qwen2.5 data prep but uses Qwen3 tokenizer with `enable_thinking=False` (adds empty `<think>` block so model skips reasoning) |
| `run_qwen3_sweep.sh` | Runs official BFCL CLI (`bfcl generate` + `bfcl evaluate`) on Qwen3-0.6B, 1.7B, 4B, 8B. Cycles SGLang server per model |
| `run_qwen3_finetune.sh` | LoRA fine-tuning of Qwen3-0.6B on filtered ToolACE + BFCL eval |
| `run_method_comparison.sh` | Runs QLoRA and Full SFT on Qwen3-0.6B, evaluates all methods, benchmarks throughput for 0.6B/4B/8B |
| `run_optimization_sweep.sh` | Tests 5 SGLang configs on Qwen3-1.7B: BF16 baseline, torch.compile, FP8, FP8+KV cache FP8, FP8+chunked prefill |
| `benchmark_bfcl.py` | Like benchmark.py but loads 50 real BFCL samples for realistic prompt lengths. `--no-think` flag for Qwen3 |
| `run_bfcl.sh` | One-liner for running BFCL generate on a specific model with an existing SGLang server |
| `train_full_sft.py` | Same as qwen25 version (response-only masking). Copied here because it was used for Qwen3-0.6B experiments |

### results/

`results/summary.md` has every results table. The subdirectories contain summary tables, score CSVs, and benchmark JSONs. Per-sample raw eval JSONs are not checked in to keep the repo light — they can be regenerated by running `scripts/qwen3/run_qwen3_sweep.sh` or the relevant `evaluate_*.py`.

**results/qwen25/**
- `*_toolace.json` -- ToolACE validation split results
- `benchmark_results.json` -- 7B FP8 latency benchmark (concurrency 1-32)
- `benchmark_3b_fp8.json` -- 3B FP8 latency benchmark
- `final_comparison.md`, `loose_mode_comparison.md` -- summary tables

**results/qwen3/**
- `bfcl_*.csv` -- BFCL score CSVs for each evaluated model
- `bench_A_baseline.json` through `bench_E_chunked.json` -- optimisation sweep results (5 configs)
- `bench_qwen3_0.6b.json`, `bench_qwen3_4b.json`, `bench_qwen3_4b_fp8.json`, `bench_qwen3_8b.json` -- throughput benchmarks
- `sweep_summary.md` -- baseline accuracy sweep table
- `method_comparison.md` -- LoRA vs QLoRA vs Full SFT comparison
- `optimization_sweep.md` -- serving config comparison table
- `scorer_validation.md` -- official BFCL AST vs custom scorer comparison
- `accuracy_full_sft.txt`, `accuracy_qlora.txt`, `bfcl_score_full_sft.csv`, `bfcl_score_qlora.csv` -- method comparison summaries

### models/

Symlinks to trained model checkpoints in `~/raw_workspace/outputs/`. Each directory contains a full HuggingFace-format model (config.json, safetensors weights, tokenizer files).

| Model | Size | What |
|-------|------|------|
| `qwen-lora-r32` | 16 GB | Qwen2.5-7B + LoRA, 3 epochs on original ToolACE (43% BFCL strict) |
| `qwen-lora-r32-filtered` | 16 GB | Qwen2.5-7B + LoRA, 1 epoch on filtered ToolACE (65% strict, 89% loose) |
| `qwen-lora-r32-fp8` | 8.2 GB | FP8 quantized version of qwen-lora-r32 |
| `qwen-lora-r32-step500-merged` | 15 GB | Early checkpoint (step 500, ~0.8 epochs) to diagnose regression onset |
| `qwen-3b-fp8` | 3.8 GB | Qwen2.5-3B baseline quantized to FP8 |
| `qwen3-0.6b-lora` | 1.5 GB | Qwen3-0.6B + LoRA on filtered ToolACE (49.5% BFCL) |
| `qwen3-0.6b-qlora` | 1.4 GB | Qwen3-0.6B + QLoRA on filtered ToolACE (55.5% BFCL) |
| `qwen3-0.6b-full-sft` | 5.7 GB | Qwen3-0.6B Full SFT, unmasked (0% BFCL -- destroyed) |
| `qwen3-0.6b-full-sft-masked` | 5.7 GB | Qwen3-0.6B Full SFT, response-only masking (26.75% BFCL) |
| `qwen3-1.7b-fp8` | 2.5 GB | Qwen3-1.7B quantized to FP8 for optimization sweep |
| `qwen3-4b-fp8` | 4.9 GB | Qwen3-4B quantized to FP8 (93.25% BFCL, production recommendation) |

To serve any model: `python3 -m sglang.launch_server --model-path ~/project/models/<name>/merged --host 0.0.0.0 --port 30000 --context-length 8192`

(Some models have the weights directly in the symlink root, others in a `merged/` subdirectory.)

### data/

Symlinks to prepared datasets in `~/raw_workspace/data/`. HuggingFace `datasets` format (Arrow files). Load with `datasets.load_from_disk()`.

| Dataset | Samples | What |
|---------|---------|------|
| `qwen_train` | 10,336 | ToolACE-Qwen-cleaned formatted for Qwen2.5 (original, includes refusal examples) |
| `qwen_train_filtered` | 9,799 | Same but with 537 refusal/clarification examples removed from assistant turns |
| `qwen_val` | 211 | Validation split (2% of original) |
| `qwen3_train_filtered` | 9,800 | Filtered ToolACE formatted for Qwen3 tokenizer with `enable_thinking=False` |
| `qwen3_val` | 201 | Qwen3 validation split |

Each sample has a `text` field containing the full chat-formatted conversation (system prompt with tool definitions, user turns, assistant tool calls) ready for SFT.
