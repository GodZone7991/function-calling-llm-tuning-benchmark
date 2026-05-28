# Reproducible Commands

Qwen2.5 and Qwen3 experiments were run in the same Python environment (`~/fc-env`). The environment was set up for Qwen2.5 first, then Qwen3 scripts were added. All commands assume `source ~/fc-env/bin/activate` and `cd ~/scripts`.

---

## Qwen2.5

### Environment Setup

```bash
python3 -m venv ~/fc-env
source ~/fc-env/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install unsloth
pip install "sglang[all]" bfcl-eval llmcompressor
pip install wandb openai datasets
huggingface-cli login --token <TOKEN>
pip uninstall torchcodec -y  # breaks Unsloth import chain
pip install "torchao>=0.16" --no-deps  # PEFT requires >=0.16
```

### Data Preparation

```bash
python3 prepare_data.py
# Output: ./data/qwen_train (10,336 samples), ./data/qwen_val (211 samples)

python3 filter_toolace.py
# Output: ./data/qwen_train_filtered (9,799 samples, 537 refusals removed)
```

### Training

```bash
# LoRA r32, original data, 3 epochs (the original experiment)
WANDB_MODE=disabled python3 -u train_lora.py \
  --model-name Qwen/Qwen2.5-7B-Instruct \
  --train-data ./data/qwen_train \
  --val-data ./data/qwen_val \
  --output-dir ./outputs/qwen-lora-r32 \
  --lora-rank 32
# Output: ./outputs/qwen-lora-r32/adapter/, ./outputs/qwen-lora-r32/merged/
# 29 min, 1,869 steps

# LoRA r32, filtered data, 1 epoch (the improved experiment)
WANDB_MODE=disabled python3 -u train_lora.py \
  --model-name Qwen/Qwen2.5-7B-Instruct \
  --train-data ./data/qwen_train_filtered \
  --val-data ./data/qwen_val \
  --output-dir ./outputs/qwen-lora-r32-filtered \
  --lora-rank 32 --epochs 1 --lr 5e-5
# Output: ./outputs/qwen-lora-r32-filtered/adapter/, ./outputs/qwen-lora-r32-filtered/merged/
# 10 min, 590 steps
```

### FP8 Quantization

```bash
python3 quantize_fp8.py \
  --model-path ./outputs/qwen-lora-r32/merged \
  --output-path ./outputs/qwen-lora-r32-fp8
# 15 GB -> 8.2 GB, ~21 seconds

python3 quantize_fp8.py \
  --model-path Qwen/Qwen2.5-3B-Instruct \
  --output-path ./outputs/qwen-3b-fp8
# ~6 GB -> 3.8 GB, ~8 seconds
```

### Serving (SGLang)

```bash
python3 -m sglang.launch_server \
  --model-path <MODEL_PATH> \
  --host 0.0.0.0 --port 30000 \
  --mem-fraction-static 0.85 \
  --context-length 8192
```

Model paths used:
- `Qwen/Qwen2.5-7B-Instruct` (7B baseline)
- `Qwen/Qwen2.5-3B-Instruct` (3B baseline)
- `./outputs/qwen-lora-r32/merged` (7B FT original)
- `./outputs/qwen-lora-r32-filtered/merged` (7B FT filtered)
- `./outputs/qwen-lora-r32-fp8` (7B FT FP8)
- `./outputs/qwen-3b-fp8` (3B FP8)

### Evaluation (Custom Scorer)

Custom scorer -- used for all Qwen2.5 evaluations. The official BFCL CLI does not support Qwen2.5 (only Qwen3 is registered).

```bash
# Text-based eval (strict + loose reported in one run)
python3 -u evaluate_custom.py \
  --model-path <MODEL_PATH> \
  --api-base http://localhost:30000 \
  --max-samples 400

# With loose name matching
python3 -u evaluate_custom.py \
  --model-path <MODEL_PATH> \
  --api-base http://localhost:30000 \
  --max-samples 400 --loose

# Native tools eval (prompt alignment test)
python3 -u evaluate_native.py \
  --model-path <MODEL_PATH> \
  --api-base http://localhost:30000 \
  --max-samples 400 --native-tools

# ToolACE validation split
python3 -u evaluate_toolace.py \
  --model-name <LABEL> \
  --api-base http://localhost:30000 \
  --max-samples 200
```

### Benchmarking

```bash
python3 -u benchmark.py \
  --api-base http://localhost:30000 \
  --concurrency 1 4 8 16 32 \
  --requests 200
```

---

## Qwen3

### Data Preparation

```bash
python3 prepare_qwen3_data.py
# Downloads ToolACE-Qwen-cleaned, filters 546 refusals, formats with Qwen3 tokenizer
# enable_thinking=False adds <think>\n\n</think> to signal "no reasoning needed"
# Output: ./data/qwen3_train_filtered (9,800 samples), ./data/qwen3_val (201 samples)
```

### Baseline Sweep (Official BFCL CLI)

The official BFCL CLI supports Qwen3 models. Registered names: `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-8B`. There are also `-FC` variants (e.g., `Qwen/Qwen3-8B-FC`) that use the native tools API instead of prompt-based.

```bash
# Start SGLang server first
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B \
  --host 0.0.0.0 --port 30000 \
  --mem-fraction-static 0.85 \
  --context-length 8192

# Generate (uses already-running server)
LOCAL_SERVER_ENDPOINT=localhost LOCAL_SERVER_PORT=30000 \
  bfcl generate --model Qwen/Qwen3-8B --test-category simple_python \
  --backend sglang --skip-server-setup

# Evaluate (no server needed, reads from cached results)
bfcl evaluate --model Qwen/Qwen3-8B --test-category simple_python
```

Note: `LOCAL_SERVER_ENDPOINT` must NOT include `http://`. BFCL constructs `http://{endpoint}:{port}/v1`.

The sweep script `run_qwen3_sweep.sh` automates this for all 4 models.

BFCL results go to: `~/fc-env/lib/python3.12/site-packages/result/Qwen_<model>/`
BFCL scores go to: `~/fc-env/lib/python3.12/site-packages/score/`

### Training (Qwen3-0.6B)

```bash
# LoRA (filtered ToolACE, 1 epoch)
WANDB_MODE=disabled python3 -u train_lora.py \
  --model-name Qwen/Qwen3-0.6B \
  --train-data ./data/qwen3_train_filtered \
  --val-data ./data/qwen3_val \
  --output-dir ./outputs/qwen3-0.6b-lora \
  --lora-rank 32 --epochs 1 --lr 5e-5
# Note: train_lora.py on VM uses "chatml" template (patched from "qwen-2.5")
# 592 steps, ~5 min

# QLoRA
# Embedded in run_method_comparison.sh (uses load_in_4bit=True)
# Output: ./outputs/qwen3-0.6b-qlora/merged/
# 592 steps, ~3 min

# Full SFT (response-only masking)
python3 -u train_full_sft.py \
  --model-name Qwen/Qwen3-0.6B \
  --train-data ./data/qwen3_train_filtered \
  --val-data ./data/qwen3_val \
  --output-dir ./outputs/qwen3-0.6b-full-sft-masked \
  --batch-size 8 --grad-accum 2 --lr 5e-5
# 613 steps, ~8 min
```

### FP8 Quantization (Qwen3-1.7B)

```bash
# llmcompressor requires transformers <=4.57.6
pip install --upgrade llmcompressor  # pulls transformers 4.57.6

python3 quantize_fp8.py \
  --model-path Qwen/Qwen3-1.7B \
  --output-path ./outputs/qwen3-1.7b-fp8
# ~8 seconds

# Restore transformers for SGLang Qwen3 support
pip install transformers==5.3.0
```

### FP8 Quantization (Qwen3-4B — production recommendation)

Same transformers version dance as 1.7B.

```bash
pip install --upgrade llmcompressor  # pulls transformers 4.57.6

python3 quantize_fp8.py \
  --model-path Qwen/Qwen3-4B-Instruct-2507 \
  --output-path ./outputs/qwen3-4b-fp8
# ~4.9 GB output (vs ~8 GB BF16), ~10 seconds

pip install transformers==5.3.0  # restore for SGLang

# Serve FP8 model
python3 -m sglang.launch_server \
  --model-path ./outputs/qwen3-4b-fp8 \
  --host 0.0.0.0 --port 30000 \
  --mem-fraction-static 0.85 --context-length 8192

# Verify BFCL accuracy post-quantization
rm -rf ~/fc-env/lib/python3.12/site-packages/result/Qwen_Qwen3-4B-Instruct-2507
LOCAL_SERVER_ENDPOINT=localhost LOCAL_SERVER_PORT=30000 \
  bfcl generate --model Qwen/Qwen3-4B-Instruct-2507 --test-category simple_python \
  --backend sglang --skip-server-setup
bfcl evaluate --model Qwen/Qwen3-4B-Instruct-2507 --test-category simple_python
# Result: 93.25% (-0.5pp vs BF16, within noise)

# Benchmark
python3 -u benchmark_bfcl.py \
  --api-base http://localhost:30000 \
  --num-requests 200 \
  --config-name qwen3_4b_fp8 \
  --output-dir ./eval_results/qwen3 \
  --no-think
# Result: 3,163 tok/s at c=32 (+14% vs BF16's 2,772)
```

### BFCL Eval for Fine-Tuned Models

BFCL caches results by model name. Must clear cache before evaluating a different checkpoint served under the same name.

```bash
# Clear cached baseline results
rm -rf ~/fc-env/lib/python3.12/site-packages/result/Qwen_Qwen3-0.6B

# Start server with fine-tuned model
python3 -m sglang.launch_server \
  --model-path ./outputs/qwen3-0.6b-lora/merged \
  --host 0.0.0.0 --port 30000 \
  --mem-fraction-static 0.85 --context-length 8192

# Generate + evaluate (model name must match BFCL registry)
LOCAL_SERVER_ENDPOINT=localhost LOCAL_SERVER_PORT=30000 \
  bfcl generate --model Qwen/Qwen3-0.6B --test-category simple_python \
  --backend sglang --skip-server-setup
bfcl evaluate --model Qwen/Qwen3-0.6B --test-category simple_python
```

### Serving Optimization Sweep (Qwen3-1.7B)

`run_optimization_sweep.sh` tests 5 SGLang configs with `benchmark_bfcl.py`:

```bash
# Config A: BF16 baseline
python3 -m sglang.launch_server --model-path Qwen/Qwen3-1.7B --context-length 8192

# Config B: BF16 + torch.compile
python3 -m sglang.launch_server --model-path Qwen/Qwen3-1.7B --context-length 8192 \
  --enable-torch-compile

# Config C: FP8 (best config)
python3 -m sglang.launch_server --model-path ./outputs/qwen3-1.7b-fp8 --context-length 8192

# Config D: FP8 + KV cache FP8
python3 -m sglang.launch_server --model-path ./outputs/qwen3-1.7b-fp8 --context-length 8192 \
  --kv-cache-dtype fp8_e4m3

# Config E: FP8 + chunked prefill
python3 -m sglang.launch_server --model-path ./outputs/qwen3-1.7b-fp8 --context-length 8192 \
  --chunked-prefill-size 2048
```

### Benchmarking (Qwen3, realistic BFCL prompts)

```bash
python3 -u benchmark_bfcl.py \
  --api-base http://localhost:30000 \
  --concurrency 1 8 16 32 64 \
  --requests 200 \
  --no-think
# --no-think passes extra_body={'chat_template_kwargs': {'enable_thinking': False}}
```

### Throughput Benchmarks (0.6B, 4B, 8B)

```bash
# For each model: start server, benchmark, kill
for MODEL in Qwen/Qwen3-0.6B Qwen/Qwen3-4B-Instruct-2507 Qwen/Qwen3-8B; do
  python3 -m sglang.launch_server --model-path $MODEL --context-length 8192 &
  # wait for health...
  python3 -u benchmark_bfcl.py --api-base http://localhost:30000 \
    --concurrency 1 8 16 32 64 --requests 200 --no-think
  # kill server...
done
```
