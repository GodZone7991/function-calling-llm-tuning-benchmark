# Function-Calling LLM Fine-Tuning & Serving

Personal project. Fine-tuned Qwen models (2.5 and 3) on ToolACE for function calling, evaluated on BFCL Python subset, optimised inference with FP8 on SGLang.

**Key finding:** ToolACE fine-tuning consistently degrades BFCL performance by ~40% relative, across all model sizes (0.6B-7B), model families, and training methods. The root cause is a training data convention mismatch, not the fine-tuning method.

**Recommendation:** Qwen3-4B FP8 -- 93.25% BFCL accuracy, 3,163 tok/s, $0.30/M tokens on 1xH100. Cost-optimised alternative: Qwen3-1.7B FP8 at 89% and $0.26/M.

## Directory Layout

```
~/project/          <-- Start here.
  README.md         Full solution writeup (sections 1-7)
  COMMANDS.md       Exact commands to reproduce every experiment
  scripts/          All training, eval, and serving scripts
  results/          All eval JSONs, BFCL scores, benchmark results, summary tables
  models/           Symlinks to trained model checkpoints
  data/             Symlinks to prepared datasets

~/fc-env/           Python virtual environment (activate with: source ~/fc-env/bin/activate)

~/raw_workspace/    Original working directory (unorganized scripts, outputs, logs)
                    Everything in ~/project/ is copied or symlinked from here.
                    You should not need to look here.
```

## Quick Start

```bash
# Serve the recommended model
source ~/fc-env/bin/activate
python3 -m sglang.launch_server \
  --model-path ./outputs/qwen3-4b-fp8 \
  --host 0.0.0.0 --port 30000 \
  --context-length 8192

# Run BFCL evaluation
LOCAL_SERVER_ENDPOINT=localhost LOCAL_SERVER_PORT=30000 \
  bfcl generate --model Qwen/Qwen3-4B-Instruct-2507 --test-category simple_python \
  --backend sglang --skip-server-setup
bfcl evaluate --model Qwen/Qwen3-4B-Instruct-2507 --test-category simple_python
```

## Results at a Glance

See `~/project/results/summary.md` for all tables, or `~/project/README.md` Section 3-5 for analysis.

| Model | BFCL Accuracy | Throughput@32 | $/M tokens |
|-------|---------------|---------------|------------|
| Qwen3-1.7B FP8 | 89.00% | 3,670 tok/s | $0.26 |
| **Qwen3-4B FP8** | **93.25%** | **3,163 tok/s** | **$0.30** |
| Qwen3-8B | 95.75% | 2,246 tok/s | $0.42 |
