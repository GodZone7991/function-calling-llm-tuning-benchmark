#!/bin/bash
# Serve a model with SGLang on 1xH100.
# Optimized for 16-32 concurrent requests.
#
# SGLang auto-detects FP8 quantization from the compressed_tensors config
# embedded in the model by llmcompressor. No explicit --quantization flag
# is needed. For 16-bit models, SGLang will use bf16 on H100 by default.

MODEL_PATH="${1:-./outputs/qwen-lora-r32-fp8}"
PORT="${2:-30000}"

python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --mem-fraction-static 0.90 \
  --context-length 8192 \
  --host 0.0.0.0 \
  --port "$PORT" \
  --log-level info
