#!/bin/bash
set -eo pipefail

# Inference optimization sweep for Qwen3-1.7B on 1xH100.
# Tests SGLang configs at concurrency 1/8/16/32/64.
#
# NOTE: --context-length 4096 crashes SGLang 0.5.10.post1 with Qwen3-1.7B
# (CUDA illegal memory access during piecewise graph compilation).
# All configs use --context-length 8192. Documented as a known limitation.

PORT=30000
API_BASE="http://localhost:${PORT}"
NUM_REQUESTS=200
OUTPUT_DIR="./eval_results/qwen3"
LOG_DIR="$HOME/logs/qwen3"
BENCH_SCRIPT="benchmark_bfcl.py"
MODEL_BASE="Qwen/Qwen3-1.7B"
MODEL_FP8="./outputs/qwen3-1.7b-fp8"
CTX=8192

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

# Kill any existing SGLang
ps aux | grep sglang | grep -v grep | awk '{print $2}' | xargs -r kill 2>/dev/null || true
sleep 5
ps aux | grep sglang | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null || true
sleep 5

wait_for_server() {
    local label="$1"
    local timeout="${2:-180}"
    echo "[$(date +%H:%M:%S)] Waiting for server ($label)..."
    for i in $(seq 1 $((timeout / 5))); do
        HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" "${API_BASE}/health" 2>/dev/null || echo "000")
        if [ "$HTTP_CODE" = "200" ]; then
            echo "[$(date +%H:%M:%S)] Server ready after $((i*5))s"
            return 0
        fi
        sleep 5
    done
    echo "ERROR: Server not ready after ${timeout}s"
    return 1
}

run_config() {
    local config_name="$1"
    shift
    local server_args="$@"

    echo ""
    echo "================================================================"
    echo "  CONFIG $config_name"
    echo "  Server args: $server_args"
    echo "================================================================"

    # Skip if results already exist
    if [ -f "${OUTPUT_DIR}/bench_${config_name}.json" ]; then
        echo "  Results already exist, skipping."
        return 0
    fi

    # Kill previous (clean SIGTERM, wait, then force)
    ps aux | grep sglang | grep -v grep | awk '{print $2}' | xargs -r kill 2>/dev/null || true
    sleep 5
    ps aux | grep sglang | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null || true
    sleep 10

    # Start server
    echo "[$(date +%H:%M:%S)] Starting SGLang server..."
    python3 -m sglang.launch_server $server_args \
        > "${LOG_DIR}/sglang_${config_name}.log" 2>&1 &
    local SERVER_PID=$!

    if ! wait_for_server "$config_name" 300; then
        echo "FAILED: Server didn't start. Log tail:"
        tail -20 "${LOG_DIR}/sglang_${config_name}.log"
        kill -9 $SERVER_PID 2>/dev/null || true
        return 1
    fi

    # Run benchmark
    echo "[$(date +%H:%M:%S)] Running benchmark..."
    python3 -u "$BENCH_SCRIPT" \
        --api-base "$API_BASE" \
        --num-requests $NUM_REQUESTS \
        --config-name "$config_name" \
        --output-dir "$OUTPUT_DIR" \
        --no-think \
        2>&1 | tee "${LOG_DIR}/bench_${config_name}.log"

    # Kill server (clean then force)
    echo "[$(date +%H:%M:%S)] Stopping server..."
    kill $SERVER_PID 2>/dev/null || true
    sleep 5
    kill -9 $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    ps aux | grep sglang | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null || true
    sleep 10

    echo "[$(date +%H:%M:%S)] Done with config $config_name"
}

cd ~/scripts

# ---- Config A: Baseline (8192 context) ----
run_config "A_baseline" \
    --model-path "$MODEL_BASE" --host 0.0.0.0 --port $PORT \
    --mem-fraction-static 0.90 --context-length $CTX

# ---- Config B: Torch compile ----
run_config "B_compile" \
    --model-path "$MODEL_BASE" --host 0.0.0.0 --port $PORT \
    --mem-fraction-static 0.90 --context-length $CTX --enable-torch-compile

# ---- Config C: FP8 quantization ----
if [ ! -d "$MODEL_FP8" ]; then
    echo ""
    echo "================================================================"
    echo "  QUANTIZING Qwen3-1.7B to FP8"
    echo "================================================================"
    # Kill any running server first to free GPU
    ps aux | grep sglang | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null || true
    sleep 5
    python3 -u quantize_fp8.py \
        --model-path "$MODEL_BASE" \
        --output-path "$MODEL_FP8" \
        2>&1 | tee "${LOG_DIR}/quantize_fp8.log"
fi

run_config "C_fp8" \
    --model-path "$MODEL_FP8" --host 0.0.0.0 --port $PORT \
    --mem-fraction-static 0.90 --context-length $CTX

# ---- Config D: FP8 + KV cache FP8 ----
run_config "D_fp8_kvfp8" \
    --model-path "$MODEL_FP8" --host 0.0.0.0 --port $PORT \
    --mem-fraction-static 0.90 --context-length $CTX --kv-cache-dtype fp8_e4m3

# ---- Config E: Best of A-D + chunked prefill ----
BEST_CONFIG=$(python3 -c "
import json, os, glob
best_tp, best_name = 0, 'C_fp8'
for f in glob.glob('${OUTPUT_DIR}/bench_*.json'):
    with open(f) as fh:
        data = json.load(fh)
    r = data.get('results', {}).get('32', {})
    tp = r.get('throughput_tok_s', 0)
    name = data.get('config', '')
    if tp > best_tp:
        best_tp = tp
        best_name = name
print(best_name)
" 2>/dev/null || echo "C_fp8")

echo ""
echo "================================================================"
echo "  Best config at c=32: $BEST_CONFIG"
echo "================================================================"

# Determine model path and flags for best config
if [[ "$BEST_CONFIG" == *"fp8"* ]]; then
    E_MODEL="$MODEL_FP8"
else
    E_MODEL="$MODEL_BASE"
fi

E_EXTRA=""
if [[ "$BEST_CONFIG" == *"compile"* ]]; then
    E_EXTRA="--enable-torch-compile"
fi
if [[ "$BEST_CONFIG" == *"kvfp8"* ]]; then
    E_EXTRA="$E_EXTRA --kv-cache-dtype fp8_e4m3"
fi

run_config "E_chunked" \
    --model-path "$E_MODEL" --host 0.0.0.0 --port $PORT \
    --mem-fraction-static 0.90 --context-length $CTX \
    --chunked-prefill-size 2048 $E_EXTRA

# ---- Generate summary ----
echo ""
echo "================================================================"
echo "  GENERATING SUMMARY"
echo "================================================================"

python3 -u -c "
import json, glob, os

configs = {
    'A_baseline':  {'context': 8192, 'quant': 'BF16',  'extras': '--'},
    'B_compile':   {'context': 8192, 'quant': 'BF16',  'extras': 'torch.compile'},
    'C_fp8':       {'context': 8192, 'quant': 'FP8',   'extras': '--'},
    'D_fp8_kvfp8': {'context': 8192, 'quant': 'FP8',   'extras': 'KV cache FP8'},
    'E_chunked':   {'context': 8192, 'quant': 'best',  'extras': 'chunked_prefill=2048'},
}

results = {}
for f in glob.glob('${OUTPUT_DIR}/bench_*.json'):
    with open(f) as fh:
        data = json.load(fh)
    results[data['config']] = data['results']

lines = []
lines.append('# Qwen3-1.7B Inference Optimization Sweep')
lines.append('')
lines.append('SGLang 0.5.10.post1, 1xH100 80GB, 200 requests per concurrency level, BFCL function-calling prompts.')
lines.append('')
lines.append('Note: --context-length 4096 crashes SGLang with Qwen3-1.7B (CUDA illegal memory access during graph compilation). All configs use 8192.')
lines.append('')
lines.append('| Config | Quant | Extras | Thru@32 (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | Lat p99 (ms) | Max C <200ms |')
lines.append('|--------|-------|--------|-----------------|---------------|---------------|---------------|--------------|--------------|')

baseline_tp = None
order = ['A_baseline', 'B_compile', 'C_fp8', 'D_fp8_kvfp8', 'E_chunked']

for cfg_name in order:
    meta = configs.get(cfg_name, {})
    r = results.get(cfg_name, {})
    r32 = r.get('32', {})

    tp = r32.get('throughput_tok_s', '--')
    ttft_p50 = r32.get('ttft_p50_ms', '--')
    ttft_p99 = r32.get('ttft_p99_ms', '--')
    tpot_p50 = r32.get('tpot_p50_ms', '--')
    lat_p99 = r32.get('latency_p99_ms', '--')

    if cfg_name == 'A_baseline' and isinstance(tp, (int, float)):
        baseline_tp = tp

    max_c = '--'
    for c in ['64', '32', '16', '8', '1']:
        rc = r.get(c, {})
        if rc.get('ttft_p99_ms', 999) < 200:
            max_c = c
            break

    lines.append(f'| {cfg_name} | {meta.get(\"quant\", \"--\")} | {meta.get(\"extras\", \"--\")} | {tp} | {ttft_p50} | {ttft_p99} | {tpot_p50} | {lat_p99} | {max_c} |')

lines.append('')

best_name, best_tp = '--', 0
for cfg_name, r in results.items():
    r32 = r.get('32', {})
    tp = r32.get('throughput_tok_s', 0)
    if tp > best_tp:
        best_tp = tp
        best_name = cfg_name

lines.append(f'**Best config:** {best_name} at {best_tp} tok/s @ concurrency 32')
if baseline_tp and best_tp:
    pct = ((best_tp - baseline_tp) / baseline_tp) * 100
    lines.append(f'**Improvement over baseline:** +{pct:.1f}%')
    cost_per_m = (3.40 / 3600) / best_tp * 1_000_000
    lines.append(f'**Estimated cost:** \${cost_per_m:.2f} per 1M output tokens (H100 @ \$3.40/hr)')
lines.append('')

summary = '\n'.join(lines)
print(summary)

with open('${OUTPUT_DIR}/optimization_sweep.md', 'w') as f:
    f.write(summary)
print(f'\nSaved to ${OUTPUT_DIR}/optimization_sweep.md')
"

echo ""
echo "================================================================"
echo "  SWEEP COMPLETE"
echo "================================================================"
