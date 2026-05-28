#!/bin/bash
# Sweep all Qwen3 models below 4B through official BFCL eval.
# Models: 0.6B, 1.7B, 4B (included as boundary)
# Uses --skip-server-setup with LOCAL_SERVER vars.
set -e

MODELS=(
    "Qwen/Qwen3-0.6B"
    "Qwen/Qwen3-1.7B"
    "Qwen/Qwen3-4B-Instruct-2507"
)

PORT=30000
RESULTS_DIR=~/scripts/eval_results/qwen3
LOGS_DIR=~/logs/qwen3

source ~/fc-env/bin/activate
cd ~/scripts

for MODEL in "${MODELS[@]}"; do
    SHORT=$(echo "$MODEL" | sed 's|Qwen/||')
    echo ""
    echo "================================================================"
    echo "  MODEL: $SHORT"
    echo "================================================================"

    # Kill any existing server
    ps aux | grep sglang | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null || true
    sleep 5

    # Start SGLang
    echo "[$(date +%H:%M:%S)] Starting SGLang for $SHORT..."
    python3 -m sglang.launch_server \
        --model-path "$MODEL" \
        --host 0.0.0.0 \
        --port $PORT \
        --mem-fraction-static 0.85 \
        --context-length 8192 \
        > /tmp/sglang_${SHORT}.log 2>&1 &
    SERVER_PID=$!

    # Wait for server
    echo "[$(date +%H:%M:%S)] Waiting for server..."
    for i in $(seq 1 60); do
        HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:${PORT}/health" 2>/dev/null || echo "000")
        if [ "$HTTP_CODE" = "200" ]; then
            echo "[$(date +%H:%M:%S)] Server ready after ${i}x5s"
            break
        fi
        if ! kill -0 $SERVER_PID 2>/dev/null; then
            echo "ERROR: Server died. Log:"
            tail -20 /tmp/sglang_${SHORT}.log
            continue 2
        fi
        sleep 5
    done

    # Verify
    HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:${PORT}/health" 2>/dev/null || echo "000")
    if [ "$HTTP_CODE" != "200" ]; then
        echo "ERROR: Server not ready. Skipping $SHORT."
        kill $SERVER_PID 2>/dev/null || true
        continue
    fi

    # Run BFCL generate
    echo "[$(date +%H:%M:%S)] Running BFCL generate..."
    LOCAL_SERVER_ENDPOINT=localhost LOCAL_SERVER_PORT=$PORT \
        bfcl generate --model "$MODEL" --test-category simple_python --backend sglang --skip-server-setup \
        > "${LOGS_DIR}/bfcl_generate_${SHORT}.log" 2>&1

    echo "[$(date +%H:%M:%S)] BFCL generate done."

    # Run BFCL evaluate
    echo "[$(date +%H:%M:%S)] Running BFCL evaluate..."
    bfcl evaluate --model "$MODEL" --test-category simple_python 2>&1 | tee "${LOGS_DIR}/bfcl_eval_${SHORT}.log"

    # Copy score files
    SAFE_NAME=$(echo "$MODEL" | sed 's|/|_|g')
    cp ~/fc-env/lib/python3.12/site-packages/score/data_overall.csv "${RESULTS_DIR}/bfcl_${SHORT}_score.csv" 2>/dev/null || true
    cp -r ~/fc-env/lib/python3.12/site-packages/result/${SAFE_NAME} "${RESULTS_DIR}/" 2>/dev/null || true

    # Kill server
    echo "[$(date +%H:%M:%S)] Stopping server..."
    kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    sleep 3
    ps aux | grep sglang | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null || true
    sleep 3

    echo "[$(date +%H:%M:%S)] Done with $SHORT"
done

echo ""
echo "================================================================"
echo "  SWEEP COMPLETE"
echo "================================================================"

# Generate summary
python3 -c "
import csv, os, glob

print()
print('# Qwen3 Small Model BFCL Sweep')
print()
print('| Model | BFCL simple_python Accuracy |')
print('|-------|---------------------------|')

# Include 8B result
print('| Qwen3-8B | 95.75% |')

models = ['Qwen3-4B-Instruct-2507', 'Qwen3-1.7B', 'Qwen3-0.6B']
for m in models:
    log = f'${LOGS_DIR}/bfcl_eval_{m}.log'
    if os.path.exists(log):
        with open(log) as f:
            for line in f:
                if 'Accuracy:' in line:
                    acc = line.split('Accuracy:')[1].strip()
                    print(f'| {m} | {acc} |')
                    break
    else:
        print(f'| {m} | (not run) |')
print()
" | tee "${RESULTS_DIR}/sweep_summary.md"
