#!/bin/bash
set -e

# Qwen3-0.6B fine-tuning pipeline:
# 1. Prepare data with Qwen3 tokenizer
# 2. Train LoRA (1 epoch, LR 5e-5, filtered data)
# 3. Merge adapter
# 4. Evaluate with official BFCL

cd ~/scripts
source ~/fc-env/bin/activate
export WANDB_MODE=disabled
mkdir -p ~/logs/qwen3

echo "================================================================"
echo "  STEP 1: Prepare Qwen3 training data"
echo "================================================================"

python3 -u prepare_qwen3_data.py \
  --model-name Qwen/Qwen3-0.6B \
  --output-train ./data/qwen3_train_filtered \
  --output-val ./data/qwen3_val \
  2>&1 | tee ~/logs/qwen3/data_prep.log

echo ""
echo "================================================================"
echo "  STEP 2: LoRA fine-tuning (1 epoch, LR 5e-5)"
echo "================================================================"

python3 -u train_lora.py \
  --model-name Qwen/Qwen3-0.6B \
  --train-data ./data/qwen3_train_filtered \
  --val-data ./data/qwen3_val \
  --output-dir ./outputs/qwen3-0.6b-lora \
  --lora-rank 32 \
  --epochs 1 \
  --lr 5e-5 \
  2>&1 | tee ~/logs/qwen3/train.log

echo ""
echo "================================================================"
echo "  STEP 3: Start SGLang server with merged model"
echo "================================================================"

# Kill any existing server
pkill -f "sglang.launch_server" 2>/dev/null || true
sleep 3

python3 -m sglang.launch_server \
  --model-path ./outputs/qwen3-0.6b-lora/merged \
  --host 0.0.0.0 \
  --port 30000 \
  --mem-fraction-static 0.85 \
  --context-length 8192 \
  > ~/logs/qwen3/sglang_ft.log 2>&1 &
SERVER_PID=$!

echo "Waiting for server (PID=$SERVER_PID)..."
for i in $(seq 1 120); do
    HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:30000/health" 2>/dev/null || echo "000")
    if [ "$HTTP_CODE" = "200" ]; then
        echo "Server ready after ${i}x5s"
        break
    fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "ERROR: Server died. Log:"
        tail -30 ~/logs/qwen3/sglang_ft.log
        exit 1
    fi
    sleep 5
done

echo ""
echo "================================================================"
echo "  STEP 4: Official BFCL evaluation"
echo "================================================================"

# Back up baseline BFCL results before overwriting
BFCL_RESULT_DIR=~/fc-env/lib/python3.12/site-packages/result/Qwen_Qwen3-0.6B
if [ -d "$BFCL_RESULT_DIR" ] && [ ! -d "${BFCL_RESULT_DIR}_baseline" ]; then
    cp -r "$BFCL_RESULT_DIR" "${BFCL_RESULT_DIR}_baseline"
    echo "Backed up baseline results to ${BFCL_RESULT_DIR}_baseline"
fi

LOCAL_SERVER_ENDPOINT=localhost LOCAL_SERVER_PORT=30000 \
  bfcl generate \
  --model Qwen/Qwen3-0.6B \
  --test-category simple_python \
  --backend sglang \
  --skip-server-setup \
  2>&1 | tee ~/logs/qwen3/bfcl_generate_ft.log

bfcl evaluate \
  --model Qwen/Qwen3-0.6B \
  --test-category simple_python \
  2>&1 | tee ~/logs/qwen3/bfcl_eval_ft.log

# Copy FT BFCL results
BFCL_SCORE=~/fc-env/lib/python3.12/site-packages/score/data_overall.csv
if [ -d "$BFCL_RESULT_DIR" ]; then
    cp -r "$BFCL_RESULT_DIR" ~/scripts/eval_results/qwen3/Qwen3-0.6B-FT/
fi
if [ -f "$BFCL_SCORE" ]; then
    cp "$BFCL_SCORE" ~/scripts/eval_results/qwen3/bfcl_0.6b_ft_score.csv
fi

# Kill server
kill $SERVER_PID 2>/dev/null || true
wait $SERVER_PID 2>/dev/null || true
sleep 3

echo ""
echo "================================================================"
echo "  DONE"
echo "================================================================"
echo ""
echo "Results:"
cat ~/logs/qwen3/bfcl_eval_ft.log | grep -E "accuracy|simple_python" || echo "(check log manually)"
