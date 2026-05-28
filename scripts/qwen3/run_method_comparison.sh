#!/bin/bash
set -eo pipefail

# Run QLoRA + Full SFT on Qwen3-0.6B, then benchmark 0.6B/4B/8B throughput.
# Prerequisites: filtered data at ~/scripts/data/qwen3_train_filtered and qwen3_val
# LoRA results already exist at ~/scripts/outputs/qwen3-0.6b-lora/

cd ~/scripts
source ~/fc-env/bin/activate
export WANDB_MODE=disabled

BFCL_RESULT_DIR=~/fc-env/lib/python3.12/site-packages/result
BFCL_SCORE_DIR=~/fc-env/lib/python3.12/site-packages/score
EVAL_DIR=~/scripts/eval_results/qwen3
LOG_DIR=~/logs/qwen3
PORT=30000
API_BASE="http://localhost:${PORT}"

mkdir -p "$EVAL_DIR" "$LOG_DIR"

wait_for_server() {
    local timeout=${1:-120}
    local elapsed=0
    while [ $elapsed -lt $timeout ]; do
        HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" "${API_BASE}/health" 2>/dev/null || echo "000")
        if [ "$HTTP_CODE" = "200" ]; then
            echo "  Server ready after ${elapsed}s"
            return 0
        fi
        sleep 5
        elapsed=$((elapsed + 5))
    done
    echo "  ERROR: Server not ready after ${timeout}s"
    return 1
}

kill_server() {
    pkill -f "sglang.launch_server" 2>/dev/null || true
    sleep 5
    pkill -9 -f "sglang.launch_server" 2>/dev/null || true
    sleep 5
}

run_bfcl_eval() {
    local model_hf_name="$1"
    local label="$2"

    # Clear cached results for this model name
    local result_dir_name=$(echo "$model_hf_name" | tr '/' '_')
    rm -rf "$BFCL_RESULT_DIR/$result_dir_name" 2>/dev/null || true

    echo "  Running BFCL generate..."
    LOCAL_SERVER_ENDPOINT=localhost LOCAL_SERVER_PORT=$PORT \
        bfcl generate --model "$model_hf_name" --test-category simple_python \
        --backend sglang --skip-server-setup \
        > "$LOG_DIR/bfcl_generate_${label}.log" 2>&1

    echo "  Running BFCL evaluate..."
    bfcl evaluate --model "$model_hf_name" --test-category simple_python \
        2>&1 | tee "$LOG_DIR/bfcl_eval_${label}.log"

    # Extract Python Simple AST accuracy from non_live CSV
    local score_file="$BFCL_SCORE_DIR/data_non_live.csv"
    if [ -f "$score_file" ]; then
        # Python Simple AST is column 6 (0-indexed: 5)
        local accuracy=$(grep "$model_hf_name\|$(echo $model_hf_name | sed 's|.*/||')" "$score_file" | tail -1 | awk -F',' '{print $6}')
        echo "  BFCL Python Simple AST: ${accuracy}"
        echo "$accuracy" > "$EVAL_DIR/accuracy_${label}.txt"
    fi

    # Copy results
    if [ -d "$BFCL_RESULT_DIR/$result_dir_name" ]; then
        cp -r "$BFCL_RESULT_DIR/$result_dir_name" "$EVAL_DIR/${label}_bfcl_results/" 2>/dev/null || true
    fi
    if [ -f "$score_file" ]; then
        cp "$score_file" "$EVAL_DIR/bfcl_score_${label}.csv"
    fi
}

# ============================================================
echo ""
echo "================================================================"
echo "  TASK 1a: QLoRA Training (Qwen3-0.6B)"
echo "================================================================"

if [ -d "./outputs/qwen3-0.6b-qlora/merged" ]; then
    echo "  QLoRA merged model already exists, skipping training."
else
    echo "  Starting QLoRA training..."

    # QLoRA uses train_qlora.py but needs chatml template and correct hyperparams
    # Patch template inline
    python3 -c "
import sys
sys.path.insert(0, '.')

from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from trl import SFTTrainer
from transformers import TrainingArguments, DataCollatorForSeq2Seq
from datasets import load_from_disk
import torch

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name='Qwen/Qwen3-0.6B',
    max_seq_length=4096,
    dtype=None,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=32,
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    lora_alpha=64,
    lora_dropout=0,
    bias='none',
    use_gradient_checkpointing='unsloth',
    random_state=42,
)

tokenizer = get_chat_template(tokenizer, chat_template='chatml')

train_dataset = load_from_disk('./data/qwen3_train_filtered')
val_dataset = load_from_disk('./data/qwen3_val')

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    dataset_text_field='text',
    max_seq_length=4096,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
    dataset_num_proc=4,
    packing=True,
    args=TrainingArguments(
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_train_epochs=1,
        learning_rate=5e-5,
        lr_scheduler_type='cosine',
        warmup_ratio=0.1,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        optim='adamw_8bit',
        weight_decay=0.01,
        output_dir='./outputs/qwen3-0.6b-qlora',
        logging_steps=10,
        eval_strategy='epoch',
        save_strategy='epoch',
        save_total_limit=1,
        report_to='none',
    ),
)

trainer = train_on_responses_only(
    trainer,
    instruction_part='<|im_start|>user\n',
    response_part='<|im_start|>assistant\n',
)

stats = trainer.train()
print(f'Training time: {stats.metrics[\"train_runtime\"]:.0f}s')

# Save
model.save_pretrained('./outputs/qwen3-0.6b-qlora/adapter')
tokenizer.save_pretrained('./outputs/qwen3-0.6b-qlora/adapter')
model.save_pretrained_merged(
    './outputs/qwen3-0.6b-qlora/merged',
    tokenizer,
    save_method='merged_16bit',
)
print('QLoRA training complete.')
" 2>&1 | tee "$LOG_DIR/train_qlora.log"
fi

# ============================================================
echo ""
echo "================================================================"
echo "  TASK 1a-eval: QLoRA BFCL Eval"
echo "================================================================"

if [ -f "$EVAL_DIR/bfcl_score_qlora.csv" ]; then
    echo "  QLoRA BFCL results exist, skipping."
else
    kill_server

    echo "  Starting SGLang with QLoRA merged model..."
    python3 -m sglang.launch_server \
        --model-path ./outputs/qwen3-0.6b-qlora/merged \
        --host 0.0.0.0 --port $PORT \
        --mem-fraction-static 0.85 --context-length 8192 \
        > "$LOG_DIR/sglang_qlora.log" 2>&1 &

    wait_for_server 180

    # Clear cached BFCL results for this model name
    rm -rf "$BFCL_RESULT_DIR/Qwen_Qwen3-0.6B" 2>/dev/null || true

    # BFCL uses the model name from the server, which for a local merged model
    # will be the path. We need to register it as Qwen/Qwen3-0.6B for BFCL.
    # Workaround: use the HF name and let BFCL talk to our local server.
    run_bfcl_eval "Qwen/Qwen3-0.6B" "qlora"

    kill_server
fi

# ============================================================
echo ""
echo "================================================================"
echo "  TASK 1b: Full SFT Training (Qwen3-0.6B)"
echo "================================================================"

if [ -d "./outputs/qwen3-0.6b-full-sft/model" ]; then
    echo "  Full SFT model already exists, skipping training."
else
    echo "  Starting Full SFT training..."

    python3 -c "
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    TrainingArguments, Trainer, DataCollatorForSeq2Seq,
)
from datasets import load_from_disk
import torch

tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'right'

model = AutoModelForCausalLM.from_pretrained(
    'Qwen/Qwen3-0.6B',
    torch_dtype=torch.bfloat16,
    device_map='auto',
)

model.gradient_checkpointing_enable()

train_dataset = load_from_disk('./data/qwen3_train_filtered')
val_dataset = load_from_disk('./data/qwen3_val')

def tokenize(example):
    tokens = tokenizer(
        example['text'],
        truncation=True,
        max_length=4096,
        padding=False,
    )
    tokens['labels'] = tokens['input_ids'].copy()
    return tokens

train_dataset = train_dataset.map(tokenize, num_proc=4, remove_columns=train_dataset.column_names)
val_dataset = val_dataset.map(tokenize, num_proc=4, remove_columns=val_dataset.column_names)

training_args = TrainingArguments(
    output_dir='./outputs/qwen3-0.6b-full-sft',
    num_train_epochs=1,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    gradient_checkpointing=True,
    bf16=True,
    learning_rate=5e-5,
    lr_scheduler_type='cosine',
    warmup_ratio=0.1,
    weight_decay=0.01,
    optim='adamw_torch_fused',
    max_grad_norm=1.0,
    logging_steps=10,
    eval_strategy='epoch',
    save_strategy='epoch',
    save_total_limit=1,
    report_to='none',
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
)

stats = trainer.train()
print(f'Training time: {stats.metrics[\"train_runtime\"]:.0f}s')

model.save_pretrained('./outputs/qwen3-0.6b-full-sft/model')
tokenizer.save_pretrained('./outputs/qwen3-0.6b-full-sft/model')
print('Full SFT training complete.')
" 2>&1 | tee "$LOG_DIR/train_full_sft.log"
fi

# ============================================================
echo ""
echo "================================================================"
echo "  TASK 1b-eval: Full SFT BFCL Eval"
echo "================================================================"

if [ -f "$EVAL_DIR/bfcl_score_full_sft.csv" ]; then
    echo "  Full SFT BFCL results exist, skipping."
else
    kill_server

    echo "  Starting SGLang with Full SFT model..."
    python3 -m sglang.launch_server \
        --model-path ./outputs/qwen3-0.6b-full-sft/model \
        --host 0.0.0.0 --port $PORT \
        --mem-fraction-static 0.85 --context-length 8192 \
        > "$LOG_DIR/sglang_full_sft.log" 2>&1 &

    wait_for_server 180

    rm -rf "$BFCL_RESULT_DIR/Qwen_Qwen3-0.6B" 2>/dev/null || true

    run_bfcl_eval "Qwen/Qwen3-0.6B" "full_sft"

    kill_server
fi

# ============================================================
echo ""
echo "================================================================"
echo "  TASK 2: Throughput Benchmark (0.6B, 4B, 8B at c=32)"
echo "================================================================"

benchmark_model() {
    local model_path="$1"
    local label="$2"
    local result_file="$EVAL_DIR/bench_${label}.json"

    if [ -f "$result_file" ]; then
        echo "  $label benchmark exists, skipping."
        return 0
    fi

    kill_server

    echo "  Starting SGLang for $label..."
    python3 -m sglang.launch_server \
        --model-path "$model_path" \
        --host 0.0.0.0 --port $PORT \
        --mem-fraction-static 0.85 --context-length 8192 \
        > "$LOG_DIR/sglang_bench_${label}.log" 2>&1 &

    if ! wait_for_server 300; then
        echo "  ERROR: Server failed to start for $label"
        kill_server
        return 1
    fi

    echo "  Running benchmark (all concurrency levels)..."
    python3 -u benchmark_bfcl.py \
        --api-base "$API_BASE" \
        --num-requests 200 \
        --no-think \
        --config-name "$label" \
        --output-dir "$EVAL_DIR" \
        2>&1 | tee "$LOG_DIR/bench_${label}.log"

    kill_server
}

benchmark_model "Qwen/Qwen3-0.6B" "qwen3_0.6b"
benchmark_model "Qwen/Qwen3-4B-Instruct-2507" "qwen3_4b"
benchmark_model "Qwen/Qwen3-8B" "qwen3_8b"

# ============================================================
echo ""
echo "================================================================"
echo "  GENERATING SUMMARY TABLES"
echo "================================================================"

python3 -u -c "
import json, os, csv, glob

eval_dir = '$EVAL_DIR'

# Table 1: Method comparison
print()
print('## Table 1: Fine-Tuning Method Comparison (Qwen3-0.6B)')
print()
print('| Method   | BFCL Accuracy | Delta vs Baseline | Train Time | Notes |')
print('|----------|---------------|-------------------|------------|-------|')

baseline_acc = 82.25

# Read scores from CSV files
methods = [
    ('Baseline', None, baseline_acc),
    ('LoRA', 'lora', 49.50),  # from previous session
    ('QLoRA', 'qlora', None),
    ('Full SFT', 'full_sft', None),
]

for name, label, fixed_acc in methods:
    if fixed_acc is not None:
        acc = fixed_acc
    else:
        # Read from accuracy txt file saved during eval
        acc_path = os.path.join(eval_dir, f'accuracy_{label}.txt')
        if os.path.exists(acc_path):
            with open(acc_path) as f:
                raw = f.read().strip().replace('%', '')
                try:
                    acc = float(raw)
                except ValueError:
                    acc = None
        else:
            acc = None

    # Get train time from log
    train_time = '--'
    if label:
        log_path = os.path.join('$LOG_DIR', f'train_{label}.log')
        if os.path.exists(log_path):
            with open(log_path) as f:
                for line in f:
                    if 'train_runtime' in line:
                        import re as _re
                        m = _re.search(r'train_runtime.*?(\d+\.?\d*)', line)
                        if m:
                            secs = float(m.group(1))
                            train_time = f'{secs/60:.0f}min'
                    elif 'Training time:' in line:
                        train_time = line.strip().split(':', 1)[-1].strip()

    if acc is not None:
        delta = f'{acc - baseline_acc:+.2f}pp' if name != 'Baseline' else '--'
        print(f'| {name:8} | {acc:6.2f}%       | {delta:17} | {train_time:10} |       |')
    else:
        print(f'| {name:8} | {"?":>13} | {"?":>17} | {train_time:10} |       |')

# Table 2: Cost-accuracy Pareto
print()
print('## Table 2: Cost-Accuracy Pareto Frontier')
print()
print('| Model      | BFCL Accuracy | Throughput@32 (tok/s) | Est \$/M tokens |')
print('|------------|---------------|-----------------------|----------------|')

models = [
    ('Qwen3-0.6B', 82.25, 'qwen3_0.6b'),
    ('Qwen3-1.7B', 89.00, None),  # already have: 3,670 tok/s
    ('Qwen3-4B',   93.75, 'qwen3_4b'),
    ('Qwen3-8B',   95.75, 'qwen3_8b'),
]

h100_rate = 3.40  # $/hr

for name, acc, bench_label in models:
    throughput = None
    if bench_label:
        bench_path = os.path.join(eval_dir, f'bench_{bench_label}.json')
        if os.path.exists(bench_path):
            with open(bench_path) as f:
                data = json.load(f)
            results = data.get('results', data)
            if '32' in results:
                throughput = results['32'].get('throughput_tok_s')
            elif isinstance(results, list):
                for entry in results:
                    if entry.get('concurrency') == 32:
                        throughput = entry.get('throughput_tok_s')
                        break
    elif name == 'Qwen3-1.7B':
        throughput = 3670

    if throughput:
        cost = h100_rate / (throughput * 3.6)  # $/M tokens = rate_per_hr / (tok_per_sec * 3600 / 1e6)
        print(f'| {name:10} | {acc:6.2f}%       | {throughput:>21,.0f} | \${cost:13.2f} |')
    else:
        print(f'| {name:10} | {acc:6.2f}%       | {\"?\":>21} | {\"?\":>14} |')

print()
" | tee "$EVAL_DIR/method_comparison.md"

echo ""
echo "================================================================"
echo "  ALL TASKS COMPLETE"
echo "================================================================"
echo "Results saved to $EVAL_DIR/method_comparison.md"
