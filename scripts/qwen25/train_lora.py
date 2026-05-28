"""
LoRA fine-tuning with Unsloth on Qwen-2.5-7B-Instruct.
Expected: ~2-3 hours on H100, ~30GB VRAM.
"""
import argparse
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from trl import SFTTrainer
from transformers import TrainingArguments, DataCollatorForSeq2Seq
from datasets import load_from_disk


def train(args):
    # 1. Load model - full precision (no 4-bit) for LoRA
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype=None,  # auto: bf16 on H100
        load_in_4bit=False,  # Full precision LoRA
    )

    # 2. Attach LoRA adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=args.lora_rank * 2,  # alpha = 2 * rank is a good default
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    # 3. Chat template
    # Qwen3 tokenizer has its own template; use "chatml" for Unsloth compatibility.
    # Qwen2.5 also uses chatml under the hood.
    tokenizer = get_chat_template(tokenizer, chat_template="chatml")

    # 4. Load preprocessed data
    train_dataset = load_from_disk(args.train_data)
    val_dataset = load_from_disk(args.val_data)

    # 5. Trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
        dataset_num_proc=4,
        packing=True,
        args=TrainingArguments(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.1,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            optim="adamw_8bit",
            weight_decay=0.01,
            output_dir=args.output_dir,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=500,
            save_strategy="steps",
            save_steps=500,
            save_total_limit=3,
            load_best_model_at_end=True,
            report_to="wandb",
            run_name=f"lora-r{args.lora_rank}-{args.model_name.split('/')[-1]}",
        ),
    )

    # 6. Loss masking: only train on assistant responses
    if "qwen" in args.model_name.lower():
        trainer = train_on_responses_only(
            trainer,
            instruction_part="<|im_start|>user\n",
            response_part="<|im_start|>assistant\n",
        )
    else:
        trainer = train_on_responses_only(
            trainer,
            instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
            response_part="<|start_header_id|>assistant<|end_header_id|>\n\n",
        )

    # 7. Train
    trainer.train()

    # 8. Save adapter
    model.save_pretrained(f"{args.output_dir}/adapter")
    tokenizer.save_pretrained(f"{args.output_dir}/adapter")

    # 9. Save merged model for serving
    model.save_pretrained_merged(
        f"{args.output_dir}/merged",
        tokenizer,
        save_method="merged_16bit",
    )

    print(f"Adapter saved to {args.output_dir}/adapter")
    print(f"Merged model saved to {args.output_dir}/merged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--train-data", default="./data/qwen_train")
    parser.add_argument("--val-data", default="./data/qwen_val")
    parser.add_argument("--output-dir", default="./outputs/qwen-lora")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    train(args)
