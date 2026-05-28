"""
QLoRA: 4-bit quantized base model + LoRA adapters.
Uses less VRAM (~20GB) but slightly lower quality than full LoRA.
"""
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from trl import SFTTrainer
from transformers import TrainingArguments, DataCollatorForSeq2Seq
from datasets import load_from_disk
import argparse


def train(args):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,  # QLoRA: 4-bit NF4 quantized base
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=args.lora_rank * 2,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    template = "qwen-2.5" if "qwen" in args.model_name.lower() else "llama-3.1"
    tokenizer = get_chat_template(tokenizer, chat_template=template)

    train_dataset = load_from_disk(args.train_data)
    val_dataset = load_from_disk(args.val_data)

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
            per_device_train_batch_size=8,   # Can use larger batch with 4-bit
            gradient_accumulation_steps=2,
            num_train_epochs=args.epochs,
            learning_rate=2e-4,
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
            run_name=f"qlora-r{args.lora_rank}-{args.model_name.split('/')[-1]}",
        ),
    )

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

    trainer.train()

    model.save_pretrained(f"{args.output_dir}/adapter")
    tokenizer.save_pretrained(f"{args.output_dir}/adapter")

    # For serving: merge adapter into dequantized 16-bit model
    model.save_pretrained_merged(
        f"{args.output_dir}/merged",
        tokenizer,
        save_method="merged_16bit",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--train-data", default="./data/qwen_train")
    parser.add_argument("--val-data", default="./data/qwen_val")
    parser.add_argument("--output-dir", default="./outputs/qwen-qlora")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    train(args)
