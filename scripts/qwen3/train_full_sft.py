"""
Full supervised fine-tuning - updates all parameters.
Only computes loss on assistant responses (labels=-100 for everything else).
On H100 80GB: 0.6-1.7B fits easily, 7-8B fits with gradient checkpointing + bf16.
"""
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    TrainingArguments, Trainer, DataCollatorForSeq2Seq,
)
from datasets import load_from_disk
import torch
import argparse


def mask_non_assistant_labels(input_ids, tokenizer):
    """Set labels to -100 for all tokens outside assistant responses.

    For Qwen chat format (chatml), assistant turns are:
        <|im_start|>assistant\n ... <|im_end|>
    We keep labels only for the content after 'assistant\n' up to and
    including the <|im_end|> token. Everything else is masked.
    """
    labels = [-100] * len(input_ids)

    # Encode the markers we need to find
    # <|im_start|>assistant\n  ->  marks beginning of assistant turn
    # <|im_end|>               ->  marks end of any turn
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    # Encode "assistant\n" to get its token sequence
    assistant_marker_ids = tokenizer.encode("assistant\n", add_special_tokens=False)
    marker_len = len(assistant_marker_ids)

    in_assistant = False
    i = 0
    while i < len(input_ids):
        if not in_assistant:
            # Look for <|im_start|> followed by "assistant\n" tokens
            if (input_ids[i] == im_start_id
                    and i + 1 + marker_len <= len(input_ids)
                    and input_ids[i + 1 : i + 1 + marker_len] == assistant_marker_ids):
                # Skip past <|im_start|>assistant\n — don't train on those
                i += 1 + marker_len
                in_assistant = True
                continue
        else:
            # Inside assistant turn — keep labels
            labels[i] = input_ids[i]
            if input_ids[i] == im_end_id:
                in_assistant = False
        i += 1

    return labels


def train(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    model.gradient_checkpointing_enable()

    train_dataset = load_from_disk(args.train_data)
    val_dataset = load_from_disk(args.val_data)

    def tokenize(example):
        tokens = tokenizer(
            example["text"],
            truncation=True,
            max_length=args.max_seq_length,
            padding=False,
        )
        tokens["labels"] = mask_non_assistant_labels(tokens["input_ids"], tokenizer)
        return tokens

    train_dataset = train_dataset.map(tokenize, num_proc=4, remove_columns=train_dataset.column_names)
    val_dataset = val_dataset.map(tokenize, num_proc=4, remove_columns=val_dataset.column_names)

    # Filter out samples where all labels are -100
    before_train = len(train_dataset)
    before_val = len(val_dataset)
    train_dataset = train_dataset.filter(lambda x: any(l != -100 for l in x["labels"]))
    val_dataset = val_dataset.filter(lambda x: any(l != -100 for l in x["labels"]))
    print(f"Filtered: train {before_train} -> {len(train_dataset)}, val {before_val} -> {len(val_dataset)}")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        bf16=True,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.01,
        optim="adamw_torch_fused",
        max_grad_norm=1.0,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    )

    stats = trainer.train()
    print(f"Training time: {stats.metrics['train_runtime']:.0f}s")

    model.save_pretrained(f"{args.output_dir}/model")
    tokenizer.save_pretrained(f"{args.output_dir}/model")
    print(f"Model saved to {args.output_dir}/model")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--train-data", default="./data/qwen3_train_filtered")
    parser.add_argument("--val-data", default="./data/qwen3_val")
    parser.add_argument("--output-dir", default="./outputs/qwen3-0.6b-full-sft-masked")
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    args = parser.parse_args()
    train(args)
