#!/usr/bin/env python
"""MiniCPM5-1B math-expert LoRA SFT (simplified version)."""

import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "data/model/MiniCPM5-1B"
TRAIN_PATH = ROOT / "data/sft_math/train.jsonl"
VALID_PATH = ROOT / "data/sft_math/valid.jsonl"
OUTPUT_ROOT = ROOT / "experiments/task_1/LoRA"
RUN_ID = "simple-lora"
MAX_LENGTH = 2048
EPOCHS = 3
SMOKE = False
RESUME =  ROOT / "experiments/task_1/LoRA/simple-lora/checkpoint"
TARGET_MODULES = "q_proj k_proj v_proj o_proj gate_proj up_proj down_proj".split()
CHAT_TEMPLATE = (
    "{{- bos_token }}"
    "{%- for message in messages %}"
    "{%- if message['role'] == 'system' %}"
    "{{- '<|im_start|>system\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- elif message['role'] == 'user' %}"
    "{{- '<|im_start|>user\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- elif message['role'] == 'assistant' %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- generation %}"
    "{{- message['content'] + '<|im_end|>' }}"
    "{%- endgeneration %}"
    "{{- '\\n' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif %}"
)


def load_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def make_dataset(rows, tokenizer):
    """Remove overlong samples and samples without assistant loss tokens."""
    kept = []
    for row in rows:
        encoded = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_assistant_tokens_mask=True,
        )
        if len(encoded["input_ids"]) <= MAX_LENGTH and any(encoded["assistant_masks"]):
            kept.append(row)
    return Dataset.from_list(kept)


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with BF16 support is required")

    dirs = {
        name: OUTPUT_ROOT / name / RUN_ID
        for name in ("checkpoint", "tuning", "log")
    }
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=False,
        use_fast=True,
        local_files_only=True,
    )
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.chat_template = CHAT_TEMPLATE

    train_rows = load_jsonl(TRAIN_PATH)
    valid_rows = load_jsonl(VALID_PATH)
    train_prompts = {row["messages"][0]["content"] for row in train_rows}
    valid_rows = [
        row for row in valid_rows
        if row["messages"][0]["content"] not in train_prompts
    ]
    train_dataset = make_dataset(train_rows, tokenizer)
    valid_dataset = make_dataset(valid_rows, tokenizer)
    if len(train_dataset) == 0 or len(valid_dataset) == 0:
        raise RuntimeError("No usable train/validation samples after filtering")
    if SMOKE:
        train_dataset = train_dataset.select(range(min(32, len(train_dataset))))
        valid_dataset = valid_dataset.select(range(min(16, len(valid_dataset))))

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=False,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
        ),
    )
    model.print_trainable_parameters()

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=None if SMOKE else valid_dataset,
        args=SFTConfig(
            output_dir=str(dirs["checkpoint"]),
            logging_dir=str(dirs["log"] / "tensorboard"),
            run_name=RUN_ID,
            num_train_epochs=1 if SMOKE else EPOCHS,
            max_steps=1 if SMOKE else -1,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=32,
            learning_rate=2e-4,
            warmup_steps=0.03,
            lr_scheduler_type="cosine",
            bf16=True,
            bf16_full_eval=True,
            max_length=MAX_LENGTH,
            packing=False,
            assistant_only_loss=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=1 if SMOKE else 10,
            eval_strategy="no" if SMOKE else "epoch",
            save_strategy="no" if SMOKE else "epoch",
            save_total_limit=3,
            load_best_model_at_end=not SMOKE,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to=["tensorboard"],
            remove_unused_columns=False,
            seed=42,
            data_seed=42,
        ),
    )
    trainer.train(resume_from_checkpoint=str(RESUME) if RESUME else None)
    trainer.model.save_pretrained(dirs["tuning"])
    print(f"Adapter saved to {dirs['tuning']}")


if __name__ == "__main__":
    main()
