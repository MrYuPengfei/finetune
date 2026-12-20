#!/usr/bin/env python
"""MiniCPM5-1B math-expert LoRA SFT. Run from any working directory."""

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import random
import re
import sys
import traceback
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
TRAIN_CHAT_TEMPLATE = (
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="data/model/MiniCPM5-1B")
    parser.add_argument("--method", default="lora", choices=["lora", "prompt"])
    parser.add_argument("--train-data", default="data/sft_math/train.jsonl")
    parser.add_argument("--valid-data", default="data/sft_math/valid.jsonl")
    parser.add_argument("--output-root", default="experiments/task_1/LoRA")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=32)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def project_relative(value):
    if value is None:
        return None
    path = Path(value)
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, OSError):
        return str(value)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) != 2:
                raise ValueError(f"{path}:{line_number}: expected two messages")
            if [message.get("role") for message in messages] != ["user", "assistant"]:
                raise ValueError(f"{path}:{line_number}: expected user then assistant")
            if any(not str(message.get("content", "")).strip() for message in messages):
                raise ValueError(f"{path}:{line_number}: empty message content")
            rows.append({"messages": messages, "line_number": line_number})
    return rows


def length_statistics(lengths):
    if not lengths:
        return {"count": 0}
    ordered = sorted(lengths)

    def percentile(fraction):
        position = min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)
        return ordered[max(0, position)]

    return {
        "count": len(ordered),
        "min": ordered[0],
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": ordered[-1],
        "mean": round(sum(ordered) / len(ordered), 3),
    }


def tokenize_and_filter(rows, tokenizer, max_length):
    kept = []
    lengths = []
    kept_lengths = []
    kept_line_numbers = []
    overlength = []
    empty_assistant_mask = []
    for row in rows:
        encoded = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_assistant_tokens_mask=True,
        )
        length = len(encoded["input_ids"])
        assistant_tokens = sum(encoded["assistant_masks"])
        lengths.append(length)
        if length > max_length:
            overlength.append({"line": row["line_number"], "length": length})
            continue
        if assistant_tokens == 0:
            empty_assistant_mask.append(row["line_number"])
            continue
        kept.append({"messages": row["messages"]})
        kept_lengths.append(length)
        kept_line_numbers.append(row["line_number"])
    report = {
        "input_samples": len(rows),
        "kept_samples": len(kept),
        "lengths_before_filtering": length_statistics(lengths),
        "max_length": max_length,
        "overlength_count": len(overlength),
        "overlength_samples": overlength,
        "empty_assistant_mask_count": len(empty_assistant_mask),
        "empty_assistant_mask_lines": empty_assistant_mask,
        "kept_lengths": kept_lengths,
        "kept_line_numbers": kept_line_numbers,
    }
    return Dataset.from_list(kept), report


def smoke_subset(dataset, report, size, include_longest=False):
    if len(dataset) <= size:
        return dataset
    if include_longest:
        lengths = report["kept_lengths"]
        longest_count = min(4, size)
        selected = sorted(
            sorted(range(len(dataset)), key=lambda index: lengths[index], reverse=True)[
                :longest_count
            ]
        )
        remaining = [index for index in range(len(dataset)) if index not in selected]
        random.Random(42).shuffle(remaining)
        selected.extend(remaining[: size - len(selected)])
        return dataset.select(sorted(selected))
    return dataset.select(range(size))


def model_revision(model_path):
    metadata_dir = model_path / ".cache" / "huggingface" / "download"
    if metadata_dir.exists():
        for path in sorted(metadata_dir.glob("*.metadata")):
            lines = path.read_text(encoding="utf-8").splitlines()
            if lines:
                return lines[0]
    config_path = model_path / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        return config.get("_commit_hash") or "local-directory"
    return "unknown"


def environment_info(model_path):
    packages = {}
    for name in ["torch", "transformers", "trl", "peft", "accelerate", "datasets"]:
        packages[name] = metadata.version(name)
    origin_path = model_path / "origin_verification.json"
    origin = (
        json.loads(origin_path.read_text(encoding="utf-8"))
        if origin_path.exists()
        else None
    )
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "bf16_supported": torch.cuda.is_bf16_supported()
        if torch.cuda.is_available()
        else False,
        "base_model_source": "openbmb/MiniCPM5-1B",
        "base_model_revision": model_revision(model_path),
        "base_model_origin": origin,
    }


def create_run_directories(output_root, run_id):
    directories = {
        name: output_root / name / run_id
        for name in ["checkpoint", "tuning", "log", "summary", "test"]
    }
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    return directories


def run(args, run_id, directories):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this experiment")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not support BF16")
    if args.max_length <= 0:
        raise ValueError("--max-length must be positive")
    if args.micro_batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        raise ValueError("Batch size and gradient accumulation steps must be positive")

    model_path = project_path(args.model)
    train_path = project_path(args.train_data)
    valid_path = project_path(args.valid_data)
    resume = (
        project_path(args.resume_from_checkpoint)
        if args.resume_from_checkpoint
        else None
    )
    if not (model_path / "config.json").exists():
        raise FileNotFoundError(f"Local base model is incomplete: {model_path}")
    if (model_path / "gguf_conversion.json").exists():
        raise ValueError("GGUF-converted models are not allowed; use original unquantized weights")
    if resume is not None and not resume.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {resume}")

    write_json(
        directories["summary"] / "config.json",
        {
            "run_id": run_id,
            "mode": "smoke" if args.smoke else "full",
            "model": args.model,
            "train_data": args.train_data,
            "valid_data": args.valid_data,
            "output_root": args.output_root,
            "resume_from_checkpoint": args.resume_from_checkpoint,
            "max_length": args.max_length,
            "epochs": 1 if args.smoke else args.epochs,
            "max_steps": 1 if args.smoke else -1,
            "learning_rate": 2e-4,
            "micro_batch_size": args.micro_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_batch_size": args.micro_batch_size * args.gradient_accumulation_steps,
            "gradient_checkpointing": not args.no_gradient_checkpointing,
            "method": args.method,
            "lora": {
                "r": 32,
                "lora_alpha": 64,
                "lora_dropout": 0.05,
                "bias": "none",
                "task_type": "CAUSAL_LM",
                "target_modules": TARGET_MODULES,
            },
            "warmup_steps": 0.03,
            "lr_scheduler_type": "cosine",
            "seed": 42,
            "precision": "bf16",
            "assistant_only_loss": True,
            "command": [Path(sys.argv[0]).as_posix(), *sys.argv[1:]],
        },
    )
    write_json(directories["summary"] / "environment.json", environment_info(model_path))

    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=False, use_fast=True, local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = TRAIN_CHAT_TEMPLATE

    train_rows = load_jsonl(train_path)
    valid_rows = load_jsonl(valid_path)
    train_prompts = {row["messages"][0]["content"] for row in train_rows}
    clean_valid_rows = [
        row for row in valid_rows if row["messages"][0]["content"] not in train_prompts
    ]
    overlap_removed = len(valid_rows) - len(clean_valid_rows)

    train_dataset, train_report = tokenize_and_filter(
        train_rows, tokenizer, args.max_length
    )
    valid_dataset, valid_report = tokenize_and_filter(
        clean_valid_rows, tokenizer, args.max_length
    )
    if len(train_dataset) == 0 or len(valid_dataset) == 0:
        raise RuntimeError("No usable train/validation samples remain after filtering")

    write_json(
        directories["summary"] / "data_manifest.json",
        {
            "train": {
                "path": args.train_data,
                "sha256": sha256_file(train_path),
                "rows": len(train_rows),
            },
            "validation": {
                "path": args.valid_data,
                "sha256": sha256_file(valid_path),
                "rows": len(valid_rows),
                "shared_prompt_rows_removed": overlap_removed,
                "rows_after_overlap_filter": len(clean_valid_rows),
                "note": "Validation loss is used for checkpoint selection; it is not an independent benchmark.",
            },
        },
    )

    if args.smoke:
        train_dataset = smoke_subset(
            train_dataset, train_report, 32, include_longest=True
        )
        valid_dataset = smoke_subset(valid_dataset, valid_report, 16)

    train_report.pop("kept_lengths")
    valid_report.pop("kept_lengths")
    train_report["kept_line_numbers"] = train_report["kept_line_numbers"][:100]
    valid_report["kept_line_numbers"] = valid_report["kept_line_numbers"][:100]
    write_json(
        directories["summary"] / "tokenization_report.json",
        {
            "train": train_report,
            "validation": valid_report,
            "validation_shared_prompt_rows_removed_before_tokenization": overlap_removed,
            "smoke_train_samples": len(train_dataset) if args.smoke else None,
            "smoke_validation_samples": len(valid_dataset) if args.smoke else None,
            "note": "Only the first 100 retained source line numbers are stored per split.",
        },
    )

    logging.info("Loading base model from %s", model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=False,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.config._name_or_path = args.model
    lora_config = LoraConfig(
        base_model_name_or_path=args.model,
        r=32 if args.method == "lora" else 16,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_parameters = sum(p.numel() for p in model.parameters())
    logging.info(
        "Trainable parameters: %s / %s (%.4f%%)",
        trainable_parameters,
        total_parameters,
        100 * trainable_parameters / total_parameters,
    )

    os.environ["TENSORBOARD_LOGGING_DIR"] = str(directories["log"] / "tensorboard")
    trainer_args = SFTConfig(
        output_dir=str(directories["checkpoint"]),
        run_name=run_id,
        num_train_epochs=1 if args.smoke else args.epochs,
        max_steps=1 if args.smoke else -1,
        per_device_train_batch_size=args.micro_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=2e-4,
        warmup_steps=0.03,
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        bf16=True,
        bf16_full_eval=True,
        max_length=args.max_length,
        packing=False,
        assistant_only_loss=True,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10 if not args.smoke else 1,
        eval_strategy="no" if args.smoke else "epoch",
        save_strategy="steps" if args.smoke else "epoch",
        save_steps=1,
        save_total_limit=1 if args.smoke else 3,
        # A resumed run must keep its own final adapter; loading the old best
        # checkpoint would silently discard the requested continued training.
        load_best_model_at_end=not (args.smoke or resume is not None),
        metric_for_best_model=None if (args.smoke or resume is not None) else "eval_loss",
        greater_is_better=None if (args.smoke or resume is not None) else False,
        report_to=["tensorboard"],
        dataloader_num_workers=0,
        remove_unused_columns=False,
        seed=42,
        data_seed=42,
    )
    trainer = SFTTrainer(
        model=model,
        args=trainer_args,
        train_dataset=train_dataset,
        eval_dataset=None if args.smoke else valid_dataset,
        processing_class=tokenizer,
    )
    torch.cuda.reset_peak_memory_stats()
    train_result = trainer.train(
        resume_from_checkpoint=str(resume) if resume is not None else None
    )
    trainer.model.save_pretrained(directories["tuning"], safe_serialization=True)

    adapter_path = directories["tuning"] / "adapter_model.safetensors"
    metrics = {
        "run_id": run_id,
        "mode": "smoke" if args.smoke else "full",
        "train_metrics": train_result.metrics,
        "log_history": trainer.state.log_history,
        "best_model_checkpoint": project_relative(trainer.state.best_model_checkpoint),
        "global_step": trainer.state.global_step,
        "trainable_parameters": trainable_parameters,
        "total_parameters": total_parameters,
        "trainable_parameter_percent": 100 * trainable_parameters / total_parameters,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "peak_gpu_memory_reserved_bytes": torch.cuda.max_memory_reserved(),
        "adapter_path": project_relative(adapter_path),
        "adapter_sha256": sha256_file(adapter_path),
        "adapter_size_bytes": adapter_path.stat().st_size,
    }
    write_json(directories["summary"] / "train_metrics.json", metrics)
    logging.info("Saved adapter to %s", directories["tuning"])
    return metrics


def main():
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = args.run_id or f"{'smoke' if args.smoke else 'full'}-{timestamp}"
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
        raise ValueError("--run-id may contain only letters, numbers, dot, underscore and dash")
    output_root = project_path(args.output_root)
    directories = create_run_directories(output_root, run_id)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(
        directories["log"] / "train.log", encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.handlers = [file_handler, stream_handler]

    status_path = directories["summary"] / "status.json"
    started_at = utc_now()
    write_json(
        status_path,
        {"run_id": run_id, "state": "running", "started_at": started_at},
    )
    try:
        metrics = run(args, run_id, directories)
        write_json(
            status_path,
            {
                "run_id": run_id,
                "state": "succeeded",
                "started_at": started_at,
                "finished_at": utc_now(),
                "global_step": metrics["global_step"],
                "adapter_path": metrics["adapter_path"],
            },
        )
    except Exception as error:
        logging.error("Training failed:\n%s", traceback.format_exc())
        write_json(
            status_path,
            {
                "run_id": run_id,
                "state": "failed",
                "started_at": started_at,
                "finished_at": utc_now(),
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise


if __name__ == "__main__":
    main()
