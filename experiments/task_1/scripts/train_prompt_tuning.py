#!/usr/bin/env python
"""MiniCPM5-1B math-expert Prompt Tuning SFT. Run from any working directory."""

import argparse
import logging
import os
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path

import torch
from peft import PromptTuningConfig, PromptTuningInit, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

from train_lora import (
    TRAIN_CHAT_TEMPLATE,
    create_run_directories,
    environment_info,
    load_jsonl,
    project_path,
    project_relative,
    sha256_file,
    smoke_subset,
    tokenize_and_filter,
    utc_now,
    write_json,
)

DEFAULT_INIT_TEXT = (
    "You are a mathematics tutor. Solve each problem carefully, show clear "
    "reasoning, and give the final answer in the required format."
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="data/model/MiniCPM5-1B")
    parser.add_argument("--train-data", default="data/sft_math/train.jsonl")
    parser.add_argument("--valid-data", default="data/sft_math/valid.jsonl")
    parser.add_argument("--output-root", default="experiments/task_1/Prompt_Tuning")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--num-virtual-tokens", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=5e-3)
    parser.add_argument("--init", choices=["text", "random"], default="text")
    parser.add_argument("--init-text", default=DEFAULT_INIT_TEXT)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def run(args, run_id, directories):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this experiment")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not support BF16")
    if args.num_virtual_tokens <= 0:
        raise ValueError("--num-virtual-tokens must be positive")
    if args.max_length <= args.num_virtual_tokens:
        raise ValueError("--max-length must exceed --num-virtual-tokens")
    if args.epochs <= 0 or args.learning_rate <= 0:
        raise ValueError("--epochs and --learning-rate must be positive")
    if args.init == "text" and not args.init_text.strip():
        raise ValueError("--init-text cannot be empty with --init text")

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

    text_max_length = args.max_length - args.num_virtual_tokens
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
            "text_max_length": text_max_length,
            "epochs": 1 if args.smoke else args.epochs,
            "max_steps": 1 if args.smoke else -1,
            "learning_rate": args.learning_rate,
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 32,
            "effective_batch_size": 32,
            "prompt_tuning": {
                "num_virtual_tokens": args.num_virtual_tokens,
                "prompt_tuning_init": args.init.upper(),
                "prompt_tuning_init_text": args.init_text if args.init == "text" else None,
                "task_type": "CAUSAL_LM",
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
        train_rows, tokenizer, text_max_length
    )
    valid_dataset, valid_report = tokenize_and_filter(
        clean_valid_rows, tokenizer, text_max_length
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
            "note": "Text length excludes virtual tokens; their sum is bounded by the configured total max_length.",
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
    hidden_size = model.config.hidden_size
    prompt_config = PromptTuningConfig(
        base_model_name_or_path=args.model,
        task_type="CAUSAL_LM",
        num_virtual_tokens=args.num_virtual_tokens,
        prompt_tuning_init=(
            PromptTuningInit.TEXT if args.init == "text" else PromptTuningInit.RANDOM
        ),
        prompt_tuning_init_text=args.init_text if args.init == "text" else None,
        tokenizer_name_or_path=str(model_path) if args.init == "text" else None,
        tokenizer_kwargs=(
            {"trust_remote_code": False, "local_files_only": True}
            if args.init == "text"
            else None
        ),
    )
    model = get_peft_model(model, prompt_config)
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_parameters = sum(p.numel() for p in model.parameters())
    expected_parameters = args.num_virtual_tokens * hidden_size
    if trainable_parameters != expected_parameters:
        raise RuntimeError(
            f"Expected {expected_parameters} soft-prompt parameters, got {trainable_parameters}"
        )
    logging.info(
        "Trainable soft-prompt parameters: %s / %s (%.6f%%)",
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
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=32,
        learning_rate=args.learning_rate,
        warmup_steps=0.03,
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        bf16=True,
        bf16_full_eval=True,
        max_length=text_max_length,
        packing=False,
        assistant_only_loss=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10 if not args.smoke else 1,
        eval_strategy="no" if args.smoke else "epoch",
        save_strategy="steps" if args.smoke else "epoch",
        save_steps=1,
        save_total_limit=1 if args.smoke else 3,
        load_best_model_at_end=False if args.smoke else True,
        metric_for_best_model=None if args.smoke else "eval_loss",
        greater_is_better=None if args.smoke else False,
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
        "adapter_path": project_relative(adapter_path),
        "adapter_sha256": sha256_file(adapter_path),
        "adapter_size_bytes": adapter_path.stat().st_size,
    }
    write_json(directories["summary"] / "train_metrics.json", metrics)
    logging.info("Saved soft prompt to %s", directories["tuning"])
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
