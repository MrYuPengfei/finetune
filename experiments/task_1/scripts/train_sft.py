#!/usr/bin/env python
"""Run a controlled MiniCPM5-1B full-parameter or LoRA SFT experiment."""

import argparse
import hashlib
import json
import logging
import math
import platform
import re
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

PROJECT_ROOT = Path(__file__).resolve().parents[3]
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
DEFAULTS = {
    "epochs": 1.0,
    "max_steps": None,
    "micro_batch_size": 1,
    "eval_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "learning_rate": 1e-5,
    "warmup_ratio": 0.03,
    "lr_scheduler_type": "cosine",
    "max_grad_norm": 1.0,
    "weight_decay": 0.0,
    "optimizer": "adafactor",
    "max_length": 384,
    "train_samples": None,
    "valid_samples": None,
    "assistant_only_loss": True,
    "gradient_checkpointing": True,
    "attn_implementation": "sdpa",
    "logging_steps": 1,
    "seed": 42,
    "save_final_model": True,
    "save_strategy": "no",
    "save_steps": 0,
    "save_total_limit": None,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Project-relative JSON config")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=JSON_VALUE",
        help="Override a config key; repeat as needed",
    )
    return parser.parse_args()


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def project_relative(value):
    if value is None:
        return None
    try:
        return Path(value).resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, OSError):
        return str(value)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value):
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_config(path, overrides):
    config = dict(DEFAULTS)
    config.update(json.loads(path.read_text(encoding="utf-8")))
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Invalid override: {override}")
        key, raw_value = override.split("=", 1)
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
        target = config
        parts = key.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    return config


def validate_config(config):
    required = [
        "run_id",
        "method",
        "model",
        "train_data",
        "valid_data",
        "output_root",
    ]
    missing = [key for key in required if not config.get(key)]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")
    if config["method"] not in {"fft", "lora"}:
        raise ValueError("method must be 'fft' or 'lora'")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", str(config["run_id"])):
        raise ValueError("run_id may contain only letters, numbers, dot, underscore and dash")
    for key in ["max_length", "micro_batch_size", "eval_batch_size", "gradient_accumulation_steps"]:
        if int(config[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    if float(config["epochs"]) <= 0 and not config.get("max_steps"):
        raise ValueError("epochs must be positive when max_steps is not set")
    if not 0 <= float(config["warmup_ratio"]) < 1:
        raise ValueError("warmup_ratio must be in [0, 1)")
    if config["method"] == "lora":
        lora = config.get("lora")
        if not isinstance(lora, dict):
            raise ValueError("LoRA runs require a lora object")
        if int(lora.get("r", 0)) <= 0:
            raise ValueError("lora.r must be positive")
        if not lora.get("target_modules"):
            raise ValueError("lora.target_modules must not be empty")
    if config["save_strategy"] not in {"no", "steps", "epoch"}:
        raise ValueError("save_strategy must be 'no', 'steps' or 'epoch'")
    if config["save_strategy"] == "steps" and int(config["save_steps"]) <= 0:
        raise ValueError("save_steps must be positive when save_strategy is 'steps'")
    if config["save_total_limit"] is not None and int(config["save_total_limit"]) <= 0:
        raise ValueError("save_total_limit must be positive when set")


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
            rows.append({"messages": messages, "source_line": line_number})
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


def select_rows(rows, tokenizer, max_length, limit, excluded_prompts=None):
    excluded_prompts = excluded_prompts or set()
    selected = []
    scanned = 0
    overlap = 0
    overlength = 0
    empty_mask = 0
    for row in rows:
        prompt = row["messages"][0]["content"]
        if prompt in excluded_prompts:
            overlap += 1
            continue
        scanned += 1
        encoded = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_assistant_tokens_mask=True,
        )
        length = len(encoded["input_ids"])
        supervised_tokens = int(sum(encoded["assistant_masks"]))
        if length > max_length:
            overlength += 1
            continue
        if supervised_tokens == 0:
            empty_mask += 1
            continue
        selected.append(
            {
                "messages": row["messages"],
                "source_line": row["source_line"],
                "token_length": length,
                "supervised_tokens": supervised_tokens,
            }
        )
        if limit is not None and len(selected) >= limit:
            break
    if not selected:
        raise RuntimeError("No usable samples remain after filtering")
    messages = [row["messages"] for row in selected]
    report = {
        "source_rows": len(rows),
        "scanned_rows": scanned,
        "selected_rows": len(selected),
        "selection_limit": limit,
        "selection_complete": limit is None or len(selected) < limit or scanned == len(rows),
        "shared_prompt_rows_skipped": overlap,
        "overlength_rows_skipped": overlength,
        "empty_assistant_mask_rows_skipped": empty_mask,
        "token_lengths": length_statistics([row["token_length"] for row in selected]),
        "supervised_tokens": sum(row["supervised_tokens"] for row in selected),
        "selected_source_lines": [row["source_line"] for row in selected],
        "selection_sha256": sha256_json(messages),
    }
    return Dataset.from_list([{"messages": item} for item in messages]), report


def package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def environment_info(model_path):
    origin_path = model_path / "origin_verification.json"
    origin = (
        json.loads(origin_path.read_text(encoding="utf-8"))
        if origin_path.exists()
        else None
    )
    gpu = None
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        gpu = {
            "name": properties.name,
            "total_memory_bytes": properties.total_memory,
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "bf16_supported": torch.cuda.is_bf16_supported(),
        }
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            name: package_version(name)
            for name in ["torch", "transformers", "trl", "peft", "accelerate", "datasets"]
        },
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": gpu,
        "base_model_origin": origin,
    }


def create_run_directories(output_root, run_id):
    directories = {
        name: output_root / name / run_id
        for name in ["checkpoint", "tuning", "log", "summary", "test"]
    }
    occupied = [
        project_relative(path)
        for path in directories.values()
        if path.exists() and any(path.iterdir())
    ]
    if occupied:
        raise FileExistsError(f"Run directories already contain data: {occupied}")
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    return directories


def parameter_report(model, base_parameters, target_matches, lora_config):
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in trainable)
    dtypes = Counter(str(parameter.dtype) for parameter in model.parameters())
    return {
        "base_parameters": base_parameters,
        "total_parameters": total_parameters,
        "added_parameters": total_parameters - base_parameters,
        "trainable_parameters": trainable_parameters,
        "frozen_parameters": total_parameters - trainable_parameters,
        "trainable_parameter_percent": 100 * trainable_parameters / total_parameters,
        "trainable_parameter_bytes": sum(
            parameter.numel() * parameter.element_size() for parameter in trainable
        ),
        "parameter_dtypes": dict(dtypes),
        "all_base_parameters_trainable": trainable_parameters == base_parameters
        if lora_config is None
        else False,
        "target_module_match_count": len(target_matches),
        "target_module_matches": target_matches,
        "trainable_parameter_names_sample": [
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        ][:24],
        "lora": lora_config.to_dict() if lora_config is not None else None,
    }


def optimizer_state_report(optimizer):
    tensor_count = 0
    element_count = 0
    byte_count = 0
    devices = Counter()
    dtypes = Counter()
    for state in optimizer.state.values():
        for value in state.values():
            if not torch.is_tensor(value):
                continue
            tensor_count += 1
            element_count += value.numel()
            byte_count += value.numel() * value.element_size()
            devices[str(value.device)] += 1
            dtypes[str(value.dtype)] += 1
    return {
        "optimizer_class": type(optimizer).__name__,
        "state_tensor_count": tensor_count,
        "state_element_count": element_count,
        "state_bytes": byte_count,
        "state_devices": dict(devices),
        "state_dtypes": dict(dtypes),
    }


def artifact_report(path):
    files = []
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        files.append(
            {
                "path": project_relative(file_path),
                "size_bytes": file_path.stat().st_size,
                "sha256": sha256_file(file_path),
            }
        )
    return {
        "path": project_relative(path),
        "file_count": len(files),
        "total_size_bytes": sum(item["size_bytes"] for item in files),
        "files": files,
    }


def memory_report():
    return {
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def timed_call(function):
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = function()
    torch.cuda.synchronize()
    return result, time.perf_counter() - started


def run(config, config_path, directories, started_at):
    run_started_perf = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not support BF16")

    model_path = project_path(config["model"])
    train_path = project_path(config["train_data"])
    valid_path = project_path(config["valid_data"])
    if not (model_path / "config.json").exists():
        raise FileNotFoundError(f"Local base model is incomplete: {model_path}")
    origin_path = model_path / "origin_verification.json"
    if origin_path.exists():
        origin = json.loads(origin_path.read_text(encoding="utf-8"))
        if not origin.get("original_unquantized", False):
            raise ValueError("The base model must use original unquantized weights")

    set_seed(int(config["seed"]))
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=False, use_fast=True, local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = TRAIN_CHAT_TEMPLATE

    train_rows = load_jsonl(train_path)
    valid_rows = load_jsonl(valid_path)
    train_prompts = {row["messages"][0]["content"] for row in train_rows}
    train_dataset, train_report = select_rows(
        train_rows,
        tokenizer,
        int(config["max_length"]),
        config["train_samples"],
    )
    valid_dataset, valid_report = select_rows(
        valid_rows,
        tokenizer,
        int(config["max_length"]),
        config["valid_samples"],
        excluded_prompts=train_prompts,
    )

    write_json(
        directories["summary"] / "data_manifest.json",
        {
            "train": {
                "path": config["train_data"],
                "sha256": sha256_file(train_path),
                "rows": len(train_rows),
            },
            "validation": {
                "path": config["valid_data"],
                "sha256": sha256_file(valid_path),
                "rows": len(valid_rows),
                "shared_prompt_rows_removed": valid_report[
                    "shared_prompt_rows_skipped"
                ],
            },
        },
    )
    write_json(
        directories["summary"] / "tokenization_report.json",
        {
            "chat_template": "MiniCPM5 training-only template with generation markers",
            "train": train_report,
            "validation": valid_report,
            "note": "The patched template is not saved; inference uses the original tokenizer.",
        },
    )

    logging.info("Loading base model from %s", model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=False,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation=config["attn_implementation"],
    )
    model.config.use_cache = False
    if config["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    base_parameters = sum(parameter.numel() for parameter in model.parameters())
    target_matches = []
    lora_config = None
    if config["method"] == "lora":
        lora = config["lora"]
        targets = tuple(lora["target_modules"])
        target_matches = [
            name for name, _ in model.named_modules() if name.endswith(targets)
        ]
        if not target_matches:
            raise ValueError("No model modules matched lora.target_modules")
        if config["gradient_checkpointing"]:
            model.enable_input_require_grads()
        lora_config = LoraConfig(
            base_model_name_or_path=config["model"],
            r=int(lora["r"]),
            lora_alpha=int(lora["lora_alpha"]),
            lora_dropout=float(lora["lora_dropout"]),
            bias=lora.get("bias", "none"),
            task_type=lora.get("task_type", "CAUSAL_LM"),
            target_modules=list(lora["target_modules"]),
        )
        model = get_peft_model(model, lora_config)
    parameters = parameter_report(
        model, base_parameters, target_matches, lora_config
    )
    if config["method"] == "fft" and parameters["trainable_parameters"] != base_parameters:
        raise RuntimeError("FFT run did not make every base parameter trainable")
    logging.info(
        "Trainable parameters: %s / %s (%.4f%%)",
        parameters["trainable_parameters"],
        parameters["total_parameters"],
        parameters["trainable_parameter_percent"],
    )

    save_kwargs = {"save_strategy": config["save_strategy"]}
    if config["save_strategy"] == "steps":
        save_kwargs["save_steps"] = int(config["save_steps"])
    if config["save_total_limit"] is not None:
        save_kwargs["save_total_limit"] = int(config["save_total_limit"])

    trainer_args = SFTConfig(
        output_dir=str(directories["checkpoint"]),
        run_name=config["run_id"],
        num_train_epochs=float(config["epochs"]),
        max_steps=int(config["max_steps"]) if config["max_steps"] else -1,
        per_device_train_batch_size=int(config["micro_batch_size"]),
        per_device_eval_batch_size=int(config["eval_batch_size"]),
        gradient_accumulation_steps=int(config["gradient_accumulation_steps"]),
        learning_rate=float(config["learning_rate"]),
        warmup_steps=float(config["warmup_ratio"]),
        lr_scheduler_type=config["lr_scheduler_type"],
        max_grad_norm=float(config["max_grad_norm"]),
        weight_decay=float(config["weight_decay"]),
        optim=config["optimizer"],
        bf16=True,
        bf16_full_eval=True,
        use_cache=False,
        max_length=int(config["max_length"]),
        packing=False,
        assistant_only_loss=bool(config["assistant_only_loss"]),
        gradient_checkpointing=bool(config["gradient_checkpointing"]),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_strategy="steps",
        logging_steps=int(config["logging_steps"]),
        logging_first_step=True,
        eval_strategy="no",
        **save_kwargs,
        report_to=[],
        dataloader_num_workers=0,
        remove_unused_columns=False,
        disable_tqdm=True,
        seed=int(config["seed"]),
        data_seed=int(config["seed"]),
    )
    trainer = SFTTrainer(
        model=model,
        args=trainer_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        processing_class=tokenizer,
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline_eval, baseline_seconds = timed_call(trainer.evaluate)
    baseline_memory = memory_report()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    train_result, train_seconds = timed_call(trainer.train)
    training_memory = memory_report()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    final_eval, final_seconds = timed_call(trainer.evaluate)
    final_memory = memory_report()

    if config["save_final_model"]:
        if config["method"] == "fft":
            trainer.model.config.use_cache = True
            trainer.model.save_pretrained(directories["tuning"], safe_serialization=True)
            original_tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=False,
                use_fast=True,
                local_files_only=True,
            )
            original_tokenizer.save_pretrained(directories["tuning"])
        else:
            trainer.model.save_pretrained(directories["tuning"], safe_serialization=True)
    artifact = (
        artifact_report(directories["tuning"])
        if config["save_final_model"]
        else None
    )

    metrics = {
        "run_id": config["run_id"],
        "method": config["method"],
        "mode": "pilot" if config["train_samples"] is not None else "full",
        "started_at": started_at,
        "finished_at": utc_now(),
        "config_path": project_relative(config_path),
        "config": config,
        "command": [Path(sys.argv[0]).as_posix(), *sys.argv[1:]],
        "environment": environment_info(model_path),
        "parameters": parameters,
        "baseline_validation": baseline_eval,
        "final_validation": final_eval,
        "validation_loss_change": final_eval["eval_loss"] - baseline_eval["eval_loss"],
        "train_metrics": train_result.metrics,
        "log_history": trainer.state.log_history,
        "global_step": trainer.state.global_step,
        "epoch": trainer.state.epoch,
        "optimizer": optimizer_state_report(trainer.optimizer),
        "timing_seconds": {
            "baseline_validation": baseline_seconds,
            "training": train_seconds,
            "final_validation": final_seconds,
            "total": time.perf_counter() - run_started_perf,
        },
        "gpu_memory": {
            "baseline_validation": baseline_memory,
            "training": training_memory,
            "final_validation": final_memory,
        },
        "artifact": artifact,
        "notes": [
            "All methods update the same tokenizer, data subset, sequence limit and optimizer family.",
            "Validation loss is a pilot diagnostic, not an independent benchmark.",
        ],
    }
    write_json(directories["summary"] / "train_metrics.json", metrics)
    return metrics


def main():
    args = parse_args()
    config_path = project_path(args.config)
    config = load_config(config_path, args.override)
    validate_config(config)
    output_root = project_path(config["output_root"])
    directories = create_run_directories(output_root, config["run_id"])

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

    started_at = utc_now()
    status_path = directories["summary"] / "status.json"
    write_json(
        status_path,
        {"run_id": config["run_id"], "state": "running", "started_at": started_at},
    )
    try:
        metrics = run(config, config_path, directories, started_at)
        write_json(
            status_path,
            {
                "run_id": config["run_id"],
                "state": "succeeded",
                "started_at": started_at,
                "finished_at": utc_now(),
                "global_step": metrics["global_step"],
                "artifact": metrics["artifact"]["path"] if metrics["artifact"] else None,
            },
        )
    except Exception as error:
        logging.error("Training failed:\n%s", traceback.format_exc())
        write_json(
            status_path,
            {
                "run_id": config["run_id"],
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
