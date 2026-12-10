#!/usr/bin/env python
"""Run a controlled MiniCPM5-1B bottleneck-adapter SFT experiment.

The bottleneck modules are implemented with plain PyTorch in
[bottleneck_adapter.py](bottleneck_adapter.py); no third-party adapter library is used.
Data selection, chat template, optimizer family and report layout are reused from
[train_sft.py](train_sft.py) so adapter runs stay directly comparable with the FFT and
LoRA pilots.  Only the trainable module differs.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
import traceback
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_sft as base  # noqa: E402  (shared, method-agnostic helpers)
from bottleneck_adapter import (  # noqa: E402
    STRUCTURES,
    BottleneckAdapterConfig,
    adapter_activation_check,
    adapter_identity_check,
    activation_check,
    freeze_base_model,
    inject_adapters,
    parameter_statistics,
    save_adapter,
)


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


def validate_config(config):
    required = ["run_id", "method", "model", "train_data", "valid_data", "output_root"]
    missing = [key for key in required if not config.get(key)]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")
    if config["method"] != "adapter":
        raise ValueError("method must be 'adapter' for this entry point")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", str(config["run_id"])):
        raise ValueError(
            "run_id may contain only letters, numbers, dot, underscore and dash"
        )
    for key in [
        "max_length",
        "micro_batch_size",
        "eval_batch_size",
        "gradient_accumulation_steps",
    ]:
        if int(config[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    if float(config["epochs"]) <= 0 and not config.get("max_steps"):
        raise ValueError("epochs must be positive when max_steps is not set")
    if not 0 <= float(config["warmup_ratio"]) < 1:
        raise ValueError("warmup_ratio must be in [0, 1)")
    adapter = config.get("adapter")
    if not isinstance(adapter, dict):
        raise ValueError("Adapter runs require an adapter object")
    if adapter.get("structure", "houlsby") not in STRUCTURES:
        raise ValueError(f"adapter.structure must be one of {sorted(STRUCTURES)}")
    if adapter.get("bottleneck_dim") is None and int(
        adapter.get("reduction_factor", 16)
    ) <= 0:
        raise ValueError("adapter.reduction_factor must be positive")
    if config["save_strategy"] not in {"no", "steps", "epoch"}:
        raise ValueError("save_strategy must be 'no', 'steps' or 'epoch'")
    if config["save_strategy"] == "steps" and int(config["save_steps"]) <= 0:
        raise ValueError("save_steps must be positive when save_strategy is 'steps'")
    if config["save_total_limit"] is not None and int(config["save_total_limit"]) <= 0:
        raise ValueError("save_total_limit must be positive when set")


def run(config, config_path, directories, started_at):
    run_started_perf = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not support BF16")

    model_path = base.project_path(config["model"])
    train_path = base.project_path(config["train_data"])
    valid_path = base.project_path(config["valid_data"])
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
    tokenizer.chat_template = base.TRAIN_CHAT_TEMPLATE

    train_rows = base.load_jsonl(train_path)
    valid_rows = base.load_jsonl(valid_path)
    train_prompts = {row["messages"][0]["content"] for row in train_rows}
    train_dataset, train_report = base.select_rows(
        train_rows, tokenizer, int(config["max_length"]), config["train_samples"]
    )
    valid_dataset, valid_report = base.select_rows(
        valid_rows,
        tokenizer,
        int(config["max_length"]),
        config["valid_samples"],
        excluded_prompts=train_prompts,
    )

    base.write_json(
        directories["summary"] / "data_manifest.json",
        {
            "train": {
                "path": config["train_data"],
                "sha256": base.sha256_file(train_path),
                "rows": len(train_rows),
            },
            "validation": {
                "path": config["valid_data"],
                "sha256": base.sha256_file(valid_path),
                "rows": len(valid_rows),
                "shared_prompt_rows_removed": valid_report["shared_prompt_rows_skipped"],
            },
        },
    )
    base.write_json(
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
    base_parameters = sum(parameter.numel() for parameter in model.parameters())

    adapter_config = BottleneckAdapterConfig(
        **{
            key: value
            for key, value in config["adapter"].items()
            if key in BottleneckAdapterConfig.__dataclass_fields__
        }
    )
    if adapter_config.base_model_name_or_path is None:
        adapter_config.base_model_name_or_path = config["model"]
    adapter_config.validate()
    inserted = inject_adapters(model, adapter_config)
    freeze_base_model(model, adapter_config)
    model = model.to(device="cuda", dtype=torch.bfloat16)

    identity_check = adapter_identity_check(model)
    if not identity_check["is_exact_identity"]:
        raise RuntimeError("Adapter initialization is not an exact identity")
    parameters = parameter_statistics(model, base_parameters)
    parameters["inserted_modules"] = inserted
    if not parameters.get("matches_expected", False):
        raise RuntimeError(
            "Measured trainable parameters do not match the closed-form expectation"
        )
    logging.info(
        "Trainable parameters: %s / %s (%.4f%%)",
        parameters["trainable_parameters"],
        parameters["total_parameters"],
        parameters["trainable_parameter_percent"],
    )

    probe_ids = tokenizer(
        train_rows[0]["messages"][0]["content"], return_tensors="pt"
    ).input_ids.to("cuda")
    before_training = activation_check(model, probe_ids)

    if config["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()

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
    baseline_eval, baseline_seconds = base.timed_call(trainer.evaluate)
    baseline_memory = base.memory_report()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    train_result, train_seconds = base.timed_call(trainer.train)
    training_memory = base.memory_report()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    final_eval, final_seconds = base.timed_call(trainer.evaluate)
    final_memory = base.memory_report()

    after_training = activation_check(trainer.model, probe_ids)
    weight_norms = adapter_activation_check(trainer.model)
    if not weight_norms["all_up_proj_nonzero"]:
        raise RuntimeError("Adapter up projections are still zero after training")

    saved = None
    if config["save_final_model"]:
        saved = save_adapter(trainer.model, directories["tuning"])
    artifact = (
        base.artifact_report(directories["tuning"]) if config["save_final_model"] else None
    )

    metrics = {
        "run_id": config["run_id"],
        "method": config["method"],
        "mode": "pilot" if config["train_samples"] is not None else "full",
        "started_at": started_at,
        "finished_at": base.utc_now(),
        "config_path": base.project_relative(config_path),
        "config": config,
        "command": [Path(sys.argv[0]).as_posix(), *sys.argv[1:]],
        "environment": base.environment_info(model_path),
        "implementation": "PyTorch/Transformers native (bottleneck_adapter.py)",
        "parameters": parameters,
        "adapter_identity_before_training": identity_check,
        "activation_check_before_training": before_training,
        "activation_check_after_training": after_training,
        "adapter_weight_norms": weight_norms,
        "baseline_validation": baseline_eval,
        "final_validation": final_eval,
        "validation_loss_change": final_eval["eval_loss"] - baseline_eval["eval_loss"],
        "train_metrics": train_result.metrics,
        "log_history": trainer.state.log_history,
        "global_step": trainer.state.global_step,
        "epoch": trainer.state.epoch,
        "optimizer": base.optimizer_state_report(trainer.optimizer),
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
        "adapter_save": saved,
        "notes": [
            "Data subset, tokenizer, chat template, sequence limit and optimizer family match train_sft.py.",
            "Validation loss is a pilot diagnostic, not an independent benchmark.",
            "Adapters plus the selected RMSNorms are the only trainable parameters.",
        ],
    }
    base.write_json(directories["summary"] / "train_metrics.json", metrics)
    return metrics


def main():
    args = parse_args()
    config_path = base.project_path(args.config)
    config = base.load_config(config_path, args.override)
    validate_config(config)
    output_root = base.project_path(config["output_root"])
    directories = base.create_run_directories(output_root, config["run_id"])

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(directories["log"] / "train.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.handlers = [file_handler, stream_handler]

    started_at = base.utc_now()
    status_path = directories["summary"] / "status.json"
    base.write_json(
        status_path,
        {"run_id": config["run_id"], "state": "running", "started_at": started_at},
    )
    try:
        metrics = run(config, config_path, directories, started_at)
        base.write_json(
            status_path,
            {
                "run_id": config["run_id"],
                "state": "succeeded",
                "started_at": started_at,
                "finished_at": base.utc_now(),
                "global_step": metrics["global_step"],
                "artifact": metrics["artifact"]["path"] if metrics["artifact"] else None,
            },
        )
    except Exception as error:
        logging.error("Training failed:\n%s", traceback.format_exc())
        base.write_json(
            status_path,
            {
                "run_id": config["run_id"],
                "state": "failed",
                "started_at": started_at,
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise


if __name__ == "__main__":
    main()
