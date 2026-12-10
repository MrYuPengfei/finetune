#!/usr/bin/env python
"""Merge a LoRA adapter into its base model and save a standalone full-weight model.

The merge writes to a new directory and never touches the adapter or any existing
training artifact. A sampled set of target modules is recomputed independently
(`W_base + (alpha / r) * B @ A`) to verify the merge numerically.
"""

import argparse
import hashlib
import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import torch
from peft import PeftModel
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SAMPLED_MODULES = [
    "model.layers.0.self_attn.q_proj",
    "model.layers.0.mlp.down_proj",
    "model.layers.11.self_attn.k_proj",
    "model.layers.11.mlp.gate_proj",
    "model.layers.23.self_attn.o_proj",
    "model.layers.23.mlp.up_proj",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--base-model", default="data/model/MiniCPM5-1B")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--summary", default=None)
    parser.add_argument("--sample-count", type=int, default=len(SAMPLED_MODULES))
    return parser.parse_args()


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def project_relative(value):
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


def package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def artifact_report(directory):
    files = []
    for file_path in sorted(item for item in directory.rglob("*") if item.is_file()):
        files.append(
            {
                "path": project_relative(file_path),
                "size_bytes": file_path.stat().st_size,
                "sha256": sha256_file(file_path),
            }
        )
    return {
        "path": project_relative(directory),
        "file_count": len(files),
        "total_size_bytes": sum(item["size_bytes"] for item in files),
        "files": files,
    }


def load_adapter_tensors(adapter_path):
    weights_path = adapter_path / "adapter_model.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing adapter weights: {weights_path}")
    tensors = {}
    with safe_open(weights_path, framework="pt") as handle:
        for key in handle.keys():
            tensors[key] = handle.get_tensor(key)
    return tensors


def weight_map(directory):
    index_path = directory / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        return {key: directory / value for key, value in index["weight_map"].items()}
    single = directory / "model.safetensors"
    if not single.exists():
        raise FileNotFoundError(f"No safetensors weights found in {directory}")
    with safe_open(single, framework="pt") as handle:
        return {key: single for key in handle.keys()}


def compare_weight_files(base_dir, merged_dir):
    """Compare the saved merged weights against the base weights, tensor by tensor."""
    base_map = weight_map(base_dir)
    merged_map = weight_map(merged_dir)
    if set(base_map) != set(merged_map):
        raise ValueError("Base and merged weight files have different tensor names")
    changed = []
    max_abs_change = 0.0
    for key in sorted(base_map):
        with safe_open(base_map[key], framework="pt") as base_handle:
            base_tensor = base_handle.get_tensor(key)
        with safe_open(merged_map[key], framework="pt") as merged_handle:
            merged_tensor = merged_handle.get_tensor(key)
        if base_tensor.shape != merged_tensor.shape:
            raise ValueError(f"Shape mismatch for tensor {key}")
        if not torch.equal(base_tensor, merged_tensor):
            changed.append(key)
            max_abs_change = max(
                max_abs_change,
                float((merged_tensor.float() - base_tensor.float()).abs().max().item()),
            )
        del base_tensor, merged_tensor
    return {
        "compared_tensor_count": len(base_map),
        "changed_tensor_count": len(changed),
        "unchanged_tensor_count": len(base_map) - len(changed),
        "max_abs_change_vs_base": max_abs_change,
        "changed_tensor_names_sample": changed[:12],
    }


def main():
    args = parse_args()
    adapter_path = project_path(
        args.adapter or f"experiments/task_1/LoRA/tuning/{args.run_id}"
    )
    output_dir = project_path(
        args.output or f"experiments/task_1/LoRA/merged/{args.run_id}"
    )
    summary_path = project_path(
        args.summary
        or f"experiments/task_1/LoRA/summary/{args.run_id}/merge_report.json"
    )
    base_path = project_path(args.base_model)

    if not (base_path / "config.json").exists():
        raise FileNotFoundError(f"Incomplete base model directory: {base_path}")
    if (base_path / "gguf_conversion.json").exists():
        raise ValueError("The base model must not be a GGUF dequantization")
    if not (adapter_path / "adapter_config.json").exists():
        raise FileNotFoundError(f"Missing adapter config: {adapter_path}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing directory: {output_dir}")
    if summary_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {summary_path}")

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.handlers = [handler]

    adapter_config = json.loads(
        (adapter_path / "adapter_config.json").read_text(encoding="utf-8")
    )
    if adapter_config.get("peft_type") != "LORA":
        raise ValueError("Only LoRA adapters can be merged by this script")
    if adapter_config.get("use_dora") or adapter_config.get("use_rslora"):
        raise ValueError("DoRA and rsLoRA adapters are not supported by this script")
    rank = int(adapter_config["r"])
    alpha = int(adapter_config["lora_alpha"])
    scaling = alpha / rank

    started_at = utc_now()
    started = time.perf_counter()
    logging.info("Loading base model from %s", base_path)
    model = AutoModelForCausalLM.from_pretrained(
        base_path,
        trust_remote_code=False,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.eval()
    base_parameters = sum(parameter.numel() for parameter in model.parameters())
    base_state = model.state_dict()
    sampled = SAMPLED_MODULES[: max(1, min(args.sample_count, len(SAMPLED_MODULES)))]
    base_samples = {
        f"{module}.weight": base_state[f"{module}.weight"].detach().clone().float()
        for module in sampled
    }

    adapter_tensors = load_adapter_tensors(adapter_path)
    logging.info("Applying adapter %s (r=%d, alpha=%d)", adapter_path, rank, alpha)
    peft_model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    merged = peft_model.merge_and_unload()
    merged.eval()

    merged_state = merged.state_dict()
    if set(merged_state) != set(base_state):
        raise ValueError("Merged model tensor names differ from the base model")
    total_parameters = sum(parameter.numel() for parameter in merged.parameters())
    if total_parameters != base_parameters:
        raise ValueError("Merged parameter count differs from the base model")
    del base_state

    verification = []
    for module in sampled:
        weight_name = f"{module}.weight"
        lora_a = adapter_tensors.get(f"base_model.model.{module}.lora_A.weight")
        lora_b = adapter_tensors.get(f"base_model.model.{module}.lora_B.weight")
        if lora_a is None or lora_b is None:
            raise ValueError(f"Adapter tensors for {module} are missing")
        expected = base_samples[weight_name] + scaling * (
            lora_b.float() @ lora_a.float()
        )
        actual = merged_state[weight_name].detach().float()
        delta = float((actual - expected).abs().max().item())
        base_delta = float((actual - base_samples[weight_name]).abs().max().item())
        verification.append(
            {
                "module": module,
                "shape": list(actual.shape),
                "max_abs_delta_vs_recomputed": delta,
                "max_abs_delta_vs_base": base_delta,
                "lora_a_shape": list(lora_a.shape),
                "lora_b_shape": list(lora_b.shape),
            }
        )
        del expected, actual
    worst_recompute_delta = max(item["max_abs_delta_vs_recomputed"] for item in verification)

    dtypes = {str(parameter.dtype) for parameter in merged.parameters()}
    if dtypes != {"torch.bfloat16"}:
        raise TypeError(f"Merged model is not pure BF16: {dtypes}")
    if not all(torch.isfinite(parameter).all().item() for parameter in merged.parameters()):
        raise ValueError("Merged weights contain non-finite values")

    output_dir.mkdir(parents=True, exist_ok=True)
    merged.config.use_cache = True
    merged.save_pretrained(output_dir, safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(
        base_path, trust_remote_code=False, use_fast=True, local_files_only=True
    )
    tokenizer.save_pretrained(output_dir)
    artifact = artifact_report(output_dir)
    weight_comparison = compare_weight_files(base_path, output_dir)
    elapsed = time.perf_counter() - started

    report = {
        "run_id": args.run_id,
        "operation": "lora_merge",
        "started_at": started_at,
        "finished_at": utc_now(),
        "runtime_seconds": elapsed,
        "base_model": args.base_model,
        "base_model_origin": (
            json.loads((base_path / "origin_verification.json").read_text(encoding="utf-8"))
            if (base_path / "origin_verification.json").exists()
            else None
        ),
        "adapter": {
            "path": project_relative(adapter_path),
            "config": adapter_config,
            "rank": rank,
            "alpha": alpha,
            "scaling": scaling,
            "weights_sha256": sha256_file(adapter_path / "adapter_model.safetensors"),
            "weights_size_bytes": (adapter_path / "adapter_model.safetensors").stat().st_size,
            "tensor_count": len(adapter_tensors),
        },
        "merged_model": {
            "path": project_relative(output_dir),
            "base_parameters": base_parameters,
            "total_parameters": total_parameters,
            "parameter_dtypes": sorted(dtypes),
            "tensor_count": len(merged_state),
            "weight_file_comparison": weight_comparison,
        },
        "verification": {
            "method": "recompute W_base + (alpha / r) * B @ A in float32 and compare with merged weights",
            "sampled_modules": len(verification),
            "worst_max_abs_delta_vs_recomputed": worst_recompute_delta,
            "details": verification,
        },
        "artifact": artifact,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                name: package_version(name)
                for name in ["torch", "transformers", "peft", "safetensors"]
            },
            "merge_device": "cpu",
        },
        "notes": [
            "The adapter, the base model and every training artifact are left untouched.",
            "The merge runs in BF16 on CPU; the recomputed reference is float32, so a small delta is expected.",
        ],
    }
    write_json(summary_path, report)
    logging.info(
        "Merged model saved to %s (%d files, %d bytes); worst recompute delta %.3e; "
        "%d/%d tensors changed vs base",
        artifact["path"],
        artifact["file_count"],
        artifact["total_size_bytes"],
        worst_recompute_delta,
        weight_comparison["changed_tensor_count"],
        weight_comparison["compared_tensor_count"],
    )


if __name__ == "__main__":
    main()
