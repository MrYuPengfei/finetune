#!/usr/bin/env python
"""Export a standard Llama model from a native bottleneck-adapter checkpoint.

A Houlsby adapter is a nonlinear forward-hook module; llama.cpp/GGUF cannot
execute it. This script therefore saves only the frozen transformer backbone,
including RMSNorm tensors updated during training, and uses the original base
tokenizer/chat template. The result is a valid GGUF source model, but it is not
equivalent to the full adapter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory")
    parser.add_argument("--base-model", default="data/model/MiniCPM5-1B")
    parser.add_argument("--output", default=None)
    parser.add_argument("--summary", default=None)
    return parser.parse_args()


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def project_relative(path):
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, OSError):
        return str(path)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_names(directory):
    index = directory / "model.safetensors.index.json"
    if index.exists():
        payload = json.loads(index.read_text(encoding="utf-8"))
        return sorted(payload["weight_map"])
    single = directory / "model.safetensors"
    if not single.exists():
        raise FileNotFoundError(f"No safetensors weights in {directory}")
    with safe_open(str(single), framework="pt") as handle:
        return sorted(handle.keys())


def changed_tensors(base_dir, export_dir):
    base_names = tensor_names(base_dir)
    export_names = tensor_names(export_dir)
    if base_names != export_names:
        raise ValueError(
            "Exported tensor names differ from base: "
            f"missing={sorted(set(base_names) - set(export_names))[:5]} "
            f"extra={sorted(set(export_names) - set(base_names))[:5]}"
        )
    mappings = {}
    changed = []
    max_delta = 0.0
    for label, directory in (("base", base_dir), ("export", export_dir)):
        index = directory / "model.safetensors.index.json"
        if index.exists():
            mappings[label] = {
                key: directory / value
                for key, value in json.loads(index.read_text(encoding="utf-8"))["weight_map"].items()
            }
        else:
            single = directory / "model.safetensors"
            with safe_open(str(single), framework="pt") as handle:
                mappings[label] = {key: single for key in handle.keys()}
    for name in base_names:
        base_file = mappings["base"][name]
        export_file = mappings["export"][name]
        with safe_open(str(base_file), framework="pt") as handle:
            base = handle.get_tensor(name).float()
        with safe_open(str(export_file), framework="pt") as handle:
            exported = handle.get_tensor(name).float()
        if not torch.equal(base, exported):
            changed.append(name)
            max_delta = max(max_delta, float((base - exported).abs().max()))
        del base, exported
    return {
        "compared_tensor_count": len(base_names),
        "changed_tensor_count": len(changed),
        "unchanged_tensor_count": len(base_names) - len(changed),
        "max_abs_change_vs_base": max_delta,
        "changed_tensor_names": changed,
    }


def main():
    args = parse_args()
    checkpoint = project_path(args.checkpoint)
    base_path = project_path(args.base_model)
    output = project_path(
        args.output or f"experiments/task_1/Adapter/merged/{args.run_id}-backbone"
    )
    summary = project_path(
        args.summary
        or f"experiments/task_1/Adapter/summary/{args.run_id}/backbone_export_report.json"
    )
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if not (base_path / "config.json").exists():
        raise FileNotFoundError(f"Base model not found: {base_path}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")
    if summary.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {summary}")
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "llama":
        raise ValueError(f"Only llama models are supported, got {config.get('model_type')}")

    checkpoint_names = tensor_names(checkpoint)
    adapter_tensor_count = sum("adapter_" in name for name in checkpoint_names)
    print(f"Loading checkpoint: {checkpoint}")
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        trust_remote_code=False,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    leaked = [name for name, _ in model.named_parameters() if "adapter_" in name]
    if leaked:
        raise RuntimeError(f"Unexpected adapter parameters in backbone export: {leaked[:5]}")
    model.config.use_cache = True
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    del model

    tokenizer = AutoTokenizer.from_pretrained(
        base_path, trust_remote_code=False, use_fast=True, local_files_only=True
    )
    tokenizer.save_pretrained(output)

    weight_file = output / "model.safetensors"
    report = {
        "run_id": args.run_id,
        "operation": "native_adapter_checkpoint_to_backbone",
        "source_checkpoint": project_relative(checkpoint),
        "tokenizer_source": project_relative(base_path),
        "output": project_relative(output),
        "weight_file": project_relative(weight_file),
        "weight_sha256": sha256_file(weight_file),
        "weight_size_bytes": weight_file.stat().st_size,
        "checkpoint_tensor_count": len(checkpoint_names),
        "checkpoint_adapter_tensor_count": adapter_tensor_count,
        "exported_tensor_count": len(tensor_names(output)),
        "exported_adapter_tensor_count": 0,
        "backbone_vs_base": changed_tensors(base_path, output),
        "notes": [
            "Adapter projection tensors are intentionally omitted: GGUF/llama.cpp has no nonlinear forward-hook support.",
            "RMSNorm tensors trained together with the adapter are retained.",
            "Tokenizer and chat template come from the original base model, not the training-time template in the checkpoint.",
        ],
    }
    write_json(summary, report)
    print(json.dumps({
        "output": report["output"],
        "exported_tensor_count": report["exported_tensor_count"],
        "adapter_tensors_omitted": adapter_tensor_count,
        "changed_vs_base": report["backbone_vs_base"]["changed_tensor_count"],
        "report": project_relative(summary),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
