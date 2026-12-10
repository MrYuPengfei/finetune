#!/usr/bin/env python
"""Convert a local GGUF checkpoint to a dense BF16 safetensors checkpoint."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from gguf import GGUFReader
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, GgufConfig

PROJECT_ROOT = Path(__file__).resolve().parents[3]
WEIGHTS_NAME = "model-00000-of-00001.safetensors"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", required=True, help="Project-relative GGUF file path")
    parser.add_argument("--output", default="data/model/MiniCPM5-1B")
    return parser.parse_args()


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    args = parse_args()
    gguf_path = project_path(args.gguf)
    output_dir = project_path(args.output)
    config_path = output_dir / "config.json"
    index_path = output_dir / "model.safetensors.index.json"
    weights_path = output_dir / WEIGHTS_NAME
    if not gguf_path.is_file():
        raise FileNotFoundError(f"GGUF file does not exist: {args.gguf}")
    if not config_path.is_file() or not index_path.is_file():
        raise FileNotFoundError("The output directory needs the official config and weight index")
    if weights_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing weights: {args.output}/{WEIGHTS_NAME}")

    reader = GGUFReader(str(gguf_path))
    architecture = reader.get_field("general.architecture").contents()
    file_type = reader.get_field("general.file_type").contents()
    if architecture != "llama":
        raise ValueError(f"Expected llama architecture, found {architecture}")

    config = AutoConfig.from_pretrained(output_dir, local_files_only=True)
    if config.model_type != architecture:
        raise ValueError(f"Config/GGUF architecture mismatch: {config.model_type} vs {architecture}")
    model = AutoModelForCausalLM.from_pretrained(
        str(gguf_path.parent),
        config=config,
        gguf_file=str(gguf_path),
        quantization_config=GgufConfig(dequantize=True),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )

    index = json.loads(index_path.read_text(encoding="utf-8"))
    expected_keys = set(index["weight_map"])
    state_dict = model.state_dict()
    missing = sorted(expected_keys - set(state_dict))
    unexpected = sorted(set(state_dict) - expected_keys)
    if missing or unexpected:
        raise ValueError(f"Tensor mismatch: missing={missing}, unexpected={unexpected}")

    # GGUF-loaded models are marked non-serializable even after full dequantization.
    tensors = {
        name: tensor.detach().cpu().to(torch.bfloat16).contiguous()
        for name, tensor in state_dict.items()
    }
    if any(tensor.dtype != torch.bfloat16 for tensor in tensors.values()):
        raise TypeError("Not all converted tensors are BF16")
    tensor_size = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
    if tensor_size != index["metadata"]["total_size"]:
        raise ValueError(
            f"Converted tensor size {tensor_size} differs from index size "
            f"{index['metadata']['total_size']}"
        )
    temporary_path = output_dir / f"{WEIGHTS_NAME}.incomplete"
    save_file(tensors, str(temporary_path), metadata={"format": "pt"})
    temporary_path.replace(weights_path)

    manifest = {
        "source_gguf": args.gguf,
        "source_sha256": sha256_file(gguf_path),
        "source_architecture": architecture,
        "source_gguf_file_type": file_type,
        "source_tensor_count": len(reader.tensors),
        "conversion": "full dequantization to dense BF16; quantization error is not reversible",
        "output": args.output,
        "weights": WEIGHTS_NAME,
        "weights_sha256": sha256_file(weights_path),
        "weights_size_bytes": weights_path.stat().st_size,
        "converted_at": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "gguf_conversion.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
