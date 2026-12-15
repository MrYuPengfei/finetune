#!/usr/bin/env python
"""Convert a local dense safetensors model into an unquantized GGUF file.

Only F16 and F32 outputs are produced: no quantization is applied. The script
writes llama.cpp's tensor names, applies llama.cpp's RoPE permutation to the
query/key projections, and embeds the tokenizer as GGUF metadata. The result is
verified by reading it back with transformers' GGUF reader. A source model
dequantized from GGUF is refused unless --allow-gguf-derived is passed.
"""

import argparse
import hashlib
import json
import logging
import platform
import re
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GgufConfig

import gguf
from gguf import GGMLQuantizationType, GGUFWriter, LlamaFileType, TokenType

PROJECT_ROOT = Path(__file__).resolve().parents[3]
LAYER_SUFFIXES = {
    "input_layernorm": "attn_norm",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "post_attention_layernorm": "ffn_norm",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}
TOKENIZER_SAMPLES = [
    "Janet's ducks lay 16 eggs per day. She eats three for breakfast and bakes four for muffins. "
    "She sells the remainder at $2 per egg. How much does she make daily?",
    "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total?",
    "小明每天读 12 页书，3 天一共读多少页？请给出计算过程。",
    "Solve 1234567 + 7654321 and explain the carry.",
    "def add(a, b):\n    return a + b\n\nprint(add(1, 2))",
    "The answer is 3.14159, not 2.71828 — check the rounding.",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", default=None, help="Merged model directory")
    parser.add_argument("--output", default=None, help="GGUF file path")
    parser.add_argument("--summary", default=None)
    parser.add_argument("--outtype", choices=["f16", "f32"], default="f16")
    parser.add_argument("--tokenizer-pre", default="llama3")
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument(
        "--allow-gguf-derived",
        action="store_true",
        help="Allow a source model that was dequantized from GGUF (the quantization error is irreversible)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing GGUF file and report (off by default)",
    )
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


def gguf_name(hf_name):
    if hf_name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if hf_name == "model.norm.weight":
        return "output_norm.weight"
    if hf_name == "lm_head.weight":
        return "output.weight"
    match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.weight", hf_name)
    if match:
        index, suffix = match.group(1), match.group(2)
        if suffix not in LAYER_SUFFIXES:
            raise ValueError(f"Unsupported layer tensor: {hf_name}")
        return f"blk.{index}.{LAYER_SUFFIXES[suffix]}.weight"
    raise ValueError(f"Unsupported tensor name: {hf_name}")


def permute(weights, n_head, n_head_kv):
    """llama.cpp's query/key permutation, mirrored by transformers' GGUF reader."""
    if n_head != n_head_kv:
        n_head = n_head_kv
    return weights.reshape(
        n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:]
    ).swapaxes(1, 2).reshape(weights.shape)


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


def build_tokenizer_metadata(tokenizer_json, vocab_size):
    model = tokenizer_json["model"]
    vocab = model["vocab"]
    added = {entry["id"]: entry for entry in tokenizer_json.get("added_tokens", [])}
    tokens = [None] * vocab_size
    types = [int(TokenType.NORMAL)] * vocab_size
    for token, index in vocab.items():
        if index >= vocab_size:
            raise ValueError(f"Vocabulary id {index} exceeds vocab_size {vocab_size}")
        tokens[index] = token
    for index, entry in added.items():
        if index >= vocab_size:
            raise ValueError(f"Added token id {index} exceeds vocab_size {vocab_size}")
        if tokens[index] is not None and tokens[index] != entry["content"]:
            raise ValueError(
                f"Token id {index} disagrees: {tokens[index]!r} vs {entry['content']!r}"
            )
        tokens[index] = entry["content"]
        types[index] = int(TokenType.CONTROL if entry["special"] else TokenType.USER_DEFINED)
    unknown = model.get("unk_token")
    if unknown in vocab:
        types[vocab[unknown]] = int(TokenType.UNKNOWN)
    missing = [index for index, token in enumerate(tokens) if token is None]
    if missing:
        raise ValueError(f"{len(missing)} vocabulary ids are undefined, e.g. {missing[:5]}")
    merges = [" ".join(merge) for merge in model.get("merges", [])]
    return tokens, types, merges


def verify_weights(gguf_path, model_dir, config):
    loaded = AutoModelForCausalLM.from_pretrained(
        str(gguf_path.parent),
        config=config,
        gguf_file=gguf_path.name,
        quantization_config=GgufConfig(dequantize=True),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    state = loaded.state_dict()
    source_map = weight_map(model_dir)
    if set(state) != set(source_map):
        raise ValueError(
            "Reloaded tensor names differ from the source model: "
            f"missing={sorted(set(source_map) - set(state))[:5]} "
            f"unexpected={sorted(set(state) - set(source_map))[:5]}"
        )
    max_abs_delta = 0.0
    exact = 0
    worst = None
    for name in sorted(source_map):
        with safe_open(source_map[name], framework="pt") as handle:
            reference = handle.get_tensor(name).float()
        reloaded = state[name].detach().float()
        if reference.shape != reloaded.shape:
            raise ValueError(f"Shape mismatch after reload for {name}")
        if torch.equal(reference, reloaded):
            exact += 1
        else:
            delta = float((reference - reloaded).abs().max().item())
            if delta > max_abs_delta:
                max_abs_delta = delta
                worst = name
        del reference, reloaded
    del loaded, state
    return {
        "tensor_count": len(source_map),
        "exactly_equal_tensor_count": exact,
        "max_abs_delta": max_abs_delta,
        "worst_tensor": worst,
    }


def verify_tokenizer(gguf_path, model_dir):
    from transformers.integrations.gguf.gguf_tokenizer_mapping import (
        convert_gguf_tokenizer,
        get_gguf_tokenizer,
    )

    architecture, tokenizer_dict, _ = get_gguf_tokenizer(str(gguf_path))
    backend, _ = convert_gguf_tokenizer(architecture, tokenizer_dict)
    original = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=False, use_fast=True, local_files_only=True
    )
    rows = []
    for text in TOKENIZER_SAMPLES:
        expected = original(text, add_special_tokens=False)["input_ids"]
        produced = backend.encode(text).ids
        rows.append(
            {
                "text": text[:60],
                "expected_ids": expected[:12],
                "produced_ids": produced[:12],
                "equal": expected == produced,
            }
        )
    with_special = original("hello", add_special_tokens=True)["input_ids"]
    return {
        "architecture": architecture,
        "tokenizer_type": tokenizer_dict.get("tokenizer_type"),
        "pre_tokenizer_type": tokenizer_dict.get("pre_tokenizer_type"),
        "token_count": len(tokenizer_dict.get("tokens", [])),
        "merge_count": len(tokenizer_dict.get("merges", [])),
        "samples": rows,
        "all_samples_equal": all(row["equal"] for row in rows),
        "adds_bos_with_special_tokens": bool(with_special and with_special[0] == 0),
    }


def main():
    args = parse_args()
    model_dir = project_path(
        args.model or f"experiments/task_1/LoRA/merged/{args.run_id}"
    )
    output_path = project_path(
        args.output
        or f"experiments/task_1/LoRA/gguf/{args.run_id}/{args.run_id}-{args.outtype.upper()}.gguf"
    )
    summary_path = project_path(
        args.summary
        or f"experiments/task_1/LoRA/summary/{args.run_id}/gguf_report.json"
    )
    gguf_derived_source = None
    gguf_conversion_path = model_dir / "gguf_conversion.json"
    if gguf_conversion_path.exists():
        if not args.allow_gguf_derived:
            raise ValueError(
                "Refusing to convert a GGUF-derived model; pass --allow-gguf-derived explicitly"
            )
        gguf_derived_source = json.loads(gguf_conversion_path.read_text(encoding="utf-8"))
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(f"Incomplete model directory: {model_dir}")
    if output_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite existing file: {output_path}")
    if summary_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite existing report: {summary_path}")

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.handlers = [handler]

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "llama":
        raise ValueError(f"Only llama architectures are supported, got {config.get('model_type')}")
    if config.get("quantization_config"):
        raise ValueError("The source model must not be quantized")
    vocab_size = int(config["vocab_size"])
    n_head = int(config["num_attention_heads"])
    n_head_kv = int(config.get("num_key_value_heads", n_head))
    head_dim = int(config.get("head_dim") or config["hidden_size"] // n_head)
    rope_parameters = config.get("rope_parameters") or {}
    rope_theta = float(config.get("rope_theta", rope_parameters.get("rope_theta", 10000.0)))
    rope_scaling = config.get("rope_scaling")
    if rope_scaling is None and rope_parameters.get("rope_type") not in (None, "default"):
        rope_scaling = rope_parameters

    tokenizer_json = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tokenizer_config = json.loads(
        (model_dir / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    tokens, token_types, merges = build_tokenizer_metadata(tokenizer_json, vocab_size)
    chat_template_path = model_dir / "chat_template.jinja"
    chat_template = (
        chat_template_path.read_text(encoding="utf-8")
        if chat_template_path.exists()
        else tokenizer_config.get("chat_template")
    )

    probe_tokenizer = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=False, use_fast=True, local_files_only=True
    )
    probe_ids = probe_tokenizer("hello", add_special_tokens=True)["input_ids"]
    eos_candidates = (
        config["eos_token_id"]
        if isinstance(config.get("eos_token_id"), list)
        else [config.get("eos_token_id")]
    )
    adds_bos = bool(probe_ids and probe_ids[0] == int(config.get("bos_token_id", 0)))
    adds_eos = bool(probe_ids and probe_ids[-1] in eos_candidates)

    target_dtype = np.float16 if args.outtype == "f16" else np.float32
    target_ggml = (
        GGMLQuantizationType.F16 if args.outtype == "f16" else GGMLQuantizationType.F32
    )
    file_type = (
        LlamaFileType.MOSTLY_F16 if args.outtype == "f16" else LlamaFileType.ALL_F32
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()
    started = time.perf_counter()
    writer = GGUFWriter(path=None, arch="llama", use_temp_file=True)
    writer.add_name(args.run_id)
    writer.add_context_length(int(config["max_position_embeddings"]))
    writer.add_embedding_length(int(config["hidden_size"]))
    writer.add_block_count(int(config["num_hidden_layers"]))
    writer.add_feed_forward_length(int(config["intermediate_size"]))
    writer.add_head_count(n_head)
    writer.add_head_count_kv(n_head_kv)
    writer.add_layer_norm_rms_eps(float(config["rms_norm_eps"]))
    # head_dim 可能不等于 embedding_length / head_count（本模型为 128 vs 96）。
    # llama.cpp 对 llama 架构强制要求 rope.dimension_count == attention.key_length，
    # 而 key_length 默认按 embedding_length / head_count 推导，因此必须显式写出。
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)
    writer.add_rope_dimension_count(head_dim)
    writer.add_rope_freq_base(rope_theta)
    if rope_scaling:
        writer.add_rope_scaling_type(rope_scaling.get("rope_type") or rope_scaling.get("type", "linear"))
        factor = rope_scaling.get("factor")
        if factor is not None:
            writer.add_rope_scaling_factor(float(factor))
    writer.add_vocab_size(vocab_size)
    writer.add_file_type(file_type)

    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre(args.tokenizer_pre)
    writer.add_token_list(tokens)
    writer.add_token_types(token_types)
    writer.add_token_merges(merges)
    bos_token_id = int(config.get("bos_token_id", 0))
    eos_ids = config.get("eos_token_id")
    eos_token_id = int(eos_ids[0]) if isinstance(eos_ids, list) else int(eos_ids)
    writer.add_bos_token_id(bos_token_id)
    writer.add_eos_token_id(eos_token_id)
    if isinstance(eos_ids, list) and len(eos_ids) > 1:
        writer.add_eot_token_id(int(eos_ids[1]))
    if config.get("pad_token_id") is not None:
        writer.add_pad_token_id(int(config["pad_token_id"]))
    unknown = tokenizer_json["model"].get("unk_token")
    if unknown in tokenizer_json["model"]["vocab"]:
        writer.add_unk_token_id(int(tokenizer_json["model"]["vocab"][unknown]))
    writer.add_add_bos_token(adds_bos)
    writer.add_add_eos_token(adds_eos)
    writer.add_add_space_prefix(False)
    if chat_template:
        writer.add_chat_template(chat_template)

    source_map = weight_map(model_dir)
    stats = {
        "tensor_count": 0,
        "f32_tensor_count": 0,
        "element_count": 0,
        "max_abs_source": 0.0,
        "overflow_to_inf_count": 0,
        "underflow_to_zero_count": 0,
        "value_changed_count": 0,
    }
    permuted = []
    for hf_key in sorted(source_map):
        with safe_open(source_map[hf_key], framework="pt") as handle:
            tensor = handle.get_tensor(hf_key)
        array = tensor.detach().cpu().to(torch.float32).numpy()
        name = gguf_name(hf_key)
        if name.endswith("attn_q.weight"):
            array = permute(array, n_head, n_head)
            permuted.append(name)
        elif name.endswith("attn_k.weight"):
            array = permute(array, n_head, n_head_kv)
            permuted.append(name)
        # llama.cpp 的 MOSTLY_F16 约定是「仅 2D 张量转 F16，1D 张量（norm 权重等）保持 F32」。
        # 若把 norm 权重也写成 F16，CPU 后端的 ggml_mul(x:f32, norm:f16) 会报
        # "unsupported types: dst: f32, src0: f32, src1: f16"。
        if array.ndim == 1:
            converted = array.astype(np.float32)
            raw_dtype = GGMLQuantizationType.F32
            stats["f32_tensor_count"] += 1
        else:
            converted = array.astype(target_dtype)
            raw_dtype = target_ggml
        stats["tensor_count"] += 1
        stats["element_count"] += int(array.size)
        stats["max_abs_source"] = max(stats["max_abs_source"], float(np.abs(array).max()))
        if not np.isfinite(converted).all():
            stats["overflow_to_inf_count"] += int((~np.isfinite(converted)).sum())
        stats["underflow_to_zero_count"] += int(
            np.count_nonzero((array != 0) & (converted == 0))
        )
        stats["value_changed_count"] += int(
            np.count_nonzero(converted.astype(np.float32) != array)
        )
        writer.add_tensor(name, np.ascontiguousarray(converted), raw_dtype=raw_dtype)
        del tensor, array, converted

    try:
        writer.write_header_to_file(path=output_path)
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    except Exception:
        if output_path.exists():
            output_path.unlink()
        raise
    elapsed = time.perf_counter() - started
    logging.info("Wrote %s (%d bytes) in %.1fs", output_path, output_path.stat().st_size, elapsed)

    verification = None
    if not args.skip_verify:
        logging.info("Verifying the GGUF file by reading it back")
        weights_check = verify_weights(output_path, model_dir, AutoConfig.from_pretrained(model_dir, local_files_only=True))
        tokenizer_check = verify_tokenizer(output_path, model_dir)
        verification = {"weights": weights_check, "tokenizer": tokenizer_check}

    report = {
        "run_id": args.run_id,
        "operation": "safetensors_to_gguf",
        "started_at": started_at,
        "finished_at": utc_now(),
        "runtime_seconds": elapsed,
        "source_model": project_relative(model_dir),
        "gguf_derived_source": gguf_derived_source,
        "output": {
            "path": project_relative(output_path),
            "size_bytes": output_path.stat().st_size,
            "sha256": sha256_file(output_path),
            "outtype": args.outtype,
            "quantized": False,
        },
        "architecture": {
            "general.architecture": "llama",
            "context_length": int(config["max_position_embeddings"]),
            "embedding_length": int(config["hidden_size"]),
            "block_count": int(config["num_hidden_layers"]),
            "feed_forward_length": int(config["intermediate_size"]),
            "head_count": n_head,
            "head_count_kv": n_head_kv,
            "key_length": head_dim,
            "value_length": head_dim,
            "rope_dimension_count": head_dim,
            "rope_freq_base": rope_theta,
            "vocab_size": vocab_size,
            "tie_word_embeddings": bool(config.get("tie_word_embeddings", False)),
        },
        "tokenizer": {
            "model": "gpt2",
            "pre": args.tokenizer_pre,
            "token_count": len(tokens),
            "merge_count": len(merges),
            "control_token_count": sum(1 for value in token_types if value == int(TokenType.CONTROL)),
            "user_defined_token_count": sum(
                1 for value in token_types if value == int(TokenType.USER_DEFINED)
            ),
            "chat_template_embedded": bool(chat_template),
            "adds_bos_token": adds_bos,
            "adds_eos_token": adds_eos,
        },
        "tensors": {
            "count": stats["tensor_count"],
            "element_count": stats["element_count"],
            "permuted_q_k_tensors": len(permuted),
            "conversion": stats,
        },
        "verification": verification,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                name: package_version(name)
                for name in ["torch", "transformers", "safetensors", "gguf", "numpy"]
            },
        },
        "notes": [
            "No quantization is applied: weights are stored as F16 (or F32 with --outtype f32).",
            "Query and key projections carry llama.cpp's RoPE permutation, mirrored by transformers' GGUF reader.",
            "Runtime validation with llama.cpp is a separate step handled by verify_gguf_llamacpp.py.",
        ]
        + (
            [
                "The source model was dequantized from GGUF; the original quantization error "
                "is irreversible and this output does not restore the original quantized GGUF."
            ]
            if gguf_derived_source
            else []
        ),
    }
    write_json(summary_path, report)
    logging.info("Report written to %s", project_relative(summary_path))


if __name__ == "__main__":
    main()
