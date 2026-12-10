#!/usr/bin/env python
"""Evaluate the base model, a full-parameter model, a LoRA adapter, or a native bottleneck adapter.

The prompt template, decoding budget and answer extraction are identical to
evaluate_math.py, so results are comparable with the earlier full LoRA run.
"""

import argparse
import hashlib
import json
import logging
import platform
import re
import sys
import time
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from importlib import metadata
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROMPT_TEMPLATE = """Solve the following math problem efficiently and clearly. The last line of your response should be of the following format: 'Therefore, the final answer is: $\\boxed{{ANSWER}}$. I hope it is correct' (without quotes) where ANSWER is just the final number or expression that solves the problem. Think step by step before answering.

{question}"""
NUMBER_PATTERN = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
ANSWER_PATTERNS = [
    re.compile(r"####\s*([^\n]+)", re.IGNORECASE),
    re.compile(r"\\boxed\{\s*([^{}]+?)\s*\}", re.IGNORECASE),
    re.compile(r"最终答案\s*[：:]\s*([^\n]+)", re.IGNORECASE),
    re.compile(r"final answer is\s*[：:]?\s*([^\n]+)", re.IGNORECASE),
]
TUNED_LABELS = ("fft", "lora", "qlora", "merged", "adapter")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--method",
        choices=["base", "fft", "lora", "qlora", "merged", "adapter"],
        required=True,
    )
    parser.add_argument("--base-model", default="data/model/MiniCPM5-1B")
    parser.add_argument(
        "--tuned-model",
        default=None,
        help="Full-weight model directory (required for --method fft and --method merged)",
    )
    parser.add_argument(
        "--adapter",
        default=None,
        help="Adapter directory (required for --method lora, qlora and adapter)",
    )
    parser.add_argument(
        "--test-data",
        default="data/raw/math/gsm8k/main/test-00000-of-00001.parquet",
    )
    parser.add_argument("--output-root", default="experiments/task_1/Evaluation")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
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


def normalize_number(value):
    if value is None:
        return None
    text = str(value).strip().replace(",", "").replace("$", "")
    text = text.replace("\\left", "").replace("\\right", "")
    fraction_match = re.fullmatch(
        r"\\[dt]?frac\{\s*([+-]?\d+)\s*\}\{\s*([+-]?\d+)\s*\}", text
    )
    if fraction_match:
        try:
            fraction = Fraction(int(fraction_match.group(1)), int(fraction_match.group(2)))
            return Decimal(fraction.numerator) / Decimal(fraction.denominator)
        except (ZeroDivisionError, InvalidOperation):
            return None
    match = NUMBER_PATTERN.search(text)
    if not match:
        return None
    try:
        return Decimal(match.group()).normalize()
    except InvalidOperation:
        return None


def decimal_text(value):
    return None if value is None else format(value, "f")


def extract_answer(text, allow_last_number=True):
    for pattern in ANSWER_PATTERNS:
        matches = list(pattern.finditer(text))
        if matches:
            candidate = matches[-1].group(1).strip()
            return candidate, normalize_number(candidate), True
    if allow_last_number:
        stripped = text.strip().replace("$", "").strip()
        if re.fullmatch(r"\\[dt]?frac\{[+-]?\d+\}\{[+-]?\d+\}", stripped.replace(" ", "")):
            return stripped, normalize_number(stripped), False
        matches = list(NUMBER_PATTERN.finditer(text.replace(",", "")))
        if matches:
            candidate = matches[-1].group()
            return candidate, normalize_number(candidate), False
    return None, None, False


def summarize(predictions):
    count = len(predictions)
    correct = sum(bool(row["correct"]) for row in predictions)
    parse_failures = sum(row["predicted_normalized"] is None for row in predictions)
    truncated = sum(bool(row["truncated"]) for row in predictions)
    formatted = sum(bool(row["answer_marker_found"]) for row in predictions)
    generated = [row["generated_tokens"] for row in predictions]
    return {
        "sample_count": count,
        "correct": correct,
        "accuracy": correct / count if count else None,
        "parse_failures": parse_failures,
        "parse_failure_rate": parse_failures / count if count else None,
        "truncated": truncated,
        "truncation_rate": truncated / count if count else None,
        "answer_marker_found": formatted,
        "format_compliance_rate": formatted / count if count else None,
        "mean_generated_tokens": sum(generated) / count if count else None,
        "max_generated_tokens": max(generated) if generated else None,
    }


def open_weight_map(directory):
    index_path = directory / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        return {key: directory / value for key, value in index["weight_map"].items()}
    single = directory / "model.safetensors"
    if not single.exists():
        raise FileNotFoundError(f"No safetensors weights found in {directory}")
    with safe_open(single, framework="pt") as handle:
        return {key: single for key in handle.keys()}


def compare_weights(base_dir, tuned_dir, limit=24):
    """Prove the tuned weights differ from the base weights without loading both models."""
    base_map = open_weight_map(base_dir)
    tuned_map = open_weight_map(tuned_dir)
    common = sorted(set(base_map) & set(tuned_map))
    if not common:
        raise ValueError("Base and tuned models share no tensor names")
    step = max(1, len(common) // limit)
    selected = common[::step][:limit]
    details = []
    changed = 0
    max_delta = 0.0
    for key in selected:
        with safe_open(base_map[key], framework="pt") as base_handle:
            base_tensor = base_handle.get_tensor(key).float()
        with safe_open(tuned_map[key], framework="pt") as tuned_handle:
            tuned_tensor = tuned_handle.get_tensor(key).float()
        if base_tensor.shape != tuned_tensor.shape:
            raise ValueError(f"Shape mismatch for tensor {key}")
        delta = float((base_tensor - tuned_tensor).abs().max().item())
        finite = bool(torch.isfinite(tuned_tensor).all().item())
        changed += int(delta > 0)
        max_delta = max(max_delta, delta)
        details.append(
            {
                "tensor": key,
                "shape": list(base_tensor.shape),
                "max_abs_delta": delta,
                "tuned_all_finite": finite,
            }
        )
        del base_tensor, tuned_tensor
    return {
        "base_weight_files": sorted({project_relative(path) for path in base_map.values()}),
        "tuned_weight_files": sorted({project_relative(path) for path in tuned_map.values()}),
        "base_tensor_count": len(base_map),
        "tuned_tensor_count": len(tuned_map),
        "common_tensor_count": len(common),
        "compared_tensor_count": len(selected),
        "compared_tensors_changed": changed,
        "max_abs_delta": max_delta,
        "details": details,
    }


def validate_tuned_model(tuned_dir, base_dir):
    if (tuned_dir / "gguf_conversion.json").exists():
        raise ValueError("GGUF-converted models are not allowed; use original unquantized weights")
    config_path = tuned_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json in {tuned_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("quantization_config"):
        raise ValueError("The tuned model must not be quantized")
    weights = sorted(tuned_dir.glob("*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"No safetensors weights in {tuned_dir}")
    report = {
        "tuned_model_path": project_relative(tuned_dir),
        "config_architecture": config.get("architectures"),
        "quantization_config": config.get("quantization_config"),
        "weight_files": [
            {
                "path": project_relative(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in weights
        ],
        "total_weight_bytes": sum(path.stat().st_size for path in weights),
    }
    report["weight_difference"] = compare_weights(base_dir, tuned_dir)
    if report["weight_difference"]["compared_tensors_changed"] == 0:
        raise ValueError("The tuned model is identical to the base model")
    return report


def validate_adapter(adapter_path):
    config_path = adapter_path / "adapter_config.json"
    weights_path = adapter_path / "adapter_model.safetensors"
    if not config_path.exists() or not weights_path.exists():
        raise FileNotFoundError("Adapter config or safetensors file is missing")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA":
        raise ValueError(f"Expected a LORA adapter, got {config.get('peft_type')}")
    if int(config.get("r", 0)) <= 0:
        raise ValueError("LoRA adapter has no positive rank")
    tensors = load_file(weights_path, device="cpu")
    finite = all(torch.isfinite(tensor).all().item() for tensor in tensors.values())
    nonzero = any(torch.count_nonzero(tensor).item() > 0 for tensor in tensors.values())
    if not finite or not nonzero:
        raise ValueError("Adapter tensors are non-finite or entirely zero")
    report = {
        "adapter_path": project_relative(adapter_path),
        "adapter_config": config,
        "adapter_sha256": sha256_file(weights_path),
        "adapter_size_bytes": weights_path.stat().st_size,
        "tensor_count": len(tensors),
        "all_tensors_finite": finite,
        "has_nonzero_values": nonzero,
    }
    del tensors
    return report


def validate_bottleneck_adapter(adapter_path):
    """Validate a native PyTorch bottleneck adapter saved by bottleneck_adapter.py."""
    config_path = adapter_path / "adapter_config.json"
    weights_path = adapter_path / "adapter_model.safetensors"
    if not config_path.exists() or not weights_path.exists():
        raise FileNotFoundError("Adapter config or safetensors file is missing")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("format") != "bottleneck-adapter-pytorch-v1":
        raise ValueError(f"Unsupported adapter format: {payload.get('format')}")
    if payload.get("structure") not in {"houlsby", "pfeiffer"}:
        raise ValueError(f"Unknown adapter structure: {payload.get('structure')}")
    if payload.get("bottleneck_dim") is None and int(
        payload.get("reduction_factor", 0)
    ) <= 0:
        raise ValueError("Bottleneck adapter has no positive bottleneck dimension")
    tensors = load_file(str(weights_path), device="cpu")
    finite = all(torch.isfinite(tensor).all().item() for tensor in tensors.values())
    nonzero_up = any(
        torch.count_nonzero(tensor).item() > 0
        for name, tensor in tensors.items()
        if "up_proj.weight" in name
    )
    if not finite or not nonzero_up:
        raise ValueError("Adapter tensors are non-finite or up projections are zero")
    element_count = sum(int(tensor.numel()) for tensor in tensors.values())
    report = {
        "adapter_path": project_relative(adapter_path),
        "adapter_config": payload,
        "adapter_sha256": sha256_file(weights_path),
        "adapter_size_bytes": weights_path.stat().st_size,
        "tensor_count": len(tensors),
        "element_count": element_count,
        "all_tensors_finite": finite,
        "has_nonzero_up_projections": nonzero_up,
    }
    del tensors
    return report


def load_predictions(path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def paired_report(base_rows, tuned_rows):
    base_by_id = {row["sample_id"]: row for row in base_rows}
    tuned_by_id = {row["sample_id"]: row for row in tuned_rows}
    common = sorted(base_by_id.keys() & tuned_by_id.keys())
    if not common:
        raise ValueError("Base and tuned predictions have no common sample IDs")
    for sample_id in common:
        if base_by_id[sample_id]["question"] != tuned_by_id[sample_id]["question"]:
            raise ValueError(f"Prompt mismatch at sample {sample_id}")
    base_metrics = summarize([base_by_id[index] for index in common])
    tuned_metrics = summarize([tuned_by_id[index] for index in common])
    gained = sum(
        (not base_by_id[index]["correct"]) and tuned_by_id[index]["correct"]
        for index in common
    )
    lost = sum(
        base_by_id[index]["correct"] and (not tuned_by_id[index]["correct"])
        for index in common
    )
    return {
        "paired_samples": len(common),
        "base": base_metrics,
        "tuned": tuned_metrics,
        "accuracy_absolute_change": tuned_metrics["accuracy"] - base_metrics["accuracy"],
        "base_wrong_tuned_correct": gained,
        "base_correct_tuned_wrong": lost,
        "net_correct_change": gained - lost,
    }


def write_comparison(summary_dir, test_dir, args):
    base_rows = load_predictions(test_dir / "base_predictions.jsonl")
    if base_rows is None:
        return
    comparison = {
        "run_id": args.run_id,
        "evaluation_scope": "full" if args.max_samples is None else "subset-first-n",
        "max_samples": args.max_samples,
        "max_new_tokens": args.max_new_tokens,
        "decoding": {"do_sample": False, "num_beams": 1},
        "prompt_template": PROMPT_TEMPLATE,
        "base": summarize(base_rows),
        "paired": {},
    }
    found = False
    for label in TUNED_LABELS:
        tuned_rows = load_predictions(test_dir / f"{label}_predictions.jsonl")
        if tuned_rows is None:
            continue
        found = True
        comparison["paired"][label] = paired_report(base_rows, tuned_rows)
    if found:
        write_json(summary_dir / "comparison.json", comparison)
        logging.info("Wrote paired comparison to %s", summary_dir / "comparison.json")


def main():
    args = parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.run_id):
        raise ValueError("--run-id contains unsupported characters")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be positive")
    if args.method in {"fft", "merged"} and not args.tuned_model:
        raise ValueError(f"--method {args.method} requires --tuned-model")
    if args.method in {"lora", "qlora", "adapter"} and not args.adapter:
        raise ValueError(f"--method {args.method} requires --adapter")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for evaluation")

    base_path = project_path(args.base_model)
    if (base_path / "gguf_conversion.json").exists():
        raise ValueError("GGUF-converted models are not allowed; use original unquantized weights")
    test_path = project_path(args.test_data)
    output_root = project_path(args.output_root)
    test_dir = output_root / "test" / args.run_id
    summary_dir = output_root / "summary" / args.run_id
    predictions_path = test_dir / f"{args.method}_predictions.jsonl"
    if predictions_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{project_relative(predictions_path)} already exists; pass --overwrite to replace it"
        )
    test_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(test_dir / f"eval_{args.method}.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.handlers = [file_handler, stream_handler]

    frame = pd.read_parquet(test_path, columns=["question", "answer"])
    if args.max_samples is not None:
        frame = frame.iloc[: args.max_samples]
    if frame.empty:
        raise ValueError("No evaluation samples were loaded")

    reload_report = None
    if args.method in {"fft", "merged"}:
        reload_report = validate_tuned_model(project_path(args.tuned_model), base_path)
    elif args.method in {"lora", "qlora"}:
        reload_report = validate_adapter(project_path(args.adapter))
        if args.method == "qlora":
            reload_report["base_precision"] = "bitsandbytes NF4 4-bit, double quant, BF16 compute"
    elif args.method == "adapter":
        reload_report = validate_bottleneck_adapter(project_path(args.adapter))

    tokenizer = AutoTokenizer.from_pretrained(
        base_path, trust_remote_code=False, use_fast=True, local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.method in {"fft", "merged"}:
        model = AutoModelForCausalLM.from_pretrained(
            project_path(args.tuned_model),
            trust_remote_code=False,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
    else:
        load_kwargs = {
            "trust_remote_code": False,
            "local_files_only": True,
            "dtype": torch.bfloat16,
            "attn_implementation": "sdpa",
        }
        if args.method == "qlora":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            load_kwargs["device_map"] = {"": 0}
        model = AutoModelForCausalLM.from_pretrained(base_path, **load_kwargs)
        if args.method in {"lora", "qlora"}:
            model = PeftModel.from_pretrained(model, project_path(args.adapter))
        elif args.method == "adapter":
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from bottleneck_adapter import load_adapter, parameter_statistics

            adapter_config, loaded = load_adapter(model, project_path(args.adapter))
            adapter_parameter_count = sum(
                parameter.numel()
                for name, parameter in model.named_parameters()
                if parameter.requires_grad and ".adapter_" in name
            )
            base_parameter_count = (
                sum(parameter.numel() for parameter in model.parameters())
                - adapter_parameter_count
            )
            stat = parameter_statistics(model, base_parameter_count)
            reload_report["loaded_tensor_count"] = len(loaded)
            reload_report["loaded_adapter_config"] = adapter_config.to_dict()
            reload_report["trainable_parameter_statistics"] = stat
    if args.method == "qlora":
        model.eval()
    else:
        model = model.to("cuda").eval()
    model.config.use_cache = True

    eos_token_ids = model.generation_config.eos_token_id
    if eos_token_ids is None:
        eos_token_ids = tokenizer.eos_token_id
    if not isinstance(eos_token_ids, (list, tuple, set)):
        eos_token_ids = [eos_token_ids]
    eos_token_ids = {token_id for token_id in eos_token_ids if token_id is not None}

    if reload_report is not None:
        reload_report.update(
            {
                "reload_succeeded": True,
                "model_device": str(model.device),
                "tokenizer_source": project_relative(base_path),
            }
        )
        write_json(summary_dir / f"reload_check_{args.method}.json", reload_report)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    predictions = []
    for sample_id, row in enumerate(frame.itertuples(index=False), start=0):
        prompt = PROMPT_TEMPLATE.format(question=row.question)
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {key: value.to("cuda") for key, value in inputs.items()}
        input_length = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
            )
        generated_ids = output[0][input_length:]
        response = tokenizer.decode(generated_ids, skip_special_tokens=True)
        reference_candidate, reference_normalized, _ = extract_answer(
            row.answer, allow_last_number=True
        )
        predicted_candidate, predicted_normalized, marker_found = extract_answer(
            response, allow_last_number=True
        )
        ended_with_eos = (
            len(generated_ids) > 0 and generated_ids[-1].item() in eos_token_ids
        )
        truncated = len(generated_ids) >= args.max_new_tokens and not ended_with_eos
        predictions.append(
            {
                "sample_id": sample_id,
                "question": row.question,
                "reference_answer": row.answer,
                "reference_candidate": reference_candidate,
                "reference_normalized": decimal_text(reference_normalized),
                "raw_response": response,
                "predicted_candidate": predicted_candidate,
                "predicted_normalized": decimal_text(predicted_normalized),
                "correct": predicted_normalized is not None
                and predicted_normalized == reference_normalized,
                "answer_marker_found": marker_found,
                "generated_tokens": len(generated_ids),
                "truncated": truncated,
            }
        )
        if (sample_id + 1) % 25 == 0 or sample_id + 1 == len(frame):
            logging.info("Evaluated %d/%d samples", sample_id + 1, len(frame))
    elapsed = time.perf_counter() - started

    with predictions_path.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")

    metrics = summarize(predictions)
    metrics.update(
        {
            "run_id": args.run_id,
            "label": args.method,
            "method": args.method,
            "base_model": args.base_model,
            "tuned_model": args.tuned_model,
            "adapter": args.adapter,
            "test_data": args.test_data,
            "test_data_sha256": sha256_file(test_path),
            "evaluation_scope": "full" if args.max_samples is None else "subset-first-n",
            "max_samples": args.max_samples,
            "max_new_tokens": args.max_new_tokens,
            "decoding": {"do_sample": False, "num_beams": 1},
            "prompt_template": PROMPT_TEMPLATE,
            "runtime_seconds": elapsed,
            "gpu_memory": {
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            },
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "packages": {
                    name: package_version(name)
                    for name in [
                        "torch",
                        "transformers",
                        "peft",
                        "bitsandbytes",
                        "adapters",
                        "accelerate",
                        "datasets",
                    ]
                },
                "gpu": torch.cuda.get_device_name(0),
            },
            "predictions": project_relative(predictions_path),
        }
    )
    write_json(summary_dir / f"{args.method}_metrics.json", metrics)
    logging.info("%s metrics: %s", args.method, metrics)

    write_comparison(summary_dir, test_dir, args)


if __name__ == "__main__":
    main()
