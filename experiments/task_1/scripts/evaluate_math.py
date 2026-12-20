#!/usr/bin/env python
"""Evaluate a base model, LoRA adapter, or prompt tuning on local GSM8K."""

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="data/model/MiniCPM5-1B")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--method", choices=["lora", "prompt"], default="lora")
    parser.add_argument("--test-data", default="data/raw/math/gsm8k/main/test-00000-of-00001.parquet")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an incomplete predictions file in the same run directory",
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


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def validate_adapter(adapter_path):
    config_path = adapter_path / "adapter_config.json"
    weights_path = adapter_path / "adapter_model.safetensors"
    if not config_path.exists() or not weights_path.exists():
        raise FileNotFoundError("Adapter config or safetensors file is missing")
    config = json.loads(config_path.read_text(encoding="utf-8"))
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


def summarize(predictions):
    count = len(predictions)
    correct = sum(bool(row["correct"]) for row in predictions)
    parse_failures = sum(row["predicted_normalized"] is None for row in predictions)
    truncated = sum(bool(row["truncated"]) for row in predictions)
    formatted = sum(bool(row["answer_marker_found"]) for row in predictions)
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
    }


def load_predictions(path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evaluation_state(args, adapter_path, total_samples, reload_report):
    return {
        "run_id": args.run_id,
        "model": args.model,
        "adapter": args.adapter,
        "adapter_sha256": reload_report["adapter_sha256"] if reload_report else None,
        "test_data": args.test_data,
        "evaluation_scope": "full" if args.max_samples is None else "subset-first-n",
        "max_samples": args.max_samples,
        "max_new_tokens": args.max_new_tokens,
        "prompt_template_sha256": hashlib.sha256(
            PROMPT_TEMPLATE.encode("utf-8")
        ).hexdigest(),
        "total_samples": total_samples,
    }


def validate_resume_predictions(predictions, rows):
    if not predictions:
        raise ValueError("--resume requires an existing non-empty predictions file")
    if len(predictions) > len(rows):
        raise ValueError("Existing predictions contain more rows than the evaluation set")
    required_keys = {
        "sample_id",
        "question",
        "reference_answer",
        "reference_normalized",
        "raw_response",
        "predicted_normalized",
        "correct",
        "answer_marker_found",
        "generated_tokens",
        "truncated",
    }
    for sample_id, prediction in enumerate(predictions):
        missing = required_keys - set(prediction)
        if missing:
            raise ValueError(
                f"Existing prediction {sample_id} is missing keys: {sorted(missing)}"
            )
        if prediction["sample_id"] != sample_id:
            raise ValueError(
                f"Existing prediction sample_id {prediction['sample_id']} != {sample_id}"
            )
        if prediction["question"] != rows[sample_id].question:
            raise ValueError(f"Question mismatch in existing prediction {sample_id}")
    return len(predictions)


def write_combined_metrics(output_dir, base_predictions, tuned_predictions, args, label):
    if base_predictions is None or tuned_predictions is None:
        return
    base_by_id = {row["sample_id"]: row for row in base_predictions}
    tuned_by_id = {row["sample_id"]: row for row in tuned_predictions}
    common_ids = sorted(base_by_id.keys() & tuned_by_id.keys())
    if not common_ids:
        raise ValueError(f"Base and {label} predictions have no common sample IDs")
    for sample_id in common_ids:
        if base_by_id[sample_id]["question"] != tuned_by_id[sample_id]["question"]:
            raise ValueError(f"Prompt mismatch at sample {sample_id}")
    base_common = [base_by_id[index] for index in common_ids]
    tuned_common = [tuned_by_id[index] for index in common_ids]
    base_metrics = summarize(base_common)
    tuned_metrics = summarize(tuned_common)
    base_correct_tuned_wrong = sum(
        base_by_id[index]["correct"] and not tuned_by_id[index]["correct"]
        for index in common_ids
    )
    base_wrong_tuned_correct = sum(
        not base_by_id[index]["correct"] and tuned_by_id[index]["correct"]
        for index in common_ids
    )
    write_json(
        output_dir / "metrics.json",
        {
            "run_id": args.run_id,
            "evaluation_scope": "full" if args.max_samples is None else "subset-first-n",
            "paired_samples": len(common_ids),
            "max_new_tokens": args.max_new_tokens,
            "decoding": {"do_sample": False, "num_beams": 1},
            "prompt_template": PROMPT_TEMPLATE,
            "base": base_metrics,
            label: tuned_metrics,
            "accuracy_absolute_change": tuned_metrics["accuracy"] - base_metrics["accuracy"],
            f"base_correct_{label}_wrong": base_correct_tuned_wrong,
            f"base_wrong_{label}_correct": base_wrong_tuned_correct,
            "base_predictions": project_relative(output_dir / "base_predictions.jsonl"),
            f"{label}_predictions": project_relative(
                output_dir / f"{label}_predictions.jsonl"
            ),
        },
    )


def main():
    args = parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.run_id):
        raise ValueError("--run-id contains unsupported characters")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for evaluation")

    model_path = project_path(args.model)
    if (model_path / "gguf_conversion.json").exists():
        raise ValueError("GGUF-converted models are not allowed; use original unquantized weights")
    adapter_path = project_path(args.adapter) if args.adapter else None
    test_path = project_path(args.test_data)
    default_output_root = (
        "experiments/task_1/Prompt_Tuning/test"
        if args.method == "prompt"
        else "experiments/task_1/LoRA/test"
    )
    output_dir = project_path(args.output_root or default_output_root) / args.run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    label = args.method if adapter_path else "base"

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(output_dir / f"eval_{label}.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.handlers = [file_handler, stream_handler]

    frame = pd.read_parquet(test_path, columns=["question", "answer"])
    if args.max_samples is not None:
        frame = frame.iloc[: args.max_samples]
    if frame.empty:
        raise ValueError("No evaluation samples were loaded")
    rows = list(frame.itertuples(index=False))

    reload_report = None
    if adapter_path:
        reload_report = validate_adapter(adapter_path)
        adapter_config = reload_report["adapter_config"]
        expected_peft_type = "PROMPT_TUNING" if args.method == "prompt" else "LORA"
        if adapter_config.get("peft_type") != expected_peft_type:
            raise ValueError(
                f"Expected {expected_peft_type} adapter, got {adapter_config.get('peft_type')}"
            )
        if args.method == "lora" and adapter_config.get("r") != 32:
            raise ValueError("Unexpected LoRA rank in adapter config")
        if args.method == "prompt" and adapter_config.get("num_virtual_tokens", 0) <= 0:
            raise ValueError("Prompt tuning adapter has no virtual tokens")

    state_path = output_dir / "eval_state.json"
    expected_state = evaluation_state(args, adapter_path, len(rows), reload_report)
    if state_path.exists():
        previous_state = json.loads(state_path.read_text(encoding="utf-8"))
        if previous_state != expected_state:
            raise ValueError(
                "Evaluation arguments or adapter do not match the existing eval_state.json"
            )
    elif args.resume:
        logging.warning("No eval_state.json found; resuming with prediction-level validation only")
    write_json(state_path, expected_state)

    predictions_path = output_dir / f"{label}_predictions.jsonl"
    if args.resume:
        existing_predictions = load_predictions(predictions_path)
        completed = validate_resume_predictions(existing_predictions, rows)
        predictions = existing_predictions
        logging.info("Resuming %s from %d/%d samples", label, completed, len(rows))
    else:
        if predictions_path.exists():
            raise FileExistsError(
                f"{project_relative(predictions_path)} already exists; pass --resume to continue it"
            )
        predictions = []
        completed = 0

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=False, use_fast=True, local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=False,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, adapter_path) if adapter_path else base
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
                "peft_reload_succeeded": True,
                "model_device": str(model.device),
                "original_tokenizer_reload_succeeded": True,
            }
        )
        write_json(output_dir / "reload_check.json", reload_report)

    with predictions_path.open("a" if args.resume else "w", encoding="utf-8") as handle:
        for sample_id in range(completed, len(rows)):
            row = rows[sample_id]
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
            prediction = {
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
            predictions.append(prediction)
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            handle.flush()
            if (sample_id + 1) % 25 == 0 or sample_id + 1 == len(rows):
                os.fsync(handle.fileno())
                logging.info("Evaluated %d/%d samples", sample_id + 1, len(rows))

    metrics = summarize(predictions)
    metrics.update(
        {
            "run_id": args.run_id,
            "label": label,
            "method": args.method,
            "model": args.model,
            "adapter": args.adapter,
            "test_data": args.test_data,
            "evaluation_scope": "full" if args.max_samples is None else "subset-first-n",
            "max_new_tokens": args.max_new_tokens,
            "decoding": {"do_sample": False, "num_beams": 1},
            "predictions": project_relative(predictions_path),
        }
    )
    write_json(output_dir / f"{label}_metrics.json", metrics)
    logging.info("%s metrics: %s", label, metrics)

    base_predictions = load_predictions(output_dir / "base_predictions.jsonl")
    tuned_predictions = load_predictions(output_dir / f"{args.method}_predictions.jsonl")
    write_combined_metrics(
        output_dir, base_predictions, tuned_predictions, args, args.method
    )


if __name__ == "__main__":
    main()
