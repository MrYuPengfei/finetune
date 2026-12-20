#!/usr/bin/env python
"""Filter messages-format SFT JSONL by rendered MiniCPM5 token length.

The rendered template is imported from the LoRA training entry point so that
the filter uses exactly the same token accounting as training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "task_1" / "scripts"))

from train_lora import TRAIN_CHAT_TEMPLATE, length_statistics  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, Any]]:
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
            rows.append(row)
    return rows


def filter_rows(
    rows: list[dict[str, Any]], tokenizer: Any, max_length: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    kept = []
    lengths = []
    kept_lengths = []
    overlength = []
    for row in rows:
        encoded = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
        )
        length = len(encoded["input_ids"])
        lengths.append(length)
        if length > max_length:
            overlength.append({"line": len(lengths), "length": length})
            continue
        kept.append(row)
        kept_lengths.append(length)
    report = {
        "input_rows": len(rows),
        "kept_rows": len(kept),
        "removed_overlength_rows": len(overlength),
        "lengths_before_filtering": length_statistics(lengths),
        "lengths_after_filtering": length_statistics(kept_lengths),
        "max_length": max_length,
        "overlength_samples": overlength,
    }
    return kept, report


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="Source train JSONL")
    parser.add_argument("--valid", required=True, help="Source validation JSONL")
    parser.add_argument("--output-dir", required=True, help="Directory for filtered JSONL")
    parser.add_argument("--model", default="data/model/MiniCPM5-1B")
    parser.add_argument("--max-length", type=int, default=4096)
    args = parser.parse_args()

    if args.max_length <= 0:
        raise ValueError("--max-length must be positive")
    train_path = project_path(args.train)
    valid_path = project_path(args.valid)
    output_dir = project_path(args.output_dir)
    model_path = project_path(args.model)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=False, use_fast=True, local_files_only=True
    )
    tokenizer.chat_template = TRAIN_CHAT_TEMPLATE

    report: dict[str, Any] = {
        "max_length": args.max_length,
        "template": "MiniCPM5 training template from train_lora.py",
        "base_model": args.model,
        "splits": {},
    }
    for name, source in (("train", train_path), ("valid", valid_path)):
        rows = read_rows(source)
        kept, split_report = filter_rows(rows, tokenizer, args.max_length)
        output_path = output_dir / f"{name}.jsonl"
        write_rows(output_path, kept)
        split_report["source"] = str(source.relative_to(PROJECT_ROOT))
        split_report["source_sha256"] = sha256_file(source)
        split_report["output"] = str(output_path.relative_to(PROJECT_ROOT))
        split_report["output_sha256"] = sha256_file(output_path)
        report["splits"][name] = split_report

    report_path = output_dir / "filter_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        name: {
            "input_rows": split["input_rows"],
            "kept_rows": split["kept_rows"],
            "max_length": split["lengths_after_filtering"]["max"],
        }
        for name, split in report["splits"].items()
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
