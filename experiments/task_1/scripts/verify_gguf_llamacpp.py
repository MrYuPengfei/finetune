#!/usr/bin/env python
"""Load a converted GGUF with llama.cpp and cross-check it against the merged HF model.

The script performs four checks:

1. llama.cpp can load the GGUF and exposes the expected architecture metadata.
2. llama.cpp tokenization matches the Transformers tokenizer (raw text and chat prompts).
3. Greedy decoding from llama.cpp matches greedy decoding from Transformers.
4. Special tokens that contain zero-width spaces are recognised by llama.cpp.

Results are written to ``LoRA/summary/<run-id>/llamacpp_verify.json``.
Nothing under ``LoRA/merged``, ``LoRA/gguf`` or the training outputs is modified.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TOKENIZER_SAMPLES = [
    "Natalia sold clips to 48 of her friends in April.",
    "求解方程 2x + 3 = 11。",
    "1234567890 3.14159 -7e-3",
    "def add(a, b):\n    return a + b",
    "Hello, world! 你好，世界！",
    "  leading and trailing spaces  ",
]

GENERATION_SAMPLES = [
    {
        "name": "arithmetic",
        "messages": [{"role": "user", "content": "1+1=? 只回答数字。"}],
    },
    {
        "name": "gsm8k",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Solve the following math problem efficiently and clearly. The last line of "
                    "your response should be of the following format: 'Therefore, the final "
                    "answer is: $\\boxed{ANSWER}$. I hope it is correct' (without quotes) where "
                    "ANSWER is just the final number or expression that solves the problem. "
                    "Think step by step before answering.\n\n"
                    "Natalia sold clips to 48 of her friends in April, and then she sold half as "
                    "many clips in May. How many clips did Natalia sell altogether in April and "
                    "May?"
                ),
            }
        ],
    },
]


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prefix_match_length(left: list[int], right: list[int]) -> int:
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gguf", default=None, help="GGUF file (default: LoRA/gguf/<run-id>/<run-id>-F16.gguf)")
    parser.add_argument("--model", default=None, help="Merged HF model directory")
    parser.add_argument("--summary", default=None, help="Report path")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--n-gpu-layers", type=int, default=0)
    parser.add_argument("--n-ctx", type=int, default=2048)
    args = parser.parse_args()

    gguf_path = project_path(
        args.gguf or f"experiments/task_1/LoRA/gguf/{args.run_id}/{args.run_id}-F16.gguf"
    )
    model_dir = project_path(args.model or f"experiments/task_1/LoRA/merged/{args.run_id}")
    summary_path = project_path(
        args.summary or f"experiments/task_1/LoRA/summary/{args.run_id}/llamacpp_verify.json"
    )
    if not gguf_path.exists():
        raise FileNotFoundError(f"GGUF not found: {gguf_path}")
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(f"Merged model not found: {model_dir}")

    import llama_cpp
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started_at = time.time()
    load_started = time.perf_counter()
    llm = llama_cpp.Llama(
        model_path=str(gguf_path),
        n_ctx=args.n_ctx,
        n_threads=args.threads,
        n_gpu_layers=args.n_gpu_layers,
        verbose=False,
    )
    load_seconds = time.perf_counter() - load_started

    metadata = llm.metadata
    architecture = {
        "general.architecture": metadata.get("general.architecture"),
        "general.name": metadata.get("general.name"),
        "general.file_type": metadata.get("general.file_type"),
        "llama.context_length": metadata.get("llama.context_length"),
        "llama.embedding_length": metadata.get("llama.embedding_length"),
        "llama.block_count": metadata.get("llama.block_count"),
        "llama.feed_forward_length": metadata.get("llama.feed_forward_length"),
        "llama.attention.head_count": metadata.get("llama.attention.head_count"),
        "llama.attention.head_count_kv": metadata.get("llama.attention.head_count_kv"),
        "llama.attention.key_length": metadata.get("llama.attention.key_length"),
        "llama.attention.value_length": metadata.get("llama.attention.value_length"),
        "llama.rope.dimension_count": metadata.get("llama.rope.dimension_count"),
        "llama.rope.freq_base": metadata.get("llama.rope.freq_base"),
        "llama.vocab_size": metadata.get("llama.vocab_size"),
        "tokenizer.ggml.model": metadata.get("tokenizer.ggml.model"),
        "tokenizer.ggml.pre": metadata.get("tokenizer.ggml.pre"),
        "tokenizer.ggml.bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "tokenizer.ggml.eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
    }

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    bos_text = tokenizer.bos_token or ""

    # ---- 2. tokenization -------------------------------------------------
    tokenizer_checks = []
    for text in TOKENIZER_SAMPLES:
        hf_ids = tokenizer(text, add_special_tokens=True)["input_ids"]
        cpp_ids = llm.tokenize(text.encode("utf-8"), add_bos=True, special=True)
        tokenizer_checks.append(
            {
                "text": text,
                "hf_token_count": len(hf_ids),
                "llamacpp_token_count": len(cpp_ids),
                "identical": hf_ids == cpp_ids,
                "common_prefix_tokens": prefix_match_length(hf_ids, cpp_ids),
            }
        )

    # ---- 3. greedy generation -------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    model.eval()

    generation_checks = []
    for sample in GENERATION_SAMPLES:
        rendered = tokenizer.apply_chat_template(
            sample["messages"], tokenize=False, add_generation_prompt=True
        )
        hf_encoded = tokenizer.apply_chat_template(
            sample["messages"], tokenize=True, add_generation_prompt=True
        )
        if hasattr(hf_encoded, "input_ids"):
            hf_encoded = hf_encoded.input_ids
        if hasattr(hf_encoded, "ids"):
            hf_encoded = hf_encoded.ids
        hf_prompt_ids = [int(value) for value in hf_encoded]
        cpp_prompt_ids = llm.tokenize(
            rendered.encode("utf-8"), add_bos=not rendered.startswith(bos_text), special=True
        )

        cpp_started = time.perf_counter()
        completion = llm.create_completion(
            prompt=cpp_prompt_ids,
            max_tokens=args.max_new_tokens,
            temperature=0.0,
            top_k=1,
            top_p=1.0,
            min_p=0.0,
            seed=1234,
        )
        cpp_seconds = time.perf_counter() - cpp_started
        cpp_text = completion["choices"][0]["text"]
        cpp_output_ids = llm.tokenize(cpp_text.encode("utf-8"), add_bos=False, special=False)

        inputs = torch.tensor([hf_prompt_ids], device=device)
        hf_started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
            )
        hf_seconds = time.perf_counter() - hf_started
        hf_generated_ids = output[0][len(hf_prompt_ids) :].tolist()
        hf_text = tokenizer.decode(hf_generated_ids, skip_special_tokens=True)

        generation_checks.append(
            {
                "name": sample["name"],
                "prompt_tokens_hf": len(hf_prompt_ids),
                "prompt_tokens_llamacpp": len(cpp_prompt_ids),
                "prompt_tokens_identical": hf_prompt_ids == cpp_prompt_ids,
                "generated_tokens_hf": len(hf_generated_ids),
                "generated_tokens_llamacpp": len(cpp_output_ids),
                "generated_tokens_common_prefix": prefix_match_length(
                    hf_generated_ids, cpp_output_ids
                ),
                "text_identical": hf_text == cpp_text,
                "llamacpp_seconds": round(cpp_seconds, 3),
                "transformers_seconds": round(hf_seconds, 3),
                "llamacpp_text": cpp_text,
                "transformers_text": hf_text,
            }
        )

    # ---- 4. added / special tokens ---------------------------------------
    tokenizer_json = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    added_tokens = tokenizer_json.get("added_tokens", [])
    zero_width_tokens = [
        entry["content"] for entry in added_tokens if "\u200b" in entry.get("content", "")
    ]
    selected = [entry for entry in added_tokens if entry.get("special")]
    selected += [entry for entry in added_tokens if not entry.get("special")][:10]
    special_token_checks = []
    for entry in selected:
        token = entry["content"]
        cpp_ids = llm.tokenize(token.encode("utf-8"), add_bos=False, special=True)
        special_token_checks.append(
            {
                "token": token,
                "special": bool(entry.get("special")),
                "hf_token_id": entry["id"],
                "llamacpp_token_ids": cpp_ids,
                "single_token_in_llamacpp": cpp_ids == [entry["id"]],
            }
        )

    report = {
        "run_id": args.run_id,
        "gguf": {
            "path": str(gguf_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "size_bytes": gguf_path.stat().st_size,
        },
        "merged_model": str(model_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "llama_cpp_python": {
            "version": llama_cpp.__version__,
            "backend": llama_cpp.llama_print_system_info().decode("utf-8", "replace").strip(),
            "supports_gpu_offload": bool(llama_cpp.llama_supports_gpu_offload()),
            "n_gpu_layers": args.n_gpu_layers,
            "n_threads": args.threads,
            "n_ctx": args.n_ctx,
        },
        "architecture": architecture,
        "load_seconds": round(load_seconds, 3),
        "tokenizer_checks": tokenizer_checks,
        "tokenizer_all_identical": all(item["identical"] for item in tokenizer_checks),
        "generation_checks": generation_checks,
        "special_token_checks": special_token_checks,
        "special_tokens_all_single": all(
            item["single_token_in_llamacpp"] for item in special_token_checks
        ),
        "zero_width_space_token_count": len(zero_width_tokens),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": device,
        },
        "total_seconds": round(time.time() - started_at, 3),
    }
    write_json(summary_path, report)

    print(json.dumps(
        {
            "load_seconds": report["load_seconds"],
            "tokenizer_all_identical": report["tokenizer_all_identical"],
            "generation": [
                {
                    "name": item["name"],
                    "prompt_tokens_identical": item["prompt_tokens_identical"],
                    "generated_tokens_common_prefix": item["generated_tokens_common_prefix"],
                    "generated_tokens_hf": item["generated_tokens_hf"],
                    "generated_tokens_llamacpp": item["generated_tokens_llamacpp"],
                    "text_identical": item["text_identical"],
                }
                for item in generation_checks
            ],
            "special_tokens_checked": len(special_token_checks),
            "special_tokens_all_single": report["special_tokens_all_single"],
            "zero_width_space_token_count": report["zero_width_space_token_count"],
            "report": str(summary_path),
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
