"""Build a unified PEFT efficiency report from existing experiment summaries.

The script only reads JSON artifacts under experiments/task_1 and writes a
Markdown report. It never modifies raw data, run outputs, or model weights.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "doc" / "experiments" / "task_1_peft_efficiency.md"

TRAIN_SOURCES = {
    "fft": "experiments/task_1/FFT/summary/math-fft-bf16-pilot-v1",
    "lora": "experiments/task_1/LoRA/summary/math-lora-bf16-pilot-v1",
    "qlora": "experiments/task_1/QLoRA/summary/math-qlora-bf16-pilot-v1",
    "adapter": "experiments/task_1/Adapter/summary/math-adapter-bf16-pilot-v1",
}

EVAL_SOURCES = {
    "base": "experiments/task_1/Evaluation/summary/math-pilot-eval-v1/base_metrics.json",
    "fft": "experiments/task_1/Evaluation/summary/math-pilot-eval-v1/fft_metrics.json",
    "lora": "experiments/task_1/Evaluation/summary/math-pilot-eval-v1/lora_metrics.json",
    "merged": "experiments/task_1/Evaluation/summary/math-pilot-eval-v1/merged_metrics.json",
    "adapter": "experiments/task_1/Evaluation/summary/math-adapter-houlsby-eval-v1/adapter_metrics.json",
    "qlora": "experiments/task_1/Evaluation/summary/math-qlora-eval-v1/qlora_metrics.json",
}

METHOD_PROFILES = {
    "base": {
        "label": "原始基座",
        "route": "无适配",
        "structural_change": "不改变参数或结构",
        "mergeable": "不适用",
        "inference_overhead": "无额外分支",
        "context_cost": "无",
    },
    "fft": {
        "label": "全参数微调",
        "route": "全量参数更新",
        "structural_change": "不改变结构，全部参数更新",
        "mergeable": "权重本身即最终模型",
        "inference_overhead": "无额外分支",
        "context_cost": "无",
    },
    "lora": {
        "label": "LoRA pilot",
        "route": "低秩重参数化",
        "structural_change": "线性层旁路 ΔW=BA",
        "mergeable": "是",
        "inference_overhead": "合并后为零；未合并时有旁路矩阵",
        "context_cost": "无",
    },
    "qlora": {
        "label": "QLoRA pilot",
        "route": "量化低秩重参数化",
        "structural_change": "4-bit NF4 基座 + LoRA 旁路",
        "mergeable": "本实验未合并；需 4-bit 基座 + adapter",
        "inference_overhead": "未合并时有 LoRA 旁路，基座为 4-bit",
        "context_cost": "无",
    },
    "adapter": {
        "label": "原生 Houlsby Adapter",
        "route": "瓶颈结构插入",
        "structural_change": "每层 attention 与 FFN 后插入串行模块",
        "mergeable": "否",
        "inference_overhead": "串行模块，存在额外计算与内核调用",
        "context_cost": "无",
    },
    "prompt": {
        "label": "Prompt Tuning",
        "route": "输入侧软提示",
        "structural_change": "输入嵌入前拼接虚拟 token",
        "mergeable": "否",
        "inference_overhead": "不增层，但增加 KV 计算",
        "context_cost": "占用上下文长度",
    },
    "merged": {
        "label": "LoRA 合并部署",
        "route": "低秩重参数化 + 合并",
        "structural_change": "已合并回线性权重",
        "mergeable": "已完成",
        "inference_overhead": "零额外分支",
        "context_cost": "无",
    },
}


def load_json(relative_path: str) -> dict[str, Any]:
    path = ROOT / relative_path
    if not path.exists():
        raise FileNotFoundError(f"Missing report source: {relative_path}")
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_int(value: Any) -> str:
    return "—" if value is None else f"{int(value):,}"


def fmt_float(value: Any, digits: int = 3) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def fmt_percent(value: Any, digits: int = 2) -> str:
    return "—" if value is None else f"{100 * float(value):.{digits}f}%"


def fmt_parameter_percent(value: Any) -> str:
    return "—" if value is None else f"{float(value):.4f}%"


def fmt_gib(value: Any) -> str:
    if value is None:
        return "—"
    return f"{int(value) / 1024**3:.2f} GiB"


def fmt_mib(value: Any) -> str:
    if value is None:
        return "—"
    return f"{int(value) / 1024**2:.1f} MiB"


def table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def training_rows() -> list[list[str]]:
    rows = []
    for method, directory in TRAIN_SOURCES.items():
        data = load_json(f"{directory}/train_metrics.json")
        parameters = data.get("parameters", {})
        train = data.get("train_metrics", {})
        memory = data.get("gpu_memory", {}).get("training", {})
        optimizer = data.get("optimizer", {})
        artifact = data.get("artifact", {})
        profile = METHOD_PROFILES[method]
        rows.append(
            [
                profile["label"],
                profile["route"],
                fmt_int(parameters.get("base_parameters")),
                fmt_int(parameters.get("total_parameters")),
                fmt_int(parameters.get("trainable_parameters")),
                fmt_parameter_percent(parameters.get("trainable_parameter_percent")),
                fmt_float(train.get("train_runtime"), 1),
                fmt_float(train.get("train_samples_per_second"), 3),
                fmt_gib(memory.get("peak_allocated_bytes")),
                fmt_gib(memory.get("peak_reserved_bytes")),
                fmt_mib(optimizer.get("state_bytes")),
                fmt_mib(artifact.get("total_size_bytes")),
            ]
        )
    return rows


def data_rows() -> list[list[str]]:
    rows = []
    for method, directory in TRAIN_SOURCES.items():
        data = load_json(f"{directory}/train_metrics.json")
        tokens = load_json(f"{directory}/tokenization_report.json")
        config = data.get("config", {})
        train = tokens.get("train", {})
        validation = tokens.get("validation", {})
        lengths = train.get("token_lengths", {})
        effective_batch = int(config.get("micro_batch_size", 1)) * int(
            config.get("gradient_accumulation_steps", 1)
        )
        rows.append(
            [
                METHOD_PROFILES[method]["label"],
                fmt_int(config.get("train_samples")),
                fmt_int(config.get("valid_samples")),
                fmt_int(config.get("max_length")),
                fmt_float(config.get("epochs"), 1),
                fmt_int(effective_batch),
                fmt_int(train.get("selected_rows")),
                fmt_int(validation.get("selected_rows")),
                fmt_int(train.get("supervised_tokens")),
                fmt_float(lengths.get("p50"), 0),
                fmt_float(lengths.get("p95"), 0),
                fmt_int(train.get("overlength_rows_skipped")),
            ]
        )
    return rows


def eval_rows() -> list[list[str]]:
    rows = []
    for method, relative_path in EVAL_SOURCES.items():
        data = load_json(relative_path)
        memory = data.get("gpu_memory", {})
        profile = METHOD_PROFILES[method]
        rows.append(
            [
                profile["label"],
                fmt_int(data.get("correct")),
                fmt_percent(data.get("accuracy")),
                fmt_int(data.get("parse_failures")),
                fmt_int(data.get("truncated")),
                fmt_int(data.get("answer_marker_found")),
                fmt_float(data.get("mean_generated_tokens"), 2),
                fmt_float(data.get("runtime_seconds"), 1),
                fmt_gib(memory.get("peak_allocated_bytes")),
                profile["inference_overhead"],
            ]
        )
    return rows


def method_rows() -> list[list[str]]:
    order = ("base", "fft", "lora", "qlora", "adapter", "prompt", "merged")
    return [
        [
            METHOD_PROFILES[method]["label"],
            METHOD_PROFILES[method]["route"],
            METHOD_PROFILES[method]["structural_change"],
            METHOD_PROFILES[method]["mergeable"],
            METHOD_PROFILES[method]["inference_overhead"],
            METHOD_PROFILES[method]["context_cost"],
        ]
        for method in order
    ]


def build_report() -> str:
    sections = [
        "# MiniCPM5-1B 数学解题实验：PEFT 四类效率统一报告",
        "",
        "> 本报告由 `experiments/task_1/scripts/report_peft_efficiency.py` 从既有指标 JSON 生成。",
        "> 脚本只读 `experiments/task_1/**/summary/*.json`，不修改 `data/`、模型权重或任何 run 产物。",
        "",
        "## 1. 方法分类",
        "",
        "分类口径来自 [PEFT 研究综述](../research-by-ai/peft.research.by-AI.md) 的四条技术路线。",
        "",
        table(
            [
                "方法",
                "路线",
                "结构变化",
                "可合并性",
                "推理开销",
                "上下文成本",
            ],
            method_rows(),
        ),
        "",
        "## 2. 四类效率口径",
        "",
        "| 效率维度 | 本报告对应字段 | 不应混同的结论 |",
        "|---|---|---|",
        "| 参数效率 | 总参数、可训练参数、可训练占比 | 参数少不等于训练快或推理快 |",
        "| 训练效率 | 训练耗时、samples/s、峰值显存、优化器状态 | 显存低不等于吞吐高；QLoRA 即典型例子 |",
        "| 数据效率 | 训练/验证样本、监督 token、长度分位数 | 固定子集上的结果不代表全量数据结论 |",
        "| 推理效率 | 生成 token、评测耗时、峰值显存、是否可合并 | 未实测端到端延迟时不能断言吞吐优势 |",
        "",
        "## 3. 参数与训练效率（受控 pilot，256 steps）",
        "",
        table(
            [
                "方法",
                "路线",
                "基座参数",
                "总参数",
                "可训练参数",
                "可训练占比",
                "训练 s",
                "样本/s",
                "峰值 allocated",
                "峰值 reserved",
                "优化器状态",
                "artifact",
            ],
            training_rows(),
        ),
        "",
        "QLoRA 的 4-bit 权重在 `parameters` 中按 `quant_state.shape` 计为逻辑参数；",
        "packed storage 计数保留在各自 `train_metrics.json` 的 `quantization` 字段。",
        "",
        "## 4. 数据效率",
        "",
        table(
            [
                "方法",
                "训练样本上限",
                "验证样本上限",
                "最大长度",
                "epochs",
                "有效 batch",
                "入选训练",
                "入选验证",
                "监督 token",
                "token P50",
                "token P95",
                "超长剔除",
            ],
            data_rows(),
        ),
        "",
        "四种方法共用同一份 2,048/256 受控子集。数据效率字段来自各 run 的 `tokenization_report.json`，",
        "而非重新统计原始数据。",
        "",
        "## 5. 推理与评测效率（GSM8K test 前 200 题）",
        "",
        table(
            [
                "方法",
                "正确题数",
                "准确率",
                "解析失败",
                "截断",
                "格式命中",
                "平均生成 token",
                "评测 s",
                "评测峰值 allocated",
                "推理结构",
            ],
            eval_rows(),
        ),
        "",
        "基础、FFT、LoRA 与 merged 指标来自 `math-pilot-eval-v1`；Adapter 与 QLoRA 来自各自独立评测 run。",
        "生成 token 与准确率可以横向比较，但评测耗时还受基座精度、adapter 加载方式和硬件状态影响。",
        "",
        "## 6. 阅读限制",
        "",
        "1. 四种效率不能压缩成单一排名；参数效率最高的方案不一定训练或推理最快。",
        "2. 所有方法均为固定种子 42 的单次 pilot，配对差异不能替代多种子显著性检验。",
        "3. Adapter 有串行模块，但未实测端到端 decode 延迟；不能仅凭参数量判断其吞吐。",
        "4. LoRA 已合并并通过 llama.cpp 验证；Adapter GGUF 仅为主干，QLoRA 未合并，三者部署产物不等价。",
        "5. 本报告是既有指标的重新组织，不包含任何新的训练或评测结果。",
        "",
        "## 7. 数据来源",
        "",
    ]
    sources = sorted(set(TRAIN_SOURCES.values()))
    sources += sorted(set(EVAL_SOURCES.values()))
    sections.extend(f"- `{path}`" for path in sources)
    sections.append("")
    return "\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Markdown output path (default: {DEFAULT_OUT.relative_to(ROOT)})",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Print the report instead of writing it to --out",
    )
    args = parser.parse_args()

    report = build_report()
    if args.stdout:
        print(report)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(f"Wrote PEFT efficiency report to {args.out}")


if __name__ == "__main__":
    main()
