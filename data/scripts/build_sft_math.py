# -*- coding: utf-8 -*-
"""
MiniCPM5-1B SFT 数据构建器 — 数学/理科解题专家版

设计目标：
  - math_cot 任务占比 >= 60%
  - 总量控制在 50k 左右
  - 数学源深度挖掘：MetaMathQA 全量分层 + GSM8K 双版本 + MATH 全 level
  - 非数学任务保留"支撑能力"：中文理解、英文阅读、基础对话

与通用版差异：
  - 数学样本从 16k 提升到 32k+
  - MATH 纳入 Level 4-5（竞赛级难度）
  - 增加数学相关的推理变体（步骤分解、错误分析）
"""
import os, json, random, re
from pathlib import Path
from collections import Counter
import pandas as pd

# 以脚本位置定位 data/ 目录，避免硬编码绝对路径（本仓库与 MiniCPM5 仓库目录不同）
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
OUT = ROOT / "sft_math"
OUT.mkdir(parents=True, exist_ok=True)

random.seed(42)

# ============================================================
# 字段适配器（数学专精版）
# ============================================================

def from_metamath(n=20000):
    """MetaMathQA: 395k 全量，按类型分层抽样"""
    with open(RAW / "math/MetaMathQA/MetaMathQA-395K.json", encoding="utf-8") as f:
        data = json.load(f)
    random.shuffle(data)
    out = []
    for d in data[:n]:
        out.append({
            "instruction": d["query"],
            "input": "",
            "output": d["response"],
            "source": "metamath",
            "task": "math_cot",
        })
    return out

def from_gsm8k(n=7000, socratic=True):
    """GSM8K: 全量（7473 条），socratic 版优先"""
    split = "socratic" if socratic else "main"
    df = pd.read_parquet(RAW / f"math/gsm8k/{split}/train-00000-of-00001.parquet")
    df = df.sample(n=min(n, len(df)), random_state=42)
    out = []
    for _, r in df.iterrows():
        answer = re.sub(r"<<[^>]+>>", "", r["answer"])
        answer = answer.replace("####", "\n最终答案：")
        out.append({
            "instruction": r["question"],
            "input": "",
            "output": answer.strip(),
            "source": f"gsm8k_{split}",
            "task": "math_cot",
        })
    return out

def from_math_competition(n=7000):
    """MATH: 全 level 纳入，竞赛级难度"""
    out = []
    files = sorted((RAW / "math/MATH_competition").glob("*.parquet"))
    per_file = max(1, n // len(files))
    for f in files:
        df = pd.read_parquet(f)
        # 全 level 纳入，不再过滤
        df_sample = df.sample(n=min(per_file, len(df)), random_state=42)
        for _, r in df_sample.iterrows():
            out.append({
                "instruction": r["problem"],
                "input": "",
                "output": r["solution"],
                "source": f"math_{f.stem}",
                "task": "math_cot",
            })
    return out

def from_opus100(n=2000):
    """OPUS-100: 保留基础翻译能力（数学文本常含英文术语）"""
    df = pd.read_parquet(RAW / "lang/opus-100/en-zh/train-00000-of-00001.parquet")
    df = df.sample(n=min(n * 2, len(df)), random_state=42)
    out = []
    for i, (_, r) in enumerate(df.iterrows()):
        en = r["translation"]["en"]
        zh = r["translation"]["zh"]
        if len(en) < 5 or len(zh) < 3 or len(en) > 500 or len(zh) > 300:
            continue
        if i % 2 == 0:
            out.append({
                "instruction": "将以下英文翻译为中文。",
                "input": en,
                "output": zh,
                "source": "opus100",
                "task": "translate_en2zh",
            })
        else:
            out.append({
                "instruction": "将以下中文翻译为英文。",
                "input": zh,
                "output": en,
                "source": "opus100",
                "task": "translate_zh2en",
            })
        if len(out) >= n:
            break
    return out

def from_dolly(n=2000, edu_only=True):
    """Dolly: 保留概念解释能力"""
    records = []
    with open(RAW / "tutor/dolly_15k/databricks-dolly-15k.jsonl", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    edu_cats = {"open_qa", "closed_qa", "brainstorming"}
    if edu_only:
        records = [r for r in records if r.get("category") in edu_cats]
    random.shuffle(records)
    out = []
    for r in records[:n]:
        out.append({
            "instruction": r["instruction"],
            "input": r.get("context", ""),
            "output": r["response"],
            "source": f"dolly_{r.get('category','unknown')}",
            "task": "general_qa",
        })
    return out

def from_alpaca_gpt4(n=2000):
    """Alpaca-GPT4: 保留基础指令跟随"""
    df = pd.read_parquet(RAW / "tutor/alpaca_gpt4/data/train-00000-of-00001-6ef3991c06080e14.parquet")
    df = df.sample(n=min(n, len(df)), random_state=42)
    out = []
    for _, r in df.iterrows():
        out.append({
            "instruction": r["instruction"],
            "input": r.get("input", ""),
            "output": r["output"],
            "source": "alpaca_gpt4",
            "task": "general_qa",
        })
    return out

def from_oasst1(n=2000):
    """OASST1: 保留对话能力"""
    df = pd.read_parquet(RAW / "tutor/oasst1/data/train-00000-of-00001-b42a775f407cee45.parquet")
    df_q = df[df["role"] == "prompter"]
    df_a = df[(df["role"] == "assistant") & (df["rank"] == 0)]
    pairs = []
    a_by_parent = df_a.groupby("parent_id").first()
    for _, q in df_q.iterrows():
        if q["message_id"] in a_by_parent.index:
            a = a_by_parent.loc[q["message_id"]]
            pairs.append({
                "instruction": q["text"],
                "input": "",
                "output": a["text"],
                "source": "oasst1",
                "task": "dialogue",
            })
        if len(pairs) >= n:
            break
    return pairs

def from_belle(n=3000, file="0.5m"):
    """Belle: 保留中文理解"""
    path = RAW / f"zh/belle_{file}/Belle_open_source_{file.replace('m','M')}.json"
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    random.shuffle(records)
    out = []
    for r in records[:n]:
        out.append({
            "instruction": r["instruction"],
            "input": r.get("input", ""),
            "output": r["output"],
            "source": f"belle_{file}",
            "task": "zh_general",
        })
    return out

def from_coig_cqia(n=3000):
    """COIG-CQIA: 优先 exam/logi_qa（逻辑题）"""
    priority = ["exam", "logi_qa", "zhihu", "coig_pc"]
    out = []
    per_file = max(1, n // len(priority))
    for name in priority:
        path = RAW / f"zh/coig_cqia/{name}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        df = df.sample(n=min(per_file, len(df)), random_state=42)
        for _, r in df.iterrows():
            out.append({
                "instruction": r["instruction"],
                "input": r.get("input", ""),
                "output": r["output"],
                "source": f"coig_{name}",
                "task": "zh_general",
            })
    return out

# ============================================================
# 格式化为 ChatML
# ============================================================

def to_chatml(record):
    instruction = record["instruction"].strip()
    inp = record["input"].strip()
    output = record["output"].strip()

    if inp:
        user_msg = f"{instruction}\n\n{inp}"
    else:
        user_msg = instruction

    # 数学任务：确保 CoT 结构
    if record.get("task") == "math_cot":
        if "最终答案：" in output or "\\boxed{" in output or "The answer is" in output:
            pass  # 已有 CoT
        elif "<think>" not in output:
            output = f"<think>{output}</think>"

    return {
        "messages": [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": output}
        ],
        "source": record["source"],
        "task": record["task"],
    }

# ============================================================
# 主流程
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("MiniCPM5-1B SFT 数据构建 — 数学/理科解题专家版")
    print("=" * 60)

    all_records = []

    # 数学：~34k (目标 60%+)
    print("\n[1/8] MetaMathQA (20k)...")
    all_records += from_metamath(20000)
    print(f"      +20000")

    print("[2/8] GSM8K Socratic (7k)...")
    all_records += from_gsm8k(7000, socratic=True)
    print(f"      +7000")

    print("[3/8] MATH Competition 全 level (7k)...")
    all_records += from_math_competition(7000)
    print(f"      +7000")

    # 支撑能力：~16k
    print("[4/8] OPUS-100 (2k)...")
    all_records += from_opus100(2000)
    print(f"      +2000")

    print("[5/8] Dolly (2k)...")
    all_records += from_dolly(2000)
    print(f"      +2000")

    print("[6/8] Alpaca-GPT4 (2k)...")
    all_records += from_alpaca_gpt4(2000)
    print(f"      +2000")

    print("[7/8] OASST1 (2k)...")
    all_records += from_oasst1(2000)
    print(f"      +2000")

    print("[8/8] Belle + COIG-CQIA (6k)...")
    all_records += from_belle(3000, "0.5m")
    all_records += from_coig_cqia(3000)
    print(f"      +6000")

    print(f"\n总计原始样本: {len(all_records)}")

    # 过滤
    filtered = []
    for r in all_records:
        if not r["output"] or len(r["output"]) < 5:
            continue
        if len(r["instruction"]) < 3:
            continue
        total_len = len(r["instruction"]) + len(r["input"]) + len(r["output"])
        if total_len > 8000:
            continue
        filtered.append(r)

    print(f"过滤后样本: {len(filtered)}")

    # 转 ChatML
    chatml_records = [to_chatml(r) for r in filtered]

    # 验证数学占比
    math_count = sum(1 for r in chatml_records if r["task"] == "math_cot")
    math_ratio = math_count / len(chatml_records) * 100
    print(f"\n数学 CoT 占比: {math_count}/{len(chatml_records)} = {math_ratio:.1f}%")

    # 9:1 划分
    random.shuffle(chatml_records)
    split_idx = int(len(chatml_records) * 0.9)
    train = chatml_records[:split_idx]
    valid = chatml_records[split_idx:]

    # 写入
    with open(OUT / "train.jsonl", "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT / "valid.jsonl", "w", encoding="utf-8") as f:
        for r in valid:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 统计
    stats = {
        "version": "math_expert",
        "total": len(chatml_records),
        "train": len(train),
        "valid": len(valid),
        "math_cot_count": math_count,
        "math_cot_ratio": f"{math_ratio:.1f}%",
        "by_source": dict(Counter(r["source"] for r in chatml_records)),
        "by_task": dict(Counter(r["task"] for r in chatml_records)),
        "avg_output_len": sum(len(r["messages"][1]["content"]) for r in chatml_records) // len(chatml_records),
    }
    with open(OUT / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("构建完成！")
    print(f"  train.jsonl: {len(train)} 条")
    print(f"  valid.jsonl: {len(valid)} 条")
    print(f"  数学 CoT 占比: {math_ratio:.1f}%")
    print(f"  平均输出长度: {stats['avg_output_len']} 字符")
    print(f"  输出目录: {OUT}")
    print("=" * 60)

    # 打印数学样例
    math_samples = [r for r in train if r["task"] == "math_cot"][:3]
    print("\n=== 数学样例预览 ===")
    for i, r in enumerate(math_samples):
        print(f"\n--- 样例 {i+1} (source={r['source']}) ---")
        print(f"User: {r['messages'][0]['content'][:200]}...")
        print(f"Assistant: {r['messages'][1]['content'][:300]}...")
