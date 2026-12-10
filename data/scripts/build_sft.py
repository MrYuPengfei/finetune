# -*- coding: utf-8 -*-
"""
MiniCPM5-1B SFT 数据构建器

设计原则（针对 1B 模型容量）：
  1. 总量控制在 50k 左右，按任务类型分层抽样
  2. Math 任务强制保留 CoT（Chain-of-Thought），教会模型"先思考再回答"
  3. 统一为 ChatML 格式（MiniCPM 推荐）
  4. 9:1 train/valid 划分
  5. 教育场景优先级：学科解题 > 概念讲解 > 教学对话 > 通用问答

输出：
  data/sft/train.jsonl   (~45k)
  data/sft/valid.jsonl   (~5k)
  data/sft/stats.json    (各源分布)
"""
import os, json, random, re
from pathlib import Path
from collections import Counter
import pandas as pd

# 以脚本位置定位 data/ 目录，避免硬编码绝对路径（本仓库与 MiniCPM5 仓库目录不同）
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
OUT = ROOT / "sft"
OUT.mkdir(parents=True, exist_ok=True)

random.seed(42)

# ============================================================
# 字段适配器：把各源的字段映射到 (instruction, input, output)
# ============================================================

def from_metamath(n=8000):
    """MetaMathQA: query/response, 已含 CoT"""
    with open(RAW / "math/MetaMathQA/MetaMathQA-395K.json", encoding="utf-8") as f:
        data = json.load(f)
    random.shuffle(data)
    out = []
    for d in data[:n]:
        # MetaMath 的 response 已经包含 "The answer is: X" 结尾，是天然的 CoT
        out.append({
            "instruction": d["query"],
            "input": "",
            "output": d["response"],
            "source": "metamath",
            "task": "math_cot",
        })
    return out

def from_gsm8k(n=5000, socratic=True):
    """GSM8K: question/answer, 含 <<...>> 计算标记和 #### 答案"""
    split = "socratic" if socratic else "main"
    df = pd.read_parquet(RAW / f"math/gsm8k/{split}/train-00000-of-00001.parquet")
    df = df.sample(n=min(n, len(df)), random_state=42)
    out = []
    for _, r in df.iterrows():
        # 清理 GSM8K 的 <<...>> 计算标记
        answer = re.sub(r"<<[^>]+>>", "", r["answer"])
        # 保留 #### 答案标记作为最终答案分隔
        answer = answer.replace("####", "\n最终答案：")
        out.append({
            "instruction": r["question"],
            "input": "",
            "output": answer.strip(),
            "source": f"gsm8k_{split}",
            "task": "math_cot",
        })
    return out

def from_math_competition(n=5000):
    """MATH: problem/solution, 高难度竞赛题，含 level"""
    out = []
    files = sorted((RAW / "math/MATH_competition").glob("*.parquet"))
    per_file = max(1, n // len(files))
    for f in files:
        df = pd.read_parquet(f)
        # 优先取 Level 1-3（适合 1B 模型）
        df_easy = df[df["level"].isin(["Level 1", "Level 2", "Level 3"])]
        df_sample = df_easy.sample(n=min(per_file, len(df_easy)), random_state=42) if len(df_easy) > 0 else df.sample(n=min(per_file, len(df)), random_state=42)
        for _, r in df_sample.iterrows():
            out.append({
                "instruction": r["problem"],
                "input": "",
                "output": r["solution"],
                "source": f"math_{f.stem}",
                "task": "math_cot",
            })
    return out

def from_opus100(n=5000):
    """OPUS-100 en-zh: 中英对译"""
    df = pd.read_parquet(RAW / "lang/opus-100/en-zh/train-00000-of-00001.parquet")
    df = df.sample(n=min(n * 2, len(df)), random_state=42)  # 取双倍，中英互译各一半
    out = []
    for i, (_, r) in enumerate(df.iterrows()):
        en = r["translation"]["en"]
        zh = r["translation"]["zh"]
        # 过滤过短/过长的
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

def from_commongen(n=2000):
    """CommonGen: concepts -> target, 概念造句"""
    df = pd.read_parquet(RAW / "lang/common_gen/data/train-00000-of-00001.parquet")
    df = df.sample(n=min(n, len(df)), random_state=42)
    out = []
    for _, r in df.iterrows():
        concepts = ", ".join(r["concepts"])
        out.append({
            "instruction": f"Use the following concepts to write a coherent sentence: {concepts}",
            "input": "",
            "output": r["target"],
            "source": "commongen",
            "task": "concept_to_sentence",
        })
    return out

def from_dolly(n=3000, edu_only=True):
    """Dolly-15k: 教育类子集（含 instruction/context/response/category）"""
    records = []
    with open(RAW / "tutor/dolly_15k/databricks-dolly-15k.jsonl", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    # 教育相关类别
    edu_cats = {"open_qa", "closed_qa", "brainstorming", "classification", "summarization"}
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

def from_alpaca_gpt4(n=5000):
    """Alpaca-GPT4: 高质量通用指令"""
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

def from_oasst1(n=3000, lang="zh"):
    """OASST1: 多轮对话树，取 root prompt + 高质量 response"""
    df = pd.read_parquet(RAW / "tutor/oasst1/data/train-00000-of-00001-b42a775f407cee45.parquet")
    # 取 rank=0 的高质量回复
    df_q = df[df["role"] == "prompter"]
    df_a = df[(df["role"] == "assistant") & (df["rank"] == 0)]
    # 简单配对：parent_id 连接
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

def from_belle(n=8000, file="0.5m"):
    """Belle: 中文指令，已是标准格式"""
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

def from_sharegpt(n=3000):
    """ShareGPT 中英对话: 取中文多轮对话的首轮"""
    out = []
    files = [
        RAW / "zh/sharegpt_90k/shareGPT/computer_zh_26k.jsonl",
        RAW / "zh/sharegpt_90k/sharegpt_jsonl/unknow_zh_38k.jsonl",
    ]
    for f in files:
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fp:
            for line in fp:
                try:
                    d = json.loads(line)
                    conv = d.get("conversation", [])
                    if len(conv) > 0:
                        first = conv[0]
                        out.append({
                            "instruction": first.get("human", ""),
                            "input": "",
                            "output": first.get("assistant", ""),
                            "source": "sharegpt",
                            "task": "zh_dialogue",
                        })
                except:
                    continue
                if len(out) >= n:
                    return out
    return out

def from_coig_cqia(n=8000):
    """COIG-CQIA: 中文多学科，优先 exam/zhihu/wiki"""
    priority = ["exam", "zhihu", "wiki", "coig_pc", "wikihow", "chinese_traditional",
                "logi_qa", "segmentfault", "human_value", "douban", "finance"]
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
    """转为 ChatML 格式，MiniCPM 推荐"""
    instruction = record["instruction"].strip()
    inp = record["input"].strip()
    output = record["output"].strip()

    # 拼接用户消息
    if inp:
        user_msg = f"{instruction}\n\n{inp}"
    else:
        user_msg = instruction

    # 数学任务加 CoT 提示
    if record.get("task") == "math_cot" and "<think>" not in output:
        # 已有 CoT 结构的不动，否则用 <think> 包裹
        if "最终答案：" in output or "\\boxed{" in output or "The answer is" in output:
            # 已有 CoT，直接用
            pass
        else:
            # 简单答案，加 think 标记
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
    print("MiniCPM5-1B SFT 数据构建")
    print("=" * 60)

    all_records = []

    # 1. Math CoT（核心，~18k）
    print("\n[1/8] MetaMathQA...")
    all_records += from_metamath(8000)
    print(f"      +8000")

    print("[2/8] GSM8K Socratic...")
    all_records += from_gsm8k(5000, socratic=True)
    print(f"      +5000")

    print("[3/8] MATH Competition...")
    all_records += from_math_competition(5000)
    print(f"      +5000")

    # 2. Language（~7k）
    print("[4/8] OPUS-100...")
    all_records += from_opus100(5000)
    print(f"      +5000")

    print("[5/8] CommonGen...")
    all_records += from_commongen(2000)
    print(f"      +2000")

    # 3. Tutoring（~11k）
    print("[6/8] Dolly / Alpaca / OASST1...")
    all_records += from_dolly(3000)
    all_records += from_alpaca_gpt4(5000)
    all_records += from_oasst1(3000)
    print(f"      +11000")

    # 4. 中文（~19k）
    print("[7/8] Belle 0.5M / 1M...")
    all_records += from_belle(5000, "0.5m")
    all_records += from_belle(5000, "1m")
    print(f"      +10000")

    print("[8/8] ShareGPT / COIG-CQIA...")
    all_records += from_sharegpt(3000)
    all_records += from_coig_cqia(6000)
    print(f"      +9000")

    print(f"\n总计原始样本: {len(all_records)}")

    # 过滤：去除空输出、过短/过长
    filtered = []
    for r in all_records:
        if not r["output"] or len(r["output"]) < 5:
            continue
        if len(r["instruction"]) < 3:
            continue
        # 过滤超长（>2048 tokens ≈ 4096 字符）
        total_len = len(r["instruction"]) + len(r["input"]) + len(r["output"])
        if total_len > 8000:
            continue
        filtered.append(r)

    print(f"过滤后样本: {len(filtered)}")

    # 转 ChatML
    chatml_records = [to_chatml(r) for r in filtered]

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
        "total": len(chatml_records),
        "train": len(train),
        "valid": len(valid),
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
    print(f"  平均输出长度: {stats['avg_output_len']} 字符")
    print(f"  输出目录: {OUT}")
    print("=" * 60)

    # 打印前 3 条样例
    print("\n=== 样例预览 ===")
    for i, r in enumerate(train[:3]):
        print(f"\n--- 样例 {i+1} (source={r['source']}, task={r['task']}) ---")
        print(f"User: {r['messages'][0]['content'][:200]}...")
        print(f"Assistant: {r['messages'][1]['content'][:200]}...")
