# -*- coding: utf-8 -*-
"""
MiniCPM5-1B SFT 数据构建器 — 中文作文批改专家版（增强版）

设计目标：
  培养模型的"作文教练"能力：
    1. 识别问题：错别字、病句、语法、逻辑
    2. 给出修改：润色、改写、优化
    3. 解释原因：为什么这样改、写作技巧讲解
    4. 写作指导：构思、大纲、描写、修辞、表达

数据分层（针对 1B 模型）：
  L1 批改核心 (40%)：直接错字/病句/润色/修改任务
  L2 写作指导 (30%)：写作技巧、续写、赏析、文言素材
  L3 中文底座 (30%)：通用中文理解 + 多轮对话

输出：
  data/sft_zh_write/train.jsonl
  data/sft_zh_write/valid.jsonl
  data/sft_zh_write/stats.json
"""
import os, json, random, re
from pathlib import Path
from collections import Counter
import pandas as pd

# 以脚本位置定位 data/ 目录，避免硬编码绝对路径（本仓库与 MiniCPM5 仓库目录不同）
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
OUT = ROOT / "sft_zh_write"
OUT.mkdir(parents=True, exist_ok=True)

random.seed(42)

# ============================================================
# 关键词分级
# ============================================================

# L1: 批改/编辑（直接操作文本）
EDITING_KW = ["批改", "润色", "病句", "错别字", "语法错误", "修改建议", "改写",
              "修改", "编辑", "校对", "纠正", "改正"]

# L2: 写作指导（方法论、技巧、赏析）
WRITING_GUIDE_KW = ["写作技巧", "如何写", "怎么写", "写作方法", "写作建议",
                    "构思", "大纲", "开头", "结尾", "描写", "修辞", "表达",
                    "续写", "仿写", "扩写", "缩写", "赏析", "分析", "评价",
                    "情感", "主题", "立意", "结构", "段落安排"]

def classify_text(text):
    """分类文本类型"""
    for kw in EDITING_KW:
        if kw in text:
            return "editing"
    for kw in WRITING_GUIDE_KW:
        if kw in text:
            return "writing_guide"
    return None

# ============================================================
# L1: 批改核心（Belle editing）
# ============================================================

def from_belle_editing(n=10000):
    """从 Belle 中筛选批改/编辑类样本"""
    out = []
    seen = set()

    for file in ["0.5m", "1m"]:
        path = RAW / f"zh/belle_{file}/Belle_open_source_{file.replace('m','M')}.json"
        records = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    records.append(json.loads(line))
                except:
                    continue
        random.shuffle(records)

        for r in records:
            text = r["instruction"] + " " + r.get("input", "")
            if classify_text(text) != "editing":
                continue

            key = r["instruction"][:50]
            if key in seen:
                continue
            seen.add(key)

            if len(r["output"]) < 10:
                continue
            if sum(1 for c in r["instruction"] if '一' <= c <= '鿿') < 5:
                continue

            out.append({
                "instruction": r["instruction"],
                "input": r.get("input", ""),
                "output": r["output"],
                "source": "belle_editing",
                "task": "essay_editing",
            })

            if len(out) >= n:
                return out

    return out

# ============================================================
# L2: 写作指导（Belle writing_guide + COIG exam + traditional）
# ============================================================

def from_belle_writing_guide(n=8000):
    """从 Belle 中筛选写作指导类样本"""
    out = []
    seen = set()

    for file in ["0.5m", "1m"]:
        path = RAW / f"zh/belle_{file}/Belle_open_source_{file.replace('m','M')}.json"
        records = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    records.append(json.loads(line))
                except:
                    continue
        random.shuffle(records)

        for r in records:
            text = r["instruction"] + " " + r.get("input", "")
            if classify_text(text) != "writing_guide":
                continue

            key = r["instruction"][:50]
            if key in seen:
                continue
            seen.add(key)

            if len(r["output"]) < 10:
                continue
            if sum(1 for c in r["instruction"] if '一' <= c <= '鿿') < 5:
                continue

            out.append({
                "instruction": r["instruction"],
                "input": r.get("input", ""),
                "output": r["output"],
                "source": "belle_writing_guide",
                "task": "essay_writing",
            })

            if len(out) >= n:
                return out

    return out

def from_coig_exam(n=2000):
    """COIG-CQIA exam: 语文试题"""
    path = RAW / "zh/coig_cqia/exam.parquet"
    df = pd.read_parquet(path)

    # 筛选语文相关
    df_chinese = df[df["domain"].apply(lambda x: any("语文" in str(d) for d in x) if x is not None else False)]
    df_chinese = df_chinese.sample(n=min(n, len(df_chinese)), random_state=42)

    out = []
    for _, r in df_chinese.iterrows():
        out.append({
            "instruction": r["instruction"],
            "input": r.get("input", ""),
            "output": r["output"],
            "source": "coig_exam_chinese",
            "task": "essay_writing",
        })
    return out

def from_coig_traditional(n=1000):
    """COIG-CQIA chinese_traditional: 文言文、成语、诗词"""
    path = RAW / "zh/coig_cqia/chinese_traditional.parquet"
    df = pd.read_parquet(path)
    df = df.sample(n=min(n, len(df)), random_state=42)

    out = []
    for _, r in df.iterrows():
        out.append({
            "instruction": r["instruction"],
            "input": r.get("input", ""),
            "output": r["output"],
            "source": "coig_traditional",
            "task": "essay_material",
        })
    return out

# ============================================================
# L3: 中文底座
# ============================================================

def from_belle_general(n=4000):
    """Belle 通用中文（排除已选的 editing + writing_guide）"""
    out = []
    seen = set()

    path = RAW / "zh/belle_0.5m/Belle_open_source_0.5M.json"
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except:
                continue
    random.shuffle(records)

    for r in records:
        text = r["instruction"] + " " + r.get("input", "")
        if classify_text(text):
            continue

        key = r["instruction"][:50]
        if key in seen:
            continue
        seen.add(key)

        if len(r["output"]) < 10:
            continue
        if sum(1 for c in r["instruction"] if '一' <= c <= '鿿') < 5:
            continue

        out.append({
            "instruction": r["instruction"],
            "input": r.get("input", ""),
            "output": r["output"],
            "source": "belle_general",
            "task": "zh_general",
        })

        if len(out) >= n:
            break

    return out

def from_coig_wiki(n=1500):
    """COIG-CQIA wiki: 百科知识"""
    path = RAW / "zh/coig_cqia/wiki.parquet"
    df = pd.read_parquet(path)
    df = df.sample(n=min(n, len(df)), random_state=42)

    out = []
    for _, r in df.iterrows():
        out.append({
            "instruction": r["instruction"],
            "input": r.get("input", ""),
            "output": r["output"],
            "source": "coig_wiki",
            "task": "zh_general",
        })
    return out

def from_sharegpt_zh(n=2000):
    """ShareGPT 中文对话"""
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
                        human = first.get("human", "")
                        if sum(1 for c in human if '一' <= c <= '鿿') < 5:
                            continue
                        out.append({
                            "instruction": human,
                            "input": "",
                            "output": first.get("assistant", ""),
                            "source": "sharegpt_zh",
                            "task": "zh_dialogue",
                        })
                except:
                    continue
                if len(out) >= n:
                    return out
    return out

def from_oasst1_zh(n=1000):
    """OASST1 中文对话"""
    df = pd.read_parquet(RAW / "tutor/oasst1/data/train-00000-of-00001-b42a775f407cee45.parquet")
    df_zh = df[df["lang"] == "zh"]
    df_q = df_zh[df_zh["role"] == "prompter"]
    df_a = df_zh[(df_zh["role"] == "assistant") & (df_zh["rank"] == 0)]

    pairs = []
    a_by_parent = df_a.groupby("parent_id").first()
    for _, q in df_q.iterrows():
        if q["message_id"] in a_by_parent.index:
            a = a_by_parent.loc[q["message_id"]]
            pairs.append({
                "instruction": q["text"],
                "input": "",
                "output": a["text"],
                "source": "oasst1_zh",
                "task": "zh_dialogue",
            })
        if len(pairs) >= n:
            break
    return pairs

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
    print("MiniCPM5-1B SFT 数据构建 — 中文作文批改专家版（增强版）")
    print("=" * 60)

    all_records = []

    # L1: 批改核心 (~10k, 40%)
    print("\n[L1] Belle 批改类...")
    editing = from_belle_editing(10000)
    all_records += editing
    print(f"      +{len(editing)}")

    # L2: 写作指导 (~8k, 30%)
    print("[L2] Belle 写作指导类...")
    writing = from_belle_writing_guide(8000)
    all_records += writing
    print(f"      +{len(writing)}")

    print("[L2] COIG-CQIA exam 语文题...")
    exam = from_coig_exam(2000)
    all_records += exam
    print(f"      +{len(exam)}")

    print("[L2] COIG-CQIA 文言/成语/诗词...")
    trad = from_coig_traditional(1000)
    all_records += trad
    print(f"      +{len(trad)}")

    # L3: 中文底座 (~8k, 30%)
    print("[L3] Belle 通用中文...")
    belle = from_belle_general(4000)
    all_records += belle
    print(f"      +{len(belle)}")

    print("[L3] COIG-CQIA wiki...")
    wiki = from_coig_wiki(1500)
    all_records += wiki
    print(f"      +{len(wiki)}")

    print("[L3] ShareGPT 中文对话...")
    sharegpt = from_sharegpt_zh(2000)
    all_records += sharegpt
    print(f"      +{len(sharegpt)}")

    print("[L3] OASST1 中文对话...")
    oasst = from_oasst1_zh(1000)
    all_records += oasst
    print(f"      +{len(oasst)}")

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

    # 验证任务分布
    task_counter = Counter(r["task"] for r in chatml_records)
    total = len(chatml_records)
    print(f"\n任务分布:")
    for task, count in task_counter.most_common():
        print(f"  {task:20s}: {count:6d} ({count/total*100:.1f}%)")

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
    editing_count = task_counter.get('essay_editing', 0)
    writing_count = task_counter.get('essay_writing', 0) + task_counter.get('essay_material', 0)
    stats = {
        "version": "zh_essay_editing_enhanced",
        "total": total,
        "train": len(train),
        "valid": len(valid),
        "by_source": dict(Counter(r["source"] for r in chatml_records)),
        "by_task": dict(task_counter),
        "avg_output_len": sum(len(r["messages"][1]["content"]) for r in chatml_records) // total,
        "editing_ratio": f"{editing_count/total*100:.1f}%",
        "writing_ratio": f"{writing_count/total*100:.1f}%",
    }
    with open(OUT / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("构建完成！")
    print(f"  train.jsonl: {len(train)} 条")
    print(f"  valid.jsonl: {len(valid)} 条")
    print(f"  批改核心占比: {stats['editing_ratio']}")
    print(f"  写作指导占比: {stats['writing_ratio']}")
    print(f"  平均输出长度: {stats['avg_output_len']} 字符")
    print(f"  输出目录: {OUT}")
    print("=" * 60)

    # 打印样例
    print("\n=== 批改样例 ===")
    editing_samples = [r for r in train if r["task"] == "essay_editing"][:2]
    for i, r in enumerate(editing_samples):
        print(f"\n--- 样例 {i+1} ---")
        print(f"User: {r['messages'][0]['content'][:200]}...")
        print(f"Assistant: {r['messages'][1]['content'][:200]}...")

    print("\n=== 写作指导样例 ===")
    writing_samples = [r for r in train if r["task"] == "essay_writing"][:2]
    for i, r in enumerate(writing_samples):
        print(f"\n--- 样例 {i+1} ---")
        print(f"User: {r['messages'][0]['content'][:200]}...")
        print(f"Assistant: {r['messages'][1]['content'][:200]}...")
