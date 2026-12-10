# -*- coding: utf-8 -*-
"""
批量下载 MiniCPM5 SFT 语料到 data/raw/<name>/。
策略：
  - 优先用 snapshot_download 拉原始文件（保留 repo 结构）
  - 失败时回退到 datasets.load_dataset 存 parquet
  - 全程走 hf-mirror，断点续传 + 文件级 resume
"""
import os, sys, json, traceback, time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import snapshot_download, list_repo_files
from huggingface_hub.utils import HfHubHTTPError

# 以脚本位置定位 data/raw/，避免硬编码绝对路径
ROOT = Path(__file__).resolve().parents[1] / "raw"
ROOT.mkdir(parents=True, exist_ok=True)

# (id, repo_type, local_subdir, allow_patterns)
TASKS = [
    # === 1. Math & Science (CoT) ===
    ("meta-math/MetaMathQA",       "dataset", "math/MetaMathQA",       None),
    ("openai/gsm8k",               "dataset", "math/gsm8k",            None),
    ("hendrycks/competition_math", "dataset", "math/MATH_competition", None),

    # === 2. Language learning & translation ===
    ("facebook/flores",            "dataset", "lang/flores",           None),
    ("Helsinki-NLP/opus-100",      "dataset", "lang/opus-100",         ["*en-zh*", "*zh-en*", "*.md", "*.json"]),
    ("allenai/common_gen",         "dataset", "lang/common_gen",       None),
    # EFLST 在 HF 无公开镜像，用公开 GEC 数据替代（语法纠错任务同源）
    ("liweiliang/wi_locness",      "dataset", "lang/wi_locness_gec",   None),
    ("liweiliang/fce",             "dataset", "lang/fce_gec",          None),

    # === 3. Tutoring dialogue ===
    ("databricks/databricks-dolly-15k", "dataset", "tutor/dolly_15k",  None),
    ("vicgalle/alpaca-gpt4",            "dataset", "tutor/alpaca_gpt4", None),
    ("OpenAssistant/oasst1",            "dataset", "tutor/oasst1",     None),

    # === 4. 中文教育资源 ===
    ("BelleGroup/train_0.5M_CN",        "dataset", "zh/belle_0.5m",    None),
    ("BelleGroup/train_1M_CN",          "dataset", "zh/belle_1m",      None),
    ("shareAI/ShareGPT-Chinese-English-90k", "dataset", "zh/sharegpt_90k", None),
    ("m-a-p/COIG-CQIA",                 "dataset", "zh/coig_cqia",     None),
]

def download(repo_id, repo_type, sub, allow):
    dst = ROOT / sub
    dst.mkdir(parents=True, exist_ok=True)
    marker = dst / ".done"
    if marker.exists():
        print(f"[SKIP] {repo_id} -> {sub} (already done)", flush=True)
        return True
    print(f"\n[GET ] {repo_id}  ->  {sub}", flush=True)
    t0 = time.time()
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            local_dir=str(dst),
            allow_patterns=allow,
            max_workers=8,
            resume_download=True,
        )
        marker.write_text(f"ok {time.time():.0f}", encoding="utf-8")
        print(f"[ OK ] {repo_id}  ({time.time()-t0:.1f}s)", flush=True)
        return True
    except HfHubHTTPError as e:
        print(f"[ERR ] {repo_id} http {e.response.status_code if e.response else '?'}: {e}", flush=True)
    except Exception as e:
        print(f"[ERR ] {repo_id}: {e}\n{traceback.format_exc()[:400]}", flush=True)
    return False

if __name__ == "__main__":
    only = sys.argv[1:] or None
    ok, fail = [], []
    for repo_id, rt, sub, allow in TASKS:
        if only and not any(o in repo_id or o in sub for o in only):
            continue
        good = download(repo_id, rt, sub, allow)
        (ok if good else fail).append(repo_id)
    print("\n=== SUMMARY ===")
    print(f"OK  ({len(ok)}): {ok}")
    print(f"FAIL({len(fail)}): {fail}")
