# -*- coding: utf-8 -*-
"""
补漏下载脚本：处理 download_corpus.py 失败/中断的数据集。
策略：用 datasets.load_dataset 下载并落盘为 parquet，绕过 snapshot_download 的 lock 问题。
"""
import os, sys, json, time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from datasets import load_dataset

# 以脚本位置定位 data/raw/，避免硬编码绝对路径
ROOT = Path(__file__).resolve().parents[1] / "raw"
ROOT.mkdir(parents=True, exist_ok=True)

TASKS = [
    # (repo_id, subset, split, local_subdir, sample_size)
    # sample_size: None=全量, int=随机抽样条数

    # === 1. Math ===
    ("EleutherAI/hendrycks_math", None, "train", "math/MATH_competition", None),

    # === 2. Language ===
    ("openlanguagedata/flores_plus", None, "dev", "lang/flores", None),

    # === 3. GEC (语法纠错) - 用公开替代 ===
    # snats/wi_locness 401, 尝试 williamliang 或其他
    ("williamliang/wi_locness", None, "train", "lang/wi_locness_gec", None),

    # === 4. 中文 - 续传中断的 ===
    # sharegpt_90k: 下到 19/29 中断，重新下
    ("shareAI/ShareGPT-Chinese-English-90k", None, "train", "zh/sharegpt_90k", None),
    # coig_cqia: 下到 35/51 中断，重新下
    ("m-a-p/COIG-CQIA", None, "train", "zh/coig_cqia", None),
]

def download(repo_id, subset, split, sub, sample_size):
    dst = ROOT / sub
    dst.mkdir(parents=True, exist_ok=True)
    marker = dst / ".done"
    if marker.exists():
        print(f"[SKIP] {repo_id} -> {sub}", flush=True)
        return True
    print(f"\n[GET ] {repo_id} ({split}) -> {sub}", flush=True)
    t0 = time.time()
    try:
        ds = load_dataset(repo_id, subset, split=split, trust_remote_code=True)
        if sample_size and len(ds) > sample_size:
            ds = ds.shuffle(seed=42).select(range(sample_size))
            print(f"      sampled {sample_size}/{len(ds)}", flush=True)
        out = dst / "data.parquet"
        ds.to_parquet(str(out))
        marker.write_text(f"ok {time.time():.0f} rows={len(ds)}", encoding="utf-8")
        print(f"[ OK ] {repo_id} ({time.time()-t0:.1f}s) rows={len(ds)}", flush=True)
        return True
    except Exception as e:
        print(f"[ERR ] {repo_id}: {e}", flush=True)
        return False

if __name__ == "__main__":
    ok, fail = [], []
    for repo_id, subset, split, sub, ss in TASKS:
        good = download(repo_id, subset, split, sub, ss)
        (ok if good else fail).append(repo_id)
    print(f"\n=== SUMMARY ===")
    print(f"OK  ({len(ok)}): {ok}")
    print(f"FAIL({len(fail)}): {fail}")
