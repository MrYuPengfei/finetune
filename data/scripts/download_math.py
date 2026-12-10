# -*- coding: utf-8 -*-
"""下载 MATH 数据集（7 个 subset 全量，合并到一个目录）"""
import os, time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from datasets import load_dataset

# 以脚本位置定位 data/raw/math/MATH_competition/，避免硬编码绝对路径
ROOT = Path(__file__).resolve().parents[1] / "raw" / "math" / "MATH_competition"
ROOT.mkdir(parents=True, exist_ok=True)

SUBSETS = ["algebra", "counting_and_probability", "geometry",
           "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]

ok, fail = [], []
for sub in SUBSETS:
    out = ROOT / f"{sub}.parquet"
    if out.exists():
        print(f"[SKIP] {sub}", flush=True)
        ok.append(sub)
        continue
    t0 = time.time()
    try:
        ds = load_dataset("EleutherAI/hendrycks_math", sub, split="train")
        ds.to_parquet(str(out))
        print(f"[ OK ] {sub} rows={len(ds)} ({time.time()-t0:.1f}s)", flush=True)
        ok.append(sub)
    except Exception as e:
        print(f"[ERR ] {sub}: {e}", flush=True)
        fail.append(sub)

if len(ok) == len(SUBSETS):
    (ROOT / ".done").write_text(f"ok {time.time():.0f}", encoding="utf-8")

print(f"\n=== MATH SUMMARY ===\nOK: {ok}\nFAIL: {fail}")
