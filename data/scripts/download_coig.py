# -*- coding: utf-8 -*-
"""下载 COIG-CQIA 教育相关 subset（exam/zhihu/wiki/segmentfault/coig_pc/human_value/logi_qa）"""
import os, time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from datasets import load_dataset

# 以脚本位置定位 data/raw/zh/coig_cqia/，避免硬编码绝对路径
ROOT = Path(__file__).resolve().parents[1] / "raw" / "zh" / "coig_cqia"
ROOT.mkdir(parents=True, exist_ok=True)

# 对教育场景最有价值的 subset
SUBSETS = ["exam", "coig_pc", "human_value", "logi_qa", "segmentfault",
           "wiki", "wikihow", "zhihu", "douban", "ruozhiba", "finance",
           "chinese_traditional", "xhs"]

ok, fail = [], []
for sub in SUBSETS:
    out = ROOT / f"{sub}.parquet"
    if out.exists():
        print(f"[SKIP] {sub}", flush=True)
        ok.append(sub)
        continue
    t0 = time.time()
    try:
        ds = load_dataset("m-a-p/COIG-CQIA", sub, split="train")
        ds.to_parquet(str(out))
        print(f"[ OK ] {sub} rows={len(ds)} ({time.time()-t0:.1f}s)", flush=True)
        ok.append(sub)
    except Exception as e:
        print(f"[ERR ] {sub}: {e}", flush=True)
        fail.append(sub)

if len(ok) >= 10:
    (ROOT / ".done").write_text(f"ok {time.time():.0f}", encoding="utf-8")

print(f"\n=== COIG-CQIA SUMMARY ===\nOK ({len(ok)}): {ok}\nFAIL ({len(fail)}): {fail}")
