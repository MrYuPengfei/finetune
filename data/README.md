# MiniCPM5 SFT 语料库总览

本目录用于存放为 **MiniCPM5-1B** 微调（SFT）准备的语料。所有原始数据通过
`data/scripts/download_*.py` 从 HuggingFace 镜像 `https://hf-mirror.com` 拉取。

## 下载状态（2026-12-07）

✅ **已成功 12 个数据集，共 ~4 GB**

| 类别 | 数据集 | 大小 | 路径 |
|---|---|---|---|
| Math | MetaMathQA (395k CoT) | 378M | `math/MetaMathQA/` |
| Math | GSM8K | 5.7M | `math/gsm8k/` |
| Math | MATH (EleutherAI 7 subset) | 2.9M | `math/MATH_competition/` |
| Lang | OPUS-100 en-zh | 137M | `lang/opus-100/` |
| Lang | CommonGen | 3.4M | `lang/common_gen/` |
| Tutor | Dolly-15k | 13M | `tutor/dolly_15k/` |
| Tutor | Alpaca-GPT4 | 47M | `tutor/alpaca_gpt4/` |
| Tutor | OpenAssistant oasst1 | 221M | `tutor/oasst1/` |
| 中文 | Belle 0.5M | 273M | `zh/belle_0.5m/` |
| 中文 | Belle 1M | 437M | `zh/belle_1m/` |
| 中文 | ShareGPT 中英 90k | 2.2G | `zh/sharegpt_90k/` |
| 中文 | COIG-CQIA (13 subset) | 325M | `zh/coig_cqia/` |

⚠️ **未获取 2 类**（详见 `data/raw/lang/UNAVAILABLE.md`）：
- Flores 全系列：gated dataset
- EFLST / Wi+Locness / FCE：HF 镜像上无公开仓库

## 目录结构

```
data/
├── raw/                    # 原始下载（保留 HF 仓库原始文件结构）
│   ├── math/
│   │   ├── MetaMathQA/          meta-math/MetaMathQA     (395k CoT)
│   │   ├── gsm8k/               openai/gsm8k
│   │   └── MATH_competition/    EleutherAI/hendrycks_math (7 parquet)
│   ├── lang/
│   │   ├── opus-100/            Helsinki-NLP/opus-100 (en-zh)
│   │   ├── common_gen/          allenai/common_gen
│   │   └── UNAVAILABLE.md       # Flores/EFLST 不可获取说明
│   ├── tutor/
│   │   ├── dolly_15k/           databricks/databricks-dolly-15k
│   │   ├── alpaca_gpt4/         vicgalle/alpaca-gpt4
│   │   └── oasst1/              OpenAssistant/oasst1
│   └── zh/
│       ├── belle_0.5m/          BelleGroup/train_0.5M_CN
│       ├── belle_1m/            BelleGroup/train_1M_CN
│       ├── sharegpt_90k/        shareAI/ShareGPT-Chinese-English-90k
│       └── coig_cqia/           m-a-p/COIG-CQIA (13 subset parquet)
├── scripts/
│   ├── download_corpus.py      # 主下载脚本（snapshot_download 路径）
│   ├── download_missing.py     # 补漏（datasets API 路径）
│   ├── download_math.py        # MATH 7 subset
│   ├── download_coig.py        # COIG-CQIA 13 subset
│   ├── build_sft.py            # SFT 构建：通用教育版
│   ├── build_sft_math.py       # SFT 构建：数学专精版
│   └── build_sft_zh_write.py   # SFT 构建：中文作文批改版
├── logs/                       # 下载日志
├── sft/                        # 通用教育版 SFT（47k）
├── sft_math/                   # 数学专精版 SFT（42k，数学占 71%）
└── sft_zh_write/               # 中文作文批改版 SFT（25k，批改+写作占 70%）
```

## SFT 数据构建（2026-12-07）

✅ **已生成三个版本**，适配不同训练目标：

### 📚 版本对比

| 维度 | 通用教育版 `sft/` | 数学专精版 `sft_math/` | 中文作文批改版 `sft_zh_write/` |
|---|---|---|---|
| **总样本** | 52,559 | 46,649 | 27,611 |
| **训练集** | 47,303 | 41,984 | 24,849 |
| **验证集** | 5,256 | 4,665 | 2,762 |
| **核心任务占比** | 数学 31% | 数学 **71.3%** | 批改+写作 **70.3%** |
| **数学样本量** | 16,308 | **33,256** | — |
| **批改/写作样本** | 少量 | 无 | **18,421** |
| **中文占比** | 29% | 12% | **~85%** |
| **MATH 难度** | Level 1-3 | Level 1-5 全难度 | — |
| **适用场景** | 通用教学助手 | 数学/理科解题专家 | **中文作文教练** |

### 📖 详细文档

- 通用版：见下方说明
- 数学专精版：**`data/sft_math/README_MATH.md`**
- 中文作文批改版：**`data/sft_zh_write/README_ZH_WRITE.md`**

### 任务分布（通用版）

| 任务类型 | 条数 | 说明 |
|---|---|---|
| `math_cot` | 16,308 | 数学解题（含 CoT 推理） |
| `zh_general` | 15,498 | 中文通用指令 |
| `general_qa` | 7,944 | 英文通用问答 |
| `dialogue` | 2,994 | 多轮对话 |
| `zh_dialogue` | 2,954 | 中文对话 |
| `translate_zh2en` | 2,490 | 中译英 |
| `translate_en2zh` | 2,371 | 英译中 |
| `concept_to_sentence` | 2,000 | 概念造句 |

### 格式

三版本统一为 ChatML 格式（MiniCPM 推荐）：
```json
{
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "source": "metamath",
  "task": "math_cot"
}
```

### 构建脚本

```bash
# 通用教育版
python data/scripts/build_sft.py

# 数学专精版
python data/scripts/build_sft_math.py

# 中文作文批改专家版
python data/scripts/build_sft_zh_write.py
```

## 后续步骤

1. **选择版本**：根据训练目标选 `sft/`、`sft_math/` 或 `sft_zh_write/`
2. **训练**：使用对应目录的 `train.jsonl` 进行 SFT
3. **评估**：用 `valid.jsonl` 做验证，参考对应 README 中的评估基准
4. **调优**：根据评估结果调整任务配比（修改 `build_sft*.py` 中的采样参数）
