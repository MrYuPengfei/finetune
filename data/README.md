# MiniCPM5 SFT 语料库总览

本目录用于存放为 **MiniCPM5-1B** 微调（SFT）准备的语料。所有原始数据通过
`data/scripts/download_*.py` 从 HuggingFace 镜像 `https://hf-mirror.com` 拉取。

> 本文只描述当前工作区中实际存在的文件与统计。原始数据集的许可证、使用限制和引用要求以各 `data/raw/**/README.md` 与上游仓库为准；本地副本可能与上游当前版本不同，需以本地数据为准复核。

## 下载状态（2026-12-07）

已成功 12 个数据集，原始文件总大小 4,281,346,032 字节（约 3.99 GiB）。

| 类别 | 数据集 | 本地大小（MiB） | 路径 | 本地许可证信息 |
|---|---|---:|---|---|
| Math | MetaMathQA (395k CoT) | 377.3 | `math/MetaMathQA/` | 上游卡片标注 MIT |
| Math | GSM8K | 5.6 | `math/gsm8k/` | 上游卡片标注 MIT |
| Math | MATH (EleutherAI 7 subset) | 2.8 | `math/MATH_competition/` | 本地无 README/license，待复核 |
| Lang | OPUS-100 en-zh | 136.9 | `lang/opus-100/` | 上游卡片为 `unknown` |
| Lang | CommonGen | 3.3 | `lang/common_gen/` | 上游卡片标注 MIT |
| Tutor | Dolly-15k | 12.5 | `tutor/dolly_15k/` | CC BY-SA 3.0，含 Wikipedia 来源要求 |
| Tutor | Alpaca-GPT4 | 46.2 | `tutor/alpaca_gpt4/` | CC BY-NC 4.0，非商业 |
| Tutor | OpenAssistant oasst1 | 220.8 | `tutor/oasst1/` | Apache-2.0 |
| 中文 | Belle 0.5M | 272.8 | `zh/belle_0.5m/` | GPL-3.0，且上游声明仅研究用途 |
| 中文 | Belle 1M | 436.5 | `zh/belle_1m/` | GPL-3.0，且上游声明仅研究用途 |
| 中文 | ShareGPT 中英 90k | 2,243.3 | `zh/sharegpt_90k/` | 根卡片标注 Apache-2.0；子目录无 license 字段 |
| 中文 | COIG-CQIA (13 subset) | 324.6 | `zh/coig_cqia/` | 上游卡片为 `More Information Needed` |

**未获取 2 类**（详见 `data/raw/lang/UNAVAILABLE.md`）：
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
├── sft/                        # 通用教育版 SFT（训练集 47,303 条）
├── sft_math/                   # 数学专精版 SFT（训练集 41,984 条，数学占 71.3%）
└── sft_zh_write/               # 中文作文批改版 SFT（训练集 24,849 条）
```

## SFT 数据构建（2026-12-07）

已生成三个版本，适配不同训练目标：

### 版本对比

| 维度 | 通用教育版 `sft/` | 数学专精版 `sft_math/` | 中文作文批改版 `sft_zh_write/` |
|---|---|---|---|
| **总样本** | 52,559 | 46,649 | 27,611 |
| **训练集** | 47,303 | 41,984 | 24,849 |
| **验证集** | 5,256 | 4,665 | 2,762 |
| **核心任务占比** | 数学 31.0% | 数学 **71.3%** | 批改+写作 **66.7%**；含素材为 **70.3%** |
| **数学样本量** | 16,308 | **33,256** | — |
| **批改/写作样本** | 少量 | 无 | **18,421** |
| **`zh_general` 任务占比** | 29.5% | 11.8% | 19.9% |
| **含至少 5 个汉字的 instruction** | 44.1% | 16.0% | **99.8%** |
| **MATH 难度** | Level 1-3 | Level 1-5（另 2 条等级缺失） | — |
| **适用场景** | 通用教学助手 | 数学/理科解题助手 | 中文作文辅导 |

“中文占比”必须明确口径：`zh_general` 是任务标签占比；含至少 5 个汉字的 instruction 是文本字符口径，两者不能互换。作文版来源均为中文数据集，但没有单独的 `zh_general` 标签。

### 详细文档

- 通用版：见下方说明
- 数学专精版：**`data/sft_math/README_MATH.md`**（另含 4096 token 续训筛选子集 `long_4096/`）
- 中文作文批改版：**`data/sft_zh_write/README_ZH_WRITE.md`**

### 划分方式与限制

三个 SFT 版本均按记录随机洗牌后以 9:1 划分训练集和验证集，构建脚本未按 instruction 或原始题做分组去重。因此 `valid.jsonl` 不是严格意义上的无重叠留出集：

| 数据集 | 验证集中与训练集共享 instruction 的记录数 | 占验证集比例 |
|---|---:|---:|
| `sft` | 437 | 8.3% |
| `sft_math` | 1,239 | 26.6% |
| `sft_zh_write` | 5 | 0.2% |

实验训练脚本已在 Prompt Tuning 等流程中对数学验证集做共享 Prompt 过滤，但不能据此推断其它版本也已去重。需要严格验证时，应先按 instruction/原始题去重后再划分。`valid.jsonl` 用于本地诊断；独立基准应使用原始数据集的 test split，例如 GSM8K test 1,319 题。

### 任务分布（通用版）

| 任务类型 | 条数 | 说明 |
|---|---|---|
| `math_cot` | 16,308 | 数学解题（含 CoT 推理） |
| `zh_general` | 15,498 | 中文通用指令 |
| `general_qa` | 7,944 | 英文通用问答 |
| `dialogue` | 2,994 | 从 OASST1 根节点抽取的单轮问答 |
| `zh_dialogue` | 2,954 | 中文对话 |
| `translate_zh2en` | 2,490 | 中译英 |
| `translate_en2zh` | 2,371 | 英译中 |
| `concept_to_sentence` | 2,000 | 概念造句 |

### 格式

三版本统一为 `messages` / `source` / `task` 字段的 JSONL；每条样本为单轮 `user` → `assistant`。文件中不包含 `<|im_start|>` / `<|im_end|>` 文本，ChatML 标记由训练时的模板渲染。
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

### 主要过滤规则

构建脚本的公共过滤条件为：原始 output 长度小于 5、instruction 长度小于 3，或 instruction + input + output 超过 8,000 字符时丢弃；`to_chatml` 阶段会做 `strip()`。各来源另有类别、长度、关键词和语言筛选规则，详见对应 `build_sft*.py`。由于长度检查发生在 `strip()` 之前，原始字段含空格时，最终输出可能少于 5 个字符。

当前原始数据没有统一的 revision/SHA-256 manifest，只有下载日志与 `.done` 标记；下载版本和完整性不能仅凭本 README 复核。若发布或共享派生数据，应先补齐来源、版本、哈希和许可证清单。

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
3. **评估**：用 `valid.jsonl` 做本地验证；独立基准应显式使用原始数据集的 test split，不能将两者混称
4. **调优**：根据评估结果调整任务配比（修改 `build_sft*.py` 中的采样参数）
