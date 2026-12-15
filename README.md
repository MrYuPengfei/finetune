# MiniCPM5-1B 微调实验仓库

本仓库围绕 **MiniCPM5-1B** 的教育领域监督微调（SFT）展开，记录从语料构建、参数高效微调方法调研、受控对照实验，到独立评测与 GGUF 部署验证的完整链路。

当前主线任务是 **数学解题专家微调**：在相同基座、子集、模板和评测口径下，比较全参数微调（FFT）、LoRA、QLoRA、瓶颈 Adapter 与 Prompt Tuning 的效果、成本和工程约束。

## 1. 当前结论速览

### 1.1 受控 pilot（GSM8K test 前 200 题）

| 方法 | 准确率 | 相对基座 | 备注 |
|---|---:|---:|---|
| 原始基座 | 39.00% | — | 82.00% 回答在 512 token 处截断 |
| FFT | 54.00% | +15.00 pp | 显存与单任务存储成本最高 |
| LoRA | 55.00% | +16.00 pp | BF16 LoRA，推荐默认基线 |
| 原生瓶颈 Adapter | 56.50%* | +17.50 pp* | 评测元数据指向已不存在的另一权重路径，不能直接归因于现存训练 Run |
| QLoRA | 48.00% | +9.00 pp | 分页优化器重训版；显存更低，但在本题集弱于 BF16 方法 |

\* Adapter 的 56.50% 与相对基座增量来自 `math-adapter-houlsby-eval-v1` 的既有评测报告；该报告引用的 `11da7673…` 权重目录已不存在，与现存训练 Run 的 `5f5ae934…` 权重不同。此处保留历史记录，不把它作为现存 Adapter 的已验证成绩，详见 [Adapter 实验文档](doc/experiments/task_1_adapter_math.md) 第 7.1 节。

这些 pilot 使用同一份 2,048 条训练子集、256 条验证集、`max_length=384`、1 epoch、有效 batch 8 和 seed 42；FFT / LoRA / Adapter 使用 Adafactor，QLoRA 使用 `paged_adamw_8bit` 分页优化器，BF16（QLoRA 为 4-bit 基座 + BF16 compute）。绝对数值只对应前 200 题子集。

### 1.2 全量 LoRA

完整 3 epoch LoRA 实验在 GSM8K test 全部 1,319 题上将准确率从 43.59% 提升至 56.71%（+13.12 pp）。其配置与 pilot 不同（41,957 训练样本、3 epoch、有效 batch 32、`r=32`、`max_length=2048`），因此不能与 pilot 数值直接比较。

### 1.3 部署验证

- pilot LoRA adapter 已合并为独立全权重模型，并导出未量化 F16 GGUF；已用 llama.cpp 实际加载和对照生成。
- 瓶颈 Adapter 的 GGUF 仅包含主干与训练后 RMSNorm，不包含 192 个 Adapter 投影张量，不等价于 56.50% 的 Adapter 结果。
- 旧 QLoRA adapter 已合并到原始 BF16 基座并导出 F16 GGUF；该 GGUF 不含 NF4 基座，且不是新分页优化器 run 的部署产物。新 QLoRA 评测时仍需同时保留 4-bit 基座和对应 adapter。

## 2. 目录结构

```text
.
├── README.md                     # 本文件
├── requirements.txt              # 训练、评测、数据处理依赖
├── .gitmodules                   # MiniCPM / ForgeTrain 等参考仓库
├── data/                         # 原始数据、SFT 数据与构建脚本
│   ├── README.md
│   ├── raw/                      # HuggingFace 镜像下载的原始数据
│   ├── scripts/                  # download_*.py 与 build_sft*.py
│   ├── sft/                      # 通用教育版 SFT
│   ├── sft_math/                 # 数学专精版 SFT
│   ├── sft_zh_write/             # 中文作文批改版 SFT
│   └── model/                    # 本地 MiniCPM5-1B 基座（不入库）
├── experiments/task_1/           # 主实验：脚本、配置、指标与产物
│   ├── README.md
│   ├── configs/                  # FFT / LoRA / Adapter / QLoRA 配置
│   ├── scripts/                  # 训练、评测、合并、GGUF 与验证脚本
│   ├── FFT/ LoRA/ Adapter/ QLoRA/ Prompt_Tuning/
│   └── Evaluation/               # 评测汇总与逐题预测
├── doc/
│   ├── experiments/              # 各实验与 GGUF 文档
│   ├── research-by-ai/           # 微调方法调研
│   ├── note/                     # 调研笔记
│   └── ref-pdf/                  # 论文 PDF
├── charts/                       # 图表资源
├── draft/                        # 草稿
└── ref-git/                      # Git submodules（参考代码）
```

默认入库脚本与文档；`configs/*.json`、实验 summary JSON、模型权重、adapter、checkpoint、日志、逐题预测和 GGUF 均由 `.gitignore` 排除（实验 JSON 匹配 `experiments/**/*.json`）。配置与 summary 报告仍保存在本地，可供复现和文档核验，但当前未进入 Git 跟踪。详见 [experiments/task_1/README.md](experiments/task_1/README.md) 第 2 节。

## 3. 数据

已构建三套 `messages` 格式 SFT JSONL（训练时按 MiniCPM ChatML 模板渲染）：

| 数据集 | 训练集 | 验证集 | 主要用途 |
|---|---:|---:|---|
| 通用教育版 `data/sft/` | 47,303 | 5,256 | 通用教育助手 |
| 数学专精版 `data/sft_math/` | 41,984 | 4,665 | 数学/理科解题专家 |
| 中文作文批改版 `data/sft_zh_write/` | 24,849 | 2,762 | 中文作文教练 |

数学专精 pilot 实际使用过滤后的 2,048 条训练子集与 256 条验证子集，子集 SHA-256 为 `ac6f13d90f4234dca75dc5580f17b16dd80b21f020b4bc0ba95b74f4eda86746`。

数据说明：

- [语料库总览](data/README.md)
- [数学专精版](data/sft_math/README_MATH.md)
- [中文作文批改版](data/sft_zh_write/README_ZH_WRITE.md)

重建数据：

```powershell
python data/scripts/build_sft.py
python data/scripts/build_sft_math.py
python data/scripts/build_sft_zh_write.py
```

## 4. 环境

依赖见 [requirements.txt](requirements.txt)：

- PyTorch ≥ 2.11
- Transformers 5.x
- TRL ≥ 0.21
- PEFT ≥ 0.13
- Accelerate
- bitsandbytes（QLoRA 必需）
- Datasets、HuggingFace Hub、pandas
- TensorBoard

本机验证环境：Windows 11、RTX 4060 Laptop GPU 8 GB、Python 3.14.2、PyTorch 2.15.0+cu134、Transformers 5.22.1、TRL 1.19.0、PEFT 0.14.0、bitsandbytes 0.50.2。

QLoRA 必须使用含 `bitsandbytes` 的虚拟环境。本机命令使用：

```powershell
D:/VMwareShareFolder/venv-pytorch/Scripts/python.exe
```

准备参考仓库：

```powershell
git submodule update --init --recursive
```

## 5. 快速复现

以下命令从项目根目录运行。统一训练入口默认拒绝写入非空 run 目录；早期训练脚本并不全部采用这一保护，统一评测也允许通过 `--overwrite` 显式覆盖同 label 预测。重跑请使用新 run id，不要删除或覆盖历史产物。

### 5.1 受控 pilot 训练

```powershell
# FFT
python experiments/task_1/scripts/train_sft.py --config experiments/task_1/configs/fft_math_pilot.json

# LoRA
python experiments/task_1/scripts/train_sft.py --config experiments/task_1/configs/lora_math_pilot.json

# 原生瓶颈 Adapter
python experiments/task_1/scripts/train_adapter_sft.py --config experiments/task_1/configs/adapter_math_pilot.json

# QLoRA（使用含 bitsandbytes 的环境）
D:/VMwareShareFolder/venv-pytorch/Scripts/python.exe -u experiments/task_1/scripts/train_qlora.py `
  --config experiments/task_1/configs/qlora_math_pilot.json `
  --override run_id=math-qlora-paged-v1 `
  --override optimizer=paged_adamw_8bit
```

### 5.2 GSM8K 评测

```powershell
python experiments/task_1/scripts/evaluate_gsm8k.py --run-id <eval-run-id> --method base

python experiments/task_1/scripts/evaluate_gsm8k.py --run-id <eval-run-id> --method fft `
  --tuned-model experiments/task_1/FFT/tuning/<run-id>

python experiments/task_1/scripts/evaluate_gsm8k.py --run-id <eval-run-id> --method lora `
  --adapter experiments/task_1/LoRA/tuning/<run-id>

python experiments/task_1/scripts/evaluate_gsm8k.py --run-id <eval-run-id> --method adapter `
  --adapter experiments/task_1/Adapter/tuning/<run-id>

D:/VMwareShareFolder/venv-pytorch/Scripts/python.exe -u experiments/task_1/scripts/evaluate_gsm8k.py `
  --run-id <eval-run-id> --method qlora `
  --adapter experiments/task_1/QLoRA/tuning/<run-id>
```

统一评测使用相同 Prompt、贪心解码、`max_new_tokens=512` 和答案抽取规则；前 200 题评测加 `--max-samples 200 --max-new-tokens 512`。

### 5.3 LoRA 合并与 GGUF

```powershell
python experiments/task_1/scripts/merge_lora.py --run-id math-lora-bf16-pilot-v1
python experiments/task_1/scripts/convert_to_gguf.py --run-id math-lora-bf16-pilot-v1 --outtype f16
python experiments/task_1/scripts/verify_gguf_llamacpp.py --run-id math-lora-bf16-pilot-v1 --threads 8
```

## 6. 文档索引

### 方法调研

- [PEFT 研究综述：从结构插件到表示编辑](doc/research-by-ai/peft.research.by-AI.md)
- [微调总览与全参数微调](doc/research-by-ai/finetune.method.md)
- [LoRA / QLoRA](doc/research-by-ai/lora.method.md)
- [瓶颈 Adapter](doc/research-by-ai/adapter.method.md)
- [LoRA 类参数高效微调调研笔记](doc/note/LoRA类参数高效微调方案调研.md)

### 实验记录

- [FFT 数学解题实验](doc/experiments/task_1_fft_math.md)
- [LoRA 数学解题实验](doc/experiments/task_1_lora_math.md)
- [QLoRA 数学解题实验](doc/experiments/task_1_qlora_math.md)
- [瓶颈 Adapter 数学解题实验](doc/experiments/task_1_adapter_math.md)
- [Prompt Tuning 实验](doc/experiments/task_1_prompt_math.md)
- [LoRA 合并与 GGUF 导出](doc/experiments/task_1_lora_merge_gguf.md)
- [Adapter 主干 GGUF 验证](doc/experiments/task_1_adapter_gguf.md)

### 实验目录说明

- [experiments/task_1/README.md](experiments/task_1/README.md)
- [PEFT 四类效率统一报告](doc/experiments/task_1_peft_efficiency.md)

## 7. 使用注意

1. 基座必须使用原始未量化 BF16 权重；训练与评测脚本会拒绝包含 GGUF 转换标记或 `quantization_config` 的模型目录。QLoRA 的 4-bit 量化在训练脚本内完成，输入仍是原始权重。
2. 所有实验结论均对应固定随机种子 42 的单次运行；小规模配对差异不应直接解释为统计显著优势。
3. `evaluate_gsm8k.py` 的答案抽取面向 GSM8K 最终数值答案，不评价推理链每一步。
4. 第三方 AdapterHub / `adapters` 路线因 Transformers 5.x 不兼容和 KV cache 生成退化已取消，相关旧产物不参与结论。
5. bitsandbytes 在本机 CUDA 13.4 环境下会回退加载 CUDA 13.2 内核；训练和评测已验证成功，但属于环境风险。
6. 方法比较应区分参数效率、训练效率、推理效率与数据效率；统一口径和限制见 [PEFT 四类效率统一报告](doc/experiments/task_1_peft_efficiency.md)。
