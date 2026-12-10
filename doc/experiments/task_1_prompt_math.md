# MiniCPM5-1B 数学解题专家 Prompt Tuning 微调实验

> **当前状态**：完整 3 epoch 训练正在执行；本文已记录实验设计、数据口径和冒烟验证，正式训练结果将在训练完成后补充。冒烟结果仅用于验证工程链路，不作为模型效果结论。

## 1. 实验概况

- **正式 Run ID**：`math-prompt-bf16-v1`
- **冒烟 Run ID**：`smoke-bf16-v1`
- **基座模型**：`openbmb/MiniCPM5-1B`
- **本地模型**：`data/model/MiniCPM5-1B`
- **训练目标**：验证输入层软提示在数学解题 SFT 中的可训练性，并观察其对逐步推理、最终答案和输出格式的影响。
- **训练方式**：TRL SFT + PEFT Prompt Tuning，冻结全部基座参数，仅训练虚拟 token 的输入嵌入，只计算 assistant 回复部分的 loss。
- **默认正式配置**：20 个虚拟 token、文本初始化、学习率 `5e-3`、3 epochs、BF16。
- **独立评测接口**：GSM8K test，基座与软提示模型使用相同 Prompt、贪心解码和生成预算。

本实验依据[参数高效微调技术研究报告](../research-by-ai/finetune.method.md)第四节实施。报告指出 Prompt Tuning 在 1B 级模型上可能对初始化和学习率敏感，因此本实验首先定位为对照实验，不预设其效果优于 LoRA。

## 2. Prompt Tuning 原理与参数量

Prompt Tuning 在原始输入嵌入前拼接可学习的软提示：

```text
输入: [P; X]
P ∈ R^(k×d)：k 个虚拟 token 对应的可学习嵌入
X：原始输入的 token embedding
仅 P 参与梯度更新，基座模型保持冻结
```

本实验采用 `k=20`，MiniCPM5-1B 的隐藏维度 `d=1536`，因此软提示参数量为：

```text
20 × 1536 = 30,720
```

这些参数只作用于输入层，不是 Prefix Tuning，也不会向每层注意力的 K/V 注入前缀。软提示会占用真实上下文空间，所以总长度 2,048 token 中，原始 ChatML 文本最多保留 2,028 token。

## 3. 可复现脚本与产物

- 训练脚本：[train_prompt_tuning.py](../../experiments/task_1/scripts/train_prompt_tuning.py)
- 评测脚本：[evaluate_math.py](../../experiments/task_1/scripts/evaluate_math.py)
- 正式软提示：[tuning/math-prompt-bf16-v1](../../experiments/task_1/Prompt_Tuning/tuning/math-prompt-bf16-v1)
- 正式 checkpoint：[checkpoint/math-prompt-bf16-v1](../../experiments/task_1/Prompt_Tuning/checkpoint/math-prompt-bf16-v1)
- 正式配置与指标：[summary/math-prompt-bf16-v1](../../experiments/task_1/Prompt_Tuning/summary/math-prompt-bf16-v1)
- 冒烟训练指标：[summary/smoke-bf16-v1](../../experiments/task_1/Prompt_Tuning/summary/smoke-bf16-v1)
- 冒烟评测结果：[test/smoke-bf16-v1](../../experiments/task_1/Prompt_Tuning/test/smoke-bf16-v1)

训练脚本复用 LoRA 实验中的 JSONL 校验、ChatML 模板、assistant mask、数据去重、长度过滤和实验记录函数。模型、数据和输出默认使用项目相对路径，也可通过命令行参数覆盖。

每次运行使用以下目录：

```text
experiments/task_1/Prompt_Tuning/
├── checkpoint/<run-id>/  # 训练 checkpoint 与优化器状态
├── tuning/<run-id>/      # 最终或最佳软提示 adapter
├── log/<run-id>/         # 文本日志与 TensorBoard 日志
├── summary/<run-id>/     # 配置、环境、数据清单和训练指标
└── test/<run-id>/        # GSM8K 预测、重载检查与配对指标
```

## 4. 基座模型与运行环境

### 4.1 原始未量化权重

- Hugging Face revision：`ac83f813ba7da263c51a9f3ec37c2072597e54af`
- ModelScope 下载 revision：`37a6219c41acaf0c4ba9d0e2e39bb29f82f2d6a4`
- 权重文件：`model-00000-of-00001.safetensors`
- 文件大小：2,161,290,912 字节
- SHA-256：`7ab8fd86563125929be78aeec8cb3969c7ed2ead3be1ab9d3ec0a9fa69c8660d`
- 模型架构：`LlamaForCausalLM`，24 层，隐藏维度 1,536，原始 BF16 权重。
- 训练与评测均使用本地文件，并拒绝包含 GGUF 转换标记的模型目录。

详细来源记录见 [origin_verification.json](../../data/model/MiniCPM5-1B/origin_verification.json)。

### 4.2 环境

- Windows 11，RTX 4060 Laptop GPU 8 GB
- 虚拟环境：`D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe`
- Python 3.14.2
- PyTorch 2.15.0+cu134
- Transformers 5.22.1、TRL 1.19.0、PEFT 0.14.0
- Accelerate 1.15.0、Datasets 5.2.0
- BF16、SDPA、非重入 gradient checkpointing

完整环境记录见 [environment.json](../../experiments/task_1/Prompt_Tuning/summary/smoke-bf16-v1/environment.json)。

## 5. 数据处理

数据来源为 `data/sft_math/train.jsonl` 与 `data/sft_math/valid.jsonl`。每条样本包含一条 user 数学问题和一条 assistant 解答。脚本使用 ChatML 模板和 assistant-only loss，并在模型选择前删除验证集中与训练集共享 Prompt 的样本。

| 项目 | 训练集 | 验证集 |
|---|---:|---:|
| 原始样本 | 41,984 | 4,665 |
| 删除与训练集共享 Prompt | 0 | 1,239 |
| 删除超过 2,028 文本 token | 27 | 4 |
| 过滤后可用样本 | 41,957 | 3,422 |
| assistant 监督 token 为空的样本 | 0 | 0 |

训练集过滤前长度：P50=182、P95=485、P99=875、最大 5,085 token。为避免右截断删除推理过程和末尾答案，脚本过滤超长样本，而不是直接截断原始对话。

数据哈希：

- train：`561868a1c7f10e7c2194515be406046774b64c609b5485881ea2e05e1918a9bc`
- validation：`98d978e6405b97d03a130d16ae11b62a5ab4cdfda956146ee44ca84898987b81`

验证集 loss 仅用于 checkpoint 选择，不作为独立解题能力结论。详细过滤记录见 [tokenization_report.json](../../experiments/task_1/Prompt_Tuning/summary/smoke-bf16-v1/tokenization_report.json)。

## 6. 微调配置

| 参数 | 默认值 |
|---|---|
| PEFT 方法 | Prompt Tuning |
| 虚拟 token 数 | 20 |
| 初始化 | TEXT |
| 初始化文本 | 数学教师角色、清晰推理和最终答案格式要求 |
| 学习率 | 5e-3 |
| Epochs | 3；冒烟模式为 1 step |
| Micro batch / gradient accumulation | 1 / 32 |
| 有效 batch size | 32 |
| 文本 / 虚拟 token / 总长度 | 2,028 / 20 / 2,048 |
| 学习率调度 | cosine，3% warmup |
| 精度 | BF16 |
| 随机种子 | 42 |
| Loss | assistant-only SFT |
| 模型选择 | 每 epoch 验证，恢复最低 eval loss checkpoint |

当前 Transformers 版本使用 `warmup_steps=0.03` 表示按总步数计算 3% 的预热步数。学习率与虚拟 token 数可通过 `--learning-rate`、`--num-virtual-tokens` 调整；`--init random` 可切换为随机初始化对照。

## 7. 冒烟训练验证

冒烟训练从过滤后的训练集选取 32 条样本，其中优先覆盖最长样本，执行 1 个 optimizer step。验证集子集保留 16 条，但冒烟模式不执行验证。

| 指标 | 结果 |
|---|---:|
| Optimizer steps | 1 |
| Train loss | 1.701457 |
| Gradient norm | 0.399641 |
| Mean token accuracy | 0.699273 |
| 基座参数 | 1,080,632,832 |
| 可训练软提示参数 | 30,720 |
| 注入软提示后的可训练参数占比 | 0.0028427% |
| 峰值显存 | 4,439,247,360 字节 |
| 软提示文件大小 | 123,000 字节 |

软提示 SHA-256：`520cabdc2026e345c41a4953c1fc24f4a761e6c6df3ce032280e74cf633e04a5`。

保存结果包含 1 个形状为 `20 × 1536` 的软提示张量。独立评测进程已确认：

- `adapter_config.json` 的方法为 `PROMPT_TUNING`。
- 所有张量均为有限值，且存在非零值。
- `PeftModel.from_pretrained` 重载成功。
- 原始 tokenizer 重载成功。
- 基座与软提示模型均能完成 GSM8K 贪心生成。

详细记录见 [train_metrics.json](../../experiments/task_1/Prompt_Tuning/summary/smoke-bf16-v1/train_metrics.json)与 [reload_check.json](../../experiments/task_1/Prompt_Tuning/test/smoke-bf16-v1/reload_check.json)。

## 8. 冒烟评测及其边界

冒烟评测仅取 GSM8K test 前 2 题，统一使用 `do_sample=False`、`num_beams=1`、`max_new_tokens=64`。

| 指标 | 原始基座 | 1-step 软提示 |
|---|---:|---:|
| 样本数 | 2 | 2 |
| 正确题数 | 0 | 0 |
| 无法解析 | 0 | 1 |
| 生成截断 | 2 | 2 |
| 答案标记命中 | 0 | 1 |

两条生成均达到 64 token 上限，因此该结果只能证明预测写入、答案抽取和配对统计链路可运行，**不能用于判断 Prompt Tuning 是否有效**。正式效果结论必须在完整训练后，以相同样本、Prompt 和解码预算重新评测。

## 9. 完整训练结果

完整训练正在以 `math-prompt-bf16-v1` 为 Run ID，使用 `D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe` 执行。初次启动曾使用全局 Python；为统一运行环境，该进程在首个 epoch checkpoint 生成前被主动停止，旧进程不计入最终训练指标。

首次使用该虚拟环境的完整尝试于 2026-12-10 00:17 因 `CUDA_ERROR_UNKNOWN / Sticky error detected` 中断，未生成 checkpoint，不能据此判断模型收敛性。随后 GPU 驱动查询恢复正常；同一环境的 `smoke-venv-check-v1` 健康检查于 07:57 成功完成 1-step 训练，loss 为 1.701457，梯度与权重保存正常。完整训练已在健康检查后从头重启。

训练完成后，本节将补充：

- 每轮 eval loss、mean token accuracy 与最佳 checkpoint。
- 总训练步数、训练耗时和峰值显存。
- 最终软提示大小、张量检查与 SHA-256。
- 是否出现不收敛、异常梯度或验证 loss 回升。

在正式结果写入前，不将 1-step 冒烟结果外推为完整训练效果。

## 10. 复现命令

在项目根目录使用指定虚拟环境运行，无需先激活环境。

### 10.1 冒烟训练

```powershell
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" experiments/task_1/scripts/train_prompt_tuning.py --smoke --run-id smoke-bf16-v1
```

### 10.2 完整训练

```powershell
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" experiments/task_1/scripts/train_prompt_tuning.py --run-id math-prompt-bf16-v1
```

从 checkpoint 恢复时：

```powershell
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" experiments/task_1/scripts/train_prompt_tuning.py --run-id math-prompt-bf16-v1 --resume-from-checkpoint experiments/task_1/Prompt_Tuning/checkpoint/math-prompt-bf16-v1/checkpoint-<step>
```

### 10.3 GSM8K 配对评测

先运行原始基座，再运行同一 Run ID 下的软提示模型：

```powershell
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" experiments/task_1/scripts/evaluate_math.py --method prompt --run-id math-prompt-bf16-v1
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" experiments/task_1/scripts/evaluate_math.py --method prompt --adapter experiments/task_1/Prompt_Tuning/tuning/math-prompt-bf16-v1 --run-id math-prompt-bf16-v1
```

快速检查评测链路时，可增加 `--max-samples 2 --max-new-tokens 64`，但必须在文档中保留子集和截断说明。正式评测使用全部 1,319 题和默认 512 个生成 token。

逐题输出分别保存在 `base_predictions.jsonl` 与 `prompt_predictions.jsonl`，配对汇总保存在 `metrics.json`。

## 11. 限制与结论边界

1. Prompt Tuning 只优化输入层软提示，表达能力与 LoRA 不同；在 1B 模型上可能不稳定或无法明显提升复杂推理能力。
2. 学习率、初始化文本、虚拟 token 数和随机种子均可能影响结果，单次实验不能证明配置已达到最优。
3. 20 个虚拟 token 占用上下文长度，本文所有长度统计均明确区分文本 token 与软提示 token。
4. 验证集 loss 用于模型选择，独立效果必须由未参与训练的 GSM8K test 评价。
5. 数值答案匹配不能审计每一步推理是否正确；格式遵循、截断和解析失败需要与准确率同时报告。
6. 当前已确认工程链路和参数冻结正确，正式训练效果待完整训练完成后分析。
