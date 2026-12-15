# MiniCPM5-1B 数学解题专家 Prompt Tuning 微调实验

> **当前状态**：正式 Run `math-prompt-bf16-v2` 已完成全量 3 epoch 训练与 GSM8K test 全量 1,319 题评测，状态为 `succeeded`。本文记录最终指标、产物、历史中断与复现命令。冒烟结果仅用于验证工程链路，不作为模型效果结论。

## 1. 实验概况

- **正式 Run ID**：`math-prompt-bf16-v2`
- **历史未完成 Run ID**：`math-prompt-bf16-v1`（保留，不作为结果）
- **冒烟 Run ID**：`smoke-bf16-v1`
- **基座模型**：`openbmb/MiniCPM5-1B`
- **本地模型**：`data/model/MiniCPM5-1B`
- **训练目标**：验证输入层软提示在数学解题 SFT 中的可训练性，并观察其对逐步推理、最终答案和输出格式的影响。
- **训练方式**：TRL SFT + PEFT Prompt Tuning，冻结全部基座参数，仅训练虚拟 token 的输入嵌入，只计算 assistant 回复部分的 loss。
- **正式配置**：20 个虚拟 token、文本初始化、学习率 `5e-3`、3 epochs、BF16。
- **独立评测接口**：GSM8K test，基座与软提示模型使用相同 Prompt、贪心解码和生成预算。

本实验依据[参数高效微调技术研究报告](../research-by-ai/finetune.method.md)第四节实施。报告指出 Prompt Tuning 在 1B 级模型上可能对初始化和学习率敏感，因此本实验定位为对照实验，不预设其效果优于 LoRA。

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
- 正式软提示：[tuning/math-prompt-bf16-v2](../../experiments/task_1/Prompt_Tuning/tuning/math-prompt-bf16-v2)
- 正式 checkpoint：[checkpoint/math-prompt-bf16-v2](../../experiments/task_1/Prompt_Tuning/checkpoint/math-prompt-bf16-v2)
- 正式配置与指标：[summary/math-prompt-bf16-v2](../../experiments/task_1/Prompt_Tuning/summary/math-prompt-bf16-v2)
- 正式评测结果：[test/math-prompt-bf16-v2](../../experiments/task_1/Prompt_Tuning/test/math-prompt-bf16-v2)
- 冒烟训练指标：[summary/smoke-bf16-v1](../../experiments/task_1/Prompt_Tuning/summary/smoke-bf16-v1)
- 冒烟评测结果：[test/smoke-bf16-v1](../../experiments/task_1/Prompt_Tuning/test/smoke-bf16-v1)

训练脚本复用 LoRA 实验中的 JSONL 校验、ChatML 模板、assistant mask、数据去重、长度过滤和实验记录函数。模型、数据和输出默认使用项目相对路径，也可通过命令行参数覆盖。脚本拒绝 GGUF 转换过的本地模型目录，并校验 Run ID 只能包含字母、数字、点、下划线和连字符。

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

完整环境记录见 [environment.json](../../experiments/task_1/Prompt_Tuning/summary/math-prompt-bf16-v2/environment.json)。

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

验证集 loss 仅用于 checkpoint 选择，不作为独立解题能力结论。详细过滤记录见 [tokenization_report.json](../../experiments/task_1/Prompt_Tuning/summary/math-prompt-bf16-v2/tokenization_report.json)。

## 6. 微调配置

| 参数 | 正式值 |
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

两条生成均达到 64 token 上限，因此该结果只能证明预测写入、答案抽取和配对统计链路可运行，**不能用于判断 Prompt Tuning 是否有效**。正式效果结论见第 10 节。

## 9. 完整训练结果

### 9.1 运行过程与历史记录

正式 Run `math-prompt-bf16-v2` 使用 `D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe` 执行，最终状态为 `succeeded`：

- 开始时间（UTC）：`2026-12-13T13:56:43.002151+00:00`
- 完成时间（UTC）：`2026-12-13T19:03:51.028103+00:00`
- 最终 `global_step=3936`
- 最终状态文件：[status.json](../../experiments/task_1/Prompt_Tuning/summary/math-prompt-bf16-v2/status.json)

历史记录与中断处理：

1. 旧 Run `math-prompt-bf16-v1` 曾因 `CUDA error: unknown error` / `Sticky error detected` 中断，只留下配置、数据、环境和状态记录，没有 checkpoint、adapter 或 `train_metrics.json`。该 Run 保留原样，不覆盖、不计入最终结论。
2. `math-prompt-bf16-v2` 首次启动后生成了 `checkpoint-1312`，随后后台任务句柄丢失，进程未继续完成。该阶段只作为可恢复 checkpoint 的来源。
3. 随后显式从 `checkpoint-1312` 恢复训练，并完成剩余 epoch。恢复后未再出现导致 v1 中断的 CUDA sticky error，最终产物完整且状态为 `succeeded`。
4. `math-prompt-bf16-v2` 实际使用虚拟环境执行；早期曾有一次全局 Python 启动被主动停止，不计入本 Run 指标。

### 9.2 训练指标

| 指标 | 结果 |
|---|---:|
| 模式 | full（3 epochs） |
| 总步数 | 3,936 |
| 最佳 checkpoint | `checkpoint-3936` |
| 训练耗时 | 18,379.278 秒（约 5.11 小时） |
| 样本吞吐 | 4.566 samples/s |
| 步吞吐 | 0.143 steps/s |
| 总 FLOPs | 1.4396258457252864e+17 |
| 最终 train loss | 0.821829670994747 |
| 基座参数 | 1,080,632,832 |
| 注入软提示后总参数 | 1,080,663,552 |
| 可训练软提示参数 | 30,720 |
| 可训练参数占比 | 0.0028427% |
| 训练峰值显存 | 4,437,522,944 字节（4.13 GiB） |

完整指标见 [train_metrics.json](../../experiments/task_1/Prompt_Tuning/summary/math-prompt-bf16-v2/train_metrics.json)。该指标文件只记录一个峰值显存值，不区分 allocated 与 reserved，因此不填入未记录的细分字段。

### 9.3 验证曲线

| Epoch | Step | eval loss | eval mean token accuracy | eval runtime（秒） |
|---:|---:|---:|---:|---:|
| 1 | 1,312 | 1.0823142528533936 | 0.7559070798308789 | 187.3806 |
| 2 | 2,624 | 1.0694122314453125 | 0.758105468854073 | 223.4988 |
| 3 | 3,936 | 1.0658087730407715 | 0.75841861455753 | 222.7483 |

验证 loss 逐轮下降，mean token accuracy 逐轮小幅上升，没有出现验证 loss 回升；因此最低 eval loss 对应第 3 轮，最终软提示取自 `checkpoint-3936`。验证集 loss 仅用于模型选择，不等同于独立解题准确率。

### 9.4 软提示产物

正式 adapter 目录包含 3 个文件：`adapter_model.safetensors`、`adapter_config.json` 和 `README.md`。

- 文件大小：123,000 字节
- SHA-256：`6b99f168105743891bf1cf875b8cc626fcc318a32ef81b9480bb632c0f9c7fab`
- 张量数量：1
- 张量形状：`20 × 1536`
- 所有张量有限且存在非零值

独立重载检查确认：

- `peft_type=PROMPT_TUNING`
- `num_virtual_tokens=20`
- `token_dim=1536`
- `prompt_tuning_init=TEXT`
- `PeftModel.from_pretrained` 成功，设备为 `cuda:0`
- 原始 tokenizer 重载成功

详细记录见 [reload_check.json](../../experiments/task_1/Prompt_Tuning/test/math-prompt-bf16-v2/reload_check.json)。

## 10. GSM8K 完整评测

### 10.1 评测口径

- 数据集：GSM8K test，全部 1,319 题
- 基座预测：复用 `experiments/task_1/LoRA/test/math-lora-bf16-v1/base_predictions.jsonl`，避免重复生成
- 软提示预测：[prompt_predictions.jsonl](../../experiments/task_1/Prompt_Tuning/test/math-prompt-bf16-v2/prompt_predictions.jsonl)
- 解码：贪心，`do_sample=False`、`num_beams=1`、`max_new_tokens=512`
- 配对统计：[metrics.json](../../experiments/task_1/Prompt_Tuning/test/math-prompt-bf16-v2/metrics.json)
- 软提示指标：[prompt_metrics.json](../../experiments/task_1/Prompt_Tuning/test/math-prompt-bf16-v2/prompt_metrics.json)

基座与软提示使用同一 Prompt 模板和生成预算，再按题目逐项配对。评测日志见 [eval_prompt.log](../../experiments/task_1/Prompt_Tuning/test/math-prompt-bf16-v2/eval_prompt.log)。

### 10.2 结果

| 指标 | 原始基座 | Prompt Tuning v2 |
|---|---:|---:|
| 样本数 | 1,319 | 1,319 |
| 正确题数 | 575 | 769 |
| 准确率 | 43.59% | 58.30% |
| 解析失败 | 50（3.79%） | 15（1.14%） |
| 生成截断 | 1,033（78.32%） | 587（44.50%） |
| 答案标记命中 | 529（40.11%） | 803（60.88%） |

软提示准确率精确值为 `0.5830174374526156`，即 `769/1319`。

### 10.3 配对变化

| 指标 | 结果 |
|---|---:|
| 准确率绝对变化 | +14.7081 个百分点 |
| 基座正确、软提示错误 | 82 题 |
| 基座错误、软提示正确 | 276 题 |

净增正确题数为 `276 - 82 = 194`，与 `769 - 575 = 194` 一致。配对变化说明软提示在完整测试集上带来正向提升，但仍有 82 题从正确转为错误，不能只看净增益。

### 10.4 评测效率字段边界

`prompt_metrics.json` 未写入 `runtime_seconds`、`mean_generated_tokens` 或评测峰值显存；本文不根据日志时间戳反推这些字段，也不将它们与 pilot 的评测耗时直接比较。统一报表对缺失值显示为 `—`。

## 11. 复现命令

在项目根目录使用指定虚拟环境运行，无需先激活环境。脚本不会拒绝已存在的 Run 目录，复现时应把下面的正式 Run ID 换成未使用过的新 ID，避免覆盖 `math-prompt-bf16-v2` 已完成产物。

### 11.1 历史正式训练命令

初次启动：

```powershell
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" -m py_compile experiments/task_1/scripts/train_prompt_tuning.py
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" -u experiments/task_1/scripts/train_prompt_tuning.py --run-id math-prompt-bf16-v2
```

从 `checkpoint-1312` 恢复并完成训练：

```powershell
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" -m py_compile experiments/task_1/scripts/train_prompt_tuning.py
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" -u experiments/task_1/scripts/train_prompt_tuning.py --run-id math-prompt-bf16-v2 --resume-from-checkpoint experiments/task_1/Prompt_Tuning/checkpoint/math-prompt-bf16-v2/checkpoint-1312
```

### 11.2 冒烟训练

```powershell
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" experiments/task_1/scripts/train_prompt_tuning.py --smoke --run-id smoke-bf16-v1
```

### 11.3 GSM8K 配对评测

若重新生成基座预测，应先运行基座，再运行同一 Run ID 下的软提示模型。以下命令中的 `<new-run-id>` 需替换为未使用的 Run ID：

```powershell
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" -u experiments/task_1/scripts/evaluate_math.py --method prompt --run-id <new-run-id>
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" -u experiments/task_1/scripts/evaluate_math.py --method prompt --adapter experiments/task_1/Prompt_Tuning/tuning/math-prompt-bf16-v2 --run-id <new-run-id>
```

正式评测使用全部 1,319 题和默认 512 个生成 token。快速检查链路时可增加 `--max-samples 2 --max-new-tokens 64`，但必须在文档中保留子集和截断说明。

逐题输出分别保存在 `base_predictions.jsonl` 与 `prompt_predictions.jsonl`，配对汇总保存在 `metrics.json`。

## 12. 限制与结论边界

1. Prompt Tuning 只优化输入层软提示，表达能力与 LoRA 不同；本次在 1B 模型上取得了正向配对提升，但不能外推到其它模型、数据或配置。
2. 学习率、初始化文本、虚拟 token 数和随机种子均可能影响结果，单次实验不能证明配置已达到最优。
3. 20 个虚拟 token 占用上下文长度；本文所有长度统计均明确区分文本 token 与软提示 token。
4. 验证集 loss 用于模型选择，独立效果由未参与训练的 GSM8K test 评价。
5. 软提示组仍有 44.50% 输出达到 512 token 生成上限，解析失败为 15 题；截断、格式遵循与准确率必须同时报告。
6. 数值答案匹配不能审计每一步推理是否正确；准确率提升不等同于推理过程完全正确。
7. 基座预测复用既有产物，虽然题目、Prompt 和生成预算一致，但并非在同一次评测进程中同时重新生成两侧输出。
8. 正式评测指标缺少运行时长、平均生成 token 和评测峰值显存，不能据此判断推理吞吐或相对 LoRA 的推理效率。
9. 完整训练 Run 的初始进程中断原因未被单独定位；可从 `checkpoint-1312` 恢复并完成，说明最终交付产物不受该中断影响。
