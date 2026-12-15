# MiniCPM5-1B 数学解题专家 LoRA 微调实验

## 1. 实验概况

- **正式 Run ID**：`math-lora-bf16-v1`
- **基座模型**：`openbmb/MiniCPM5-1B`
- **训练目标**：提升数学应用题的逐步推理、最终答案准确率与输出格式遵循能力。
- **训练方式**：TRL SFT + PEFT LoRA，仅计算 assistant 回复部分的 loss。
- **独立评测**：GSM8K test 全部 1,319 题，基座与 LoRA 使用相同 Prompt、贪心解码和最多 512 个生成 token。
- **核心结果**：准确率由 43.59% 提升至 56.71%，绝对提升 13.12 个百分点。

本实验最终产物均来自官方原始、未量化的 BF16 基座。早期 Q8_0 GGUF 反量化试验已停止并隔离，不参与本文任何训练或评测指标。

## 2. 可复现脚本与产物

- 训练脚本：[train_lora.py](../../experiments/task_1/scripts/train_lora.py)
- 评测脚本：[evaluate_math.py](../../experiments/task_1/scripts/evaluate_math.py)
- 最佳 adapter：[tuning/math-lora-bf16-v1](../../experiments/task_1/LoRA/tuning/math-lora-bf16-v1)
- 中间 checkpoint：[checkpoint/math-lora-bf16-v1](../../experiments/task_1/LoRA/checkpoint/math-lora-bf16-v1)
- 配置与训练指标：[summary/math-lora-bf16-v1](../../experiments/task_1/LoRA/summary/math-lora-bf16-v1)
- 独立评测结果：[test/math-lora-bf16-v1](../../experiments/task_1/LoRA/test/math-lora-bf16-v1)

脚本通过 `__file__` 定位项目根目录，模型、数据和输出默认使用项目相对路径。

## 3. 基座模型与运行环境

### 3.1 原始未量化权重核验

- Hugging Face revision：`ac83f813ba7da263c51a9f3ec37c2072597e54af`
- ModelScope 下载 revision：`37a6219c41acaf0c4ba9d0e2e39bb29f82f2d6a4`
- 本地目录：`data/model/MiniCPM5-1B`
- 权重文件：`model-00000-of-00001.safetensors`
- 文件大小：2,161,290,912 字节
- SHA-256：`7ab8fd86563125929be78aeec8cb3969c7ed2ead3be1ab9d3ec0a9fa69c8660d`
- 共 219 个原始 BF16 张量；SHA-256 与 Hugging Face 官方 LFS 元数据一致。
- 新进程本地重载成功，`quantization_config=None`。

详细来源记录见 [origin_verification.json](../../data/model/MiniCPM5-1B/origin_verification.json)。训练与评测脚本均拒绝包含 GGUF 转换标记的模型目录。

### 3.2 环境

- Windows 11，RTX 4060 Laptop GPU 8 GB
- Python 3.14.2
- PyTorch 2.15.0+cu134
- Transformers 5.22.1、TRL 1.19.0、PEFT 0.14.0
- Accelerate 1.15.0、Datasets 5.2.0
- BF16、SDPA、非重入 gradient checkpointing

完整环境记录见 [environment.json](../../experiments/task_1/LoRA/summary/math-lora-bf16-v1/environment.json)。

## 4. 数据处理

| 项目 | 训练集 | 验证集 |
|---|---:|---:|
| 原始样本 | 41,984 | 4,665 |
| 删除与训练集共享 Prompt | 0 | 1,239 |
| 删除超过 2,048 token | 27 | 4 |
| 最终参与训练/验证 | 41,957 | 3,422 |
| assistant 监督 token 为空的样本 | 0 | 0 |

训练集过滤前长度：P50=182、P95=485、P99=875、最大 5,085 token。为避免右截断删除 CoT 末尾答案，脚本过滤超长样本而不是直接截断原始对话。

数据哈希：

- train：`561868a1c7f10e7c2194515be406046774b64c609b5485881ea2e05e1918a9bc`
- validation：`98d978e6405b97d03a130d16ae11b62a5ab4cdfda956146ee44ca84898987b81`

验证集 loss 仅用于 checkpoint 选择，不作为独立解题能力结论；独立结论来自 GSM8K test。

## 5. 微调配置

| 参数 | 值 |
|---|---|
| LoRA rank / alpha / dropout | 32 / 64 / 0.05 |
| 目标模块 | q/k/v/o/gate/up/down_proj |
| 学习率 | 2e-4 |
| Epochs | 3 |
| Micro batch / gradient accumulation | 1 / 32 |
| 有效 batch size | 32 |
| 最大长度 | 2,048 token |
| 学习率调度 | cosine，warmup ratio 0.03 |
| 精度 | BF16 |
| 随机种子 | 42 |
| Loss | assistant-only SFT |
| 模型选择 | 每 epoch 验证，恢复最低 eval loss checkpoint |

## 6. 训练结果

训练成功完成 3,936 个 optimizer steps，`train_runtime=33,834.2581s`（约 9.40 小时）。

| Epoch | Step | Eval loss | Eval mean token accuracy |
|---:|---:|---:|---:|
| 1 | 1,312 | 1.020066 | 0.766852 |
| **2** | **2,624** | **1.008796** | **0.770818** |
| 3 | 3,936 | 1.029665 | 0.769055 |

- 最佳 checkpoint：`checkpoint-2624`（第 2 轮）。
- 最终训练平均 loss：0.7178。
- 原始基座参数：1,080,632,832。
- LoRA 可训练参数：22,413,312；注入 LoRA 后占比 2.0319%。
- 正式训练峰值显存：4,770,638,336 字节，约 4.44 GiB。
- 最佳 adapter：89,697,856 字节，336 个张量，全部有限且存在非零值。
- Adapter SHA-256：`f42bcac224474c79bfbe12347d4c0db56bcd872e63540e02d8617ba39de3155a`。

第 3 轮验证 loss 高于第 2 轮，因此最终使用第 2 轮 adapter，而不是机械采用最后一轮。

## 7. GSM8K 独立评测

### 7.1 评测口径

- 数据：`data/raw/math/gsm8k/main/test-00000-of-00001.parquet`
- 样本：全部 1,319 题；base 与 LoRA 样本 ID 和 Prompt 完全配对。
- 解码：`do_sample=False`、`num_beams=1`、`max_new_tokens=512`。
- 基座与 adapter 在不同进程中加载；adapter 先通过配置、张量有限性、非零值和重载检查。
- 答案抽取支持 `####`、`\boxed{}`、`final answer`、中文最终答案和末数值回退，并进行数值归一化比较。

### 7.2 配对结果

| 指标 | 原始基座 | LoRA | 变化 |
|---|---:|---:|---:|
| 正确题数 | 575 | 748 | +173 |
| **准确率** | **43.5936%** | **56.7096%** | **+13.1160 pp** |
| 无法解析 | 50（3.7908%） | 0（0%） | -3.7908 pp |
| 生成截断 | 1,033（78.3169%） | 15（1.1372%） | -77.1797 pp |
| 答案标记命中 | 529（40.1061%） | 1,189（90.1440%） | +50.0379 pp |

逐题配对变化：

- 基座错误、LoRA 正确：289 题。
- 基座正确、LoRA 错误：116 题。
- 净增加正确题：173 题。

上述指标已从两份 JSONL 预测文件独立复算，均为 1,319 个唯一样本且 ID 完全一致。汇总见 [metrics.json](../../experiments/task_1/LoRA/test/math-lora-bf16-v1/metrics.json)。

### 7.3 典型案例

**案例 A：基座推理未完成，LoRA 正确（sample 0）**

题目：Janet 的鸭子每天产 16 枚蛋，早餐用 3 枚、烘焙用 4 枚，剩余按每枚 2 美元出售，问每天收入。

- 基座：在计算剩余数量时达到长度上限，最终解析为 16，错误。
- LoRA：计算 `(16-3-4)×2=18`，输出 `\boxed{18}`，正确。

**案例 B：基座遗漏每周次数，LoRA 正确（sample 3）**

题目：James 每周 3 次、每次 3 组冲刺，每组 60 米，问每周总距离。

- 基座：只计算 `3×60=180`，错误。
- LoRA：计算 `3×3×60=540`，正确。

**案例 C：LoRA 出现退化（sample 11）**

题目：3 打 68 美元/打的甜甜圈、2 打 80 美元/打的纸杯蛋糕、6 打 55 美元/打的芝士蛋糕，求总价。

- 基座：按每打价格计算，得到 694，正确。
- LoRA：先换算个数，再将单价按单个价格相乘，得到 8,328，错误。

因此，整体准确率提升并不意味着所有样本都改善；仍需关注单位换算、重复推理和局部退化。

## 8. 限制与结论

1. 基座有 78.32% 的回答在 512 token 处截断，而 LoRA 仅 1.14%。生成预算对基座表现影响明显，本文结果严格对应当前统一预算，不应外推到其他解码条件。
2. 训练数据与独立 GSM8K test 分开，但验证集原始划分存在训练 Prompt 重叠；已在模型选择前剔除重叠样本。
3. 评测采用数值归一化匹配，适合 GSM8K 最终数值答案，不代表对证明过程或每一步推理正确性的全面评价。
4. 本次仅报告单次固定种子实验，不包含多种子方差或统计显著性检验。
5. LoRA 显著改善格式遵循、输出长度和最终答案准确率，但仍有 116 道原本正确的题目在微调后答错。

综合而言，在本次固定数据、训练配置和解码预算下，LoRA 将 GSM8K 准确率从 43.59% 提升至 56.71%，并大幅降低了截断与解析失败；这是该数据集上的阶段性微调结果，不代表通用数学能力或其他任务上的表现。

## 9. 复现命令

在项目根目录激活已配置的 `venv-pytorch` 后运行：

```powershell
python experiments/task_1/scripts/train_lora.py --smoke --run-id smoke-bf16-v1
python experiments/task_1/scripts/train_lora.py --run-id math-lora-bf16-v1
python experiments/task_1/scripts/evaluate_math.py --run-id math-lora-bf16-v1
python experiments/task_1/scripts/evaluate_math.py --adapter experiments/task_1/LoRA/tuning/math-lora-bf16-v1 --run-id math-lora-bf16-v1
```

原始逐题输出分别保存在 `base_predictions.jsonl` 与 `lora_predictions.jsonl`，可用于审计每个答案、解析结果、正误和截断状态。

## 10. 受控 pilot 对照实验（math-lora-bf16-pilot-v1）

### 10.1 目的与范围

第 1–8 节的全量实验回答的是「LoRA 能否把数学解题能力做上去」。本节回答另一个问题：**在数据、模板、优化器族和评测口径完全相同的前提下，LoRA 与全参数更新在成本与效果上差多少**。

- Run ID：`math-lora-bf16-pilot-v1`
- 对照 Run ID：`math-fft-bf16-pilot-v1`，文档见 [task_1_fft_math.md](task_1_fft_math.md)
- 训练脚本：[train_sft.py](../../experiments/task_1/scripts/train_sft.py)
- 训练配置：[lora_math_pilot.json](../../experiments/task_1/configs/lora_math_pilot.json)
- 评测脚本：[evaluate_gsm8k.py](../../experiments/task_1/scripts/evaluate_gsm8k.py)
- 范围：2,048 条训练样本、1 个 epoch 的受控 pilot，**不替代**第 1–8 节的全量结论。

### 10.2 与全量实验的差异

| 项目 | 全量 `math-lora-bf16-v1` | pilot `math-lora-bf16-pilot-v1` |
|---|---:|---:|
| 训练样本 | 41,957 | 2,048 |
| 验证样本 | 3,422 | 256 |
| LoRA rank / alpha / dropout | 32 / 64 / 0.05 | 16 / 32 / 0.05 |
| 学习率 | 2e-4 | 1e-4 |
| Epochs | 3 | 1 |
| 有效 batch size | 32 | 8 |
| 最大长度 | 2,048 token | 384 token |
| Optimizer steps | 3,936 | 256 |
| 可训练参数 | 22,413,312（2.0319%） | 11,206,656（1.0264%） |
| 训练耗时 | 33,834.2581 s | 505.59 s |
| 训练峰值显存 | 4,770,638,336 B（4.44 GiB） | 2,631,655,424 B（2.45 GiB） |
| Adapter 大小 | 89,697,856 B | 22,458,008 B |
| 模型选择 | 每 epoch 验证，取最低 eval loss | 无 checkpoint 选择，直接使用末步 |

两者使用不同训练脚本，因此除「方法本身」外还包含脚本实现差异；pilot 与 FFT 之间则使用**同一个** `train_sft.py`，只有 `method` 与学习率不同。

### 10.3 训练结果

| 指标 | 训练前 | 训练后 | 变化 |
|---|---:|---:|---:|
| 验证 loss | 1.797550 | 1.145608 | -0.651943 |
| 验证 mean token accuracy | 0.691932 | 0.744037 | +0.052104 |
| 验证 entropy | 0.952159 | 1.085273 | +0.133114 |

- 完成 256 个 optimizer steps，`train_runtime=505.59s`（约 8.43 分钟），最终训练平均 loss 0.720820。
- 训练前验证 loss 与 FFT run **完全相同**（1.797550），训练子集 SHA-256 同为 `ac6f13d90f4234dca75dc5580f17b16dd80b21f020b4bc0ba95b74f4eda86746`，可确认对照条件成立。
- 可训练参数 11,206,656（1.0264%），共 44,826,624 字节；目标模块命中 168 个（24 层 × 7）。
- 训练峰值显存：allocated 2,631,655,424 字节（2.45 GiB），reserved 2,694,840,320 字节（2.51 GiB）。
- 优化器状态：1,008 个张量、706,128 个元素、2,824,512 字节。
- 梯度范数中位数 0.6992、P95 1.1328、最大 2.3906，仅 29/256 步（11.3%）超过 `max_grad_norm=1.0`；作为对照，FFT run 为 256/256 步（100%）被裁剪。
- 产物：`experiments/task_1/LoRA/tuning/math-lora-bf16-pilot-v1`，3 个文件共 22,464,021 字节；`adapter_model.safetensors` SHA-256 `a4bdde1dfbdde41d8659a0a044c6866e64f3b83724f7cdc1f1f4b3f2885c6469`。

### 10.4 GSM8K 配对评测（pilot）

评测口径与第 7 节一致（相同 Prompt、贪心解码、`max_new_tokens=512`、相同答案抽取规则），但样本为按文件顺序的前 200 题，评测脚本为 [evaluate_gsm8k.py](../../experiments/task_1/scripts/evaluate_gsm8k.py)。

| 指标 | 原始基座 | LoRA pilot | 变化 |
|---|---:|---:|---:|
| 正确题数 | 78 | 110 | +32 |
| **准确率** | **39.00%** | **55.00%** | **+16.00 pp** |
| 无法解析 | 7（3.50%） | 0（0%） | -3.50 pp |
| 生成截断 | 164（82.00%） | 5（2.50%） | -79.50 pp |
| 答案标记命中 | 74（37.00%） | 195（97.50%） | +60.50 pp |
| 平均生成 token | 487.36 | 115.58 | -371.78 |

逐题配对：基座错→LoRA 对 45 题，基座对→LoRA 错 13 题，净增 32 题。

与全量实验（1,319 题、3 epoch、`r=32`、`max_length=2048`）的关系必须说清楚：

- 全量实验：43.59% → 56.71%（+13.12 pp），截断率 78.32% → 1.14%。
- pilot：39.00% → 55.00%（+16.00 pp），截断率 82.00% → 2.50%。

两者结论方向一致，但**绝对数值不可直接比较**：评测子集不同（200 题 vs 1,319 题）、训练规模不同（2,048 样本 1 epoch vs 41,957 样本 3 epoch）、序列长度不同（384 vs 2,048）、秩与学习率不同（16/1e-4 vs 32/2e-4）。

与全参数 pilot 的直接配对（同样 200 题）：

| 类别 | 题数 |
|---|---:|
| 两者都正确 | 92 |
| 仅 LoRA 正确 | 18 |
| 仅 FFT 正确 | 16 |
| 两者都错误 | 74 |

净差 2 题，McNemar 检验无法拒绝「两者无差异」的原假设；200 题子集的标准误约 ±3.5 pp。**本 pilot 不支持「LoRA 与全参数在准确率上有差别」的结论**，两者差异集中在显存（2.45 GiB vs 7.04 GiB）与落盘体积（22.5 MB vs 2.17 GB）。完整对照见 [task_1_fft_math.md](task_1_fft_math.md) 第 7–9 节。

### 10.5 复现命令

```powershell
python experiments/task_1/scripts/train_sft.py --config experiments/task_1/configs/lora_math_pilot.json
python experiments/task_1/scripts/evaluate_gsm8k.py --run-id math-pilot-eval-v1 --method lora `
  --adapter experiments/task_1/LoRA/tuning/math-lora-bf16-pilot-v1 --max-samples 200
```

完整的训练侧对照表见 [task_1_fft_math.md](task_1_fft_math.md) 第 7 节。

### 10.6 后续：合并与 GGUF 打包

该 adapter 已进一步合并为独立全权重模型，并打包为未量化（F16）GGUF；该次 200 题评测中，合并后每题耗时约为未合并 adapter 的 1/2.2；两者有 13 题正误不同、93 条回答文本不同，准确率的精确 McNemar 检验未显示差异。该 GGUF 已用 llama.cpp（`llama-cpp-python 0.3.38`）实测加载、分词与贪心生成，分词与 added token 完全一致，贪心生成与 transformers 在前 82 个 token 一致、最终答案相同。完整记录见 [task_1_lora_merge_gguf.md](task_1_lora_merge_gguf.md)。
