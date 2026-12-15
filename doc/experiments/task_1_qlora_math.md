# MiniCPM5-1B 数学解题 QLoRA 微调实验

> **当前状态**：已依据 [QLoRA 研究笔记](../note/peft-ref-notes/2023_QLoRA_Efficient_Finetuning_of_Quantized_LLMs.research.by-AI.md)与[论文 PDF](../ref-pdf/peft-ref-pdf/2023_QLoRA_Efficient_Finetuning_of_Quantized_LLMs.pdf)补齐分页优化器，完成新 Run `math-qlora-paged-v1` 的训练和 GSM8K test 前 200 题评测。旧 Run `math-qlora-bf16-pilot-v1` 使用 Adafactor，保留为历史对照，不覆盖。

## 1. 实验概况

- **正式训练 Run ID**：`math-qlora-paged-v1`
- **正式评测 Run ID**：`math-qlora-paged-eval-v1`
- **历史训练 Run ID**：`math-qlora-bf16-pilot-v1`（Adafactor，未采用分页优化器）
- **历史评测 Run ID**：`math-qlora-eval-v1`
- **参数统计冒烟 Run ID**：`smoke-qlora-paramcount-v1`
- **基座模型**：`openbmb/MiniCPM5-1B`，本地原始未量化 BF16 权重
- **训练目标**：在与 FFT / LoRA / 原生 Adapter pilot 完全相同的数据子集、模板、长度、随机种子下，按 QLoRA 论文的三项核心机制验证 4-bit 微调的可用性与效果。
- **训练方式**：NF4 4-bit 基座 + double quant + BF16 compute + `paged_adamw_8bit` 分页优化器，冻结量化权重，仅训练与 LoRA pilot 相同的 q/k/v/o/gate/up/down LoRA。
- **独立评测**：GSM8K test 前 200 题，与既有 pilot 使用相同 Prompt、贪心解码、512 token 预算和答案抽取规则。
- **核心结果**：准确率由基座 39.00% 提升至 48.00%（+9.00 pp）；与旧 QLoRA 的 48.50% 接近，未体现准确率优势。

本文只记录 PEFT + bitsandbytes 的 QLoRA 路线。已取消的第三方 AdapterHub / `adapters` 路线不参与本文任何结论。

## 2. 方法与参考依据

方法依据为[QLoRA 研究笔记](../note/peft-ref-notes/2023_QLoRA_Efficient_Finetuning_of_Quantized_LLMs.research.by-AI.md)和[论文原文 PDF](../ref-pdf/peft-ref-pdf/2023_QLoRA_Efficient_Finetuning_of_Quantized_LLMs.pdf)。论文第 3 节明确列出三项设计：

1. **4-bit NormalFloat（NF4）**：对近似正态权重采用 4-bit 分位量化。
2. **Double Quantization**：对量化常数再量化，降低平均显存占用。
3. **Paged Optimizers**：在显存峰值时把优化器状态换出到 CPU 内存，避免梯度检查点引发的 OOM。

本次重训覆盖全部三项：

- `load_in_4bit=true`
- `quant_type=nf4`
- `use_double_quant=true`
- `compute_dtype=bfloat16`
- `optimizer=paged_adamw_8bit`

基座 168 个线性层被替换为 `Linear4bit`，对应 168 个量化权重张量。LoRA 配置与 LoRA pilot 完全一致：`r=16`、`lora_alpha=32`、`lora_dropout=0.05`、`bias=none`，目标模块为每层 `self_attn` 的 q/k/v/o_proj 与 `mlp` 的 gate/up/down_proj，共 24 × 7 = 168 个模块。

需要说明复现边界：本文采用论文的**三项工程机制**，但为保持与既有 FFT / LoRA / Adapter pilot 的单变量对照，没有改成本文 1B pilot 的 2,048/256 样本、384 token、256 steps、`r=16/alpha=32` 和 cosine 调度；论文 65B 实验中的 `r=64`、`alpha=16`、全线性层、常数学习率等超参未被照搬。因此本结果是“按论文机制补齐后的受控 pilot”，不是 65B 论文配置的完整复现。

4-bit 权重的参数统计必须区分两种口径：

| 口径 | 数值 | 含义 |
|---|---:|---|
| packed storage | 339,738,624 | `Params4bit.numel()`，uint8 打包存储元素数 |
| logical weights | 679,477,248 | `quant_state.shape`，还原后的原始权重元素数 |
| 非量化逻辑参数 | 401,155,584 | RMSNorm、embedding、lm_head 等 |
| 基座逻辑参数 | 1,080,632,832 | 679,477,248 + 401,155,584 |

训练报告中的 `parameters` 使用逻辑参数口径，`quantization` 单独保留 packed storage 口径。

## 3. 可复现脚本与产物

- 训练实现：[train_qlora.py](../../experiments/task_1/scripts/train_qlora.py)
- 训练配置：[qlora_math_pilot.json](../../experiments/task_1/configs/qlora_math_pilot.json)
- 评测入口：[evaluate_gsm8k.py](../../experiments/task_1/scripts/evaluate_gsm8k.py)
- 正式训练指标：[summary/math-qlora-paged-v1](../../experiments/task_1/QLoRA/summary/math-qlora-paged-v1)
- 正式 LoRA adapter：[tuning/math-qlora-paged-v1](../../experiments/task_1/QLoRA/tuning/math-qlora-paged-v1)
- 正式评测指标与配对报告：[summary/math-qlora-paged-eval-v1](../../experiments/task_1/Evaluation/summary/math-qlora-paged-eval-v1)
- 正式逐题预测：[test/math-qlora-paged-eval-v1](../../experiments/task_1/Evaluation/test/math-qlora-paged-eval-v1)
- 旧 QLoRA 产物：[summary/math-qlora-bf16-pilot-v1](../../experiments/task_1/QLoRA/summary/math-qlora-bf16-pilot-v1)
- 旧 QLoRA 的合并全权重与未量化 GGUF：[QLoRA 与 FFT 的 GGUF 打包验证](task_1_qlora_fft_gguf.md)。**仅对应 `math-qlora-bf16-pilot-v1` 及其 48.50% 历史评测，不对应本文新 Run 的 48.00%。**

正式 adapter 目录包含 3 个文件，总大小 22,464,021 字节。`adapter_model.safetensors` 大小为 22,458,008 字节，SHA-256 为 `3a1d6e33f88b6bbeea3d26826b8549a1453bc51eff531f5724cb8bcedeec91ef`。

训练脚本默认拒绝写入非空 run 目录；重跑训练或评测请使用新 run ID，不要删除或覆盖历史产物。

## 4. 基座、环境与数据

### 4.1 基座与环境

- Hugging Face revision：`ac83f813ba7da263c51a9f3ec37c2072597e54af`
- ModelScope revision：`37a6219c41acaf0c4ba9d0e2e39bb29f82f2d6a4`
- 本地目录：`data/model/MiniCPM5-1B`
- 原始权重 SHA-256：`7ab8fd86563125929be78aeec8cb3969c7ed2ead3be1ab9d3ec0a9fa69c8660d`
- Windows 11，RTX 4060 Laptop GPU 8 GB，BF16 可用
- Python 3.14.2，PyTorch 2.15.0+cu134，Transformers 5.22.1，TRL 1.19.0，PEFT 0.14.0，Accelerate 1.15.0，Datasets 5.2.0，bitsandbytes 0.50.2
- BF16、SDPA、gradient checkpointing

必须使用已安装 `bitsandbytes` 的 `D:/VMwareShareFolder/venv-pytorch/Scripts/python.exe`。此前检查的 `/c/Python314/python.exe` 缺少该包，不能用于 QLoRA。

训练和评测仍出现警告 `No prebuilt binary for CUDA 13.4, loading CUDA 13.2 instead. Set BNB_CUDA_VERSION to override.`。bitsandbytes 自动回退到 CUDA 13.2 内核；本轮 4-bit 权重加载、前向反向、分页优化器更新、adapter 保存和重载均成功，但该警告说明 wheels 与本机 CUDA 小版本并不完全匹配。

### 4.2 数据与模板

| 项目 | 训练集 | 验证集 |
|---|---:|---:|
| 原始样本 | 41,984 | 4,665 |
| 删除与训练集共享 Prompt | 0 | 107 |
| 删除超过 384 token | 218 | 30 |
| 最终样本 | 2,048 | 256 |

训练子集 SHA-256：`ac6f13d90f4234dca75dc5580f17b16dd80b21f020b4bc0ba95b74f4eda86746`，与 FFT / LoRA / 原生 Adapter pilot 完全一致。数据文件哈希分别为 `561868a1…ef1918a9bc` 与 `98d978e6…84898987b81`。

训练使用带 `{% generation %}` 标记的 MiniCPM5 训练模板，只计算 assistant 段 loss；模板只在内存中设置。评测使用基座原始模板。

## 5. 微调配置

| 参数 | 新 QLoRA | 旧 QLoRA | LoRA pilot | FFT pilot |
|---|---|---|---|---|
| 基座精度 | NF4 4-bit + double quant + BF16 compute | 同左 | BF16 | BF16 |
| 优化器 | `paged_adamw_8bit` | Adafactor | Adafactor | Adafactor |
| 可训练结构 | LoRA r=16/alpha=32/dropout 0.05 | 同左 | 同左 | 全部参数 |
| 目标模块 | q/k/v/o/gate/up/down_proj | 同左 | 同左 | — |
| 可训练参数 | 11,206,656（1.0264%） | 同左 | 同左 | 1,080,632,832（100%） |
| 基座逻辑参数 | 1,080,632,832 | 同左 | 同左 | 1,080,632,832 |
| 学习率 | 1e-4 | 1e-4 | 1e-4 | 1e-5 |
| Epochs / 有效 batch | 1 / 8 | 1 / 8 | 1 / 8 | 1 / 8 |
| 最大长度 | 384 token | 384 token | 384 token | 384 token |
| 调度 | cosine，warmup 0.03 | 同左 | 同左 | 同左 |
| 梯度裁剪 / 精度 | 1.0 / BF16 | 同左 | 同左 | 同左 |
| 随机种子 | 42 | 42 | 42 | 42 |

新 QLoRA 与旧 QLoRA 的唯一配置差异是优化器由 Adafactor 改为 `paged_adamw_8bit`。数据、长度、LoRA 超参、目标模块、学习率、调度和随机种子均保持一致。

## 6. 训练结果

正式训练成功完成 256 个 optimizer steps，状态为 `succeeded`。

- 开始时间（UTC）：`2026-12-14T05:17:03.941332+00:00`
- 完成时间（UTC）：`2026-12-14T05:38:11.633599+00:00`
- 训练耗时：`1184.3066 s`，含前后验证总耗时 `1267.6050 s`
- 平均 train loss：`0.7744036647491157`
- 吞吐：1.729 samples/s，0.216 steps/s

| 指标 | 训练前 | 训练后 | 变化 |
|---|---:|---:|---:|
| 验证 loss | 1.821237 | 1.208971 | -0.612266 |
| 验证 mean token accuracy | 0.670211 | 0.735243 | +0.065032 |
| 验证 entropy | 1.182162 | 1.155492 | -0.026670 |

其它训练记录：

- 训练峰值显存：allocated 1,647,609,344 B（约 1.53 GiB），reserved 2,843,738,112 B（约 2.65 GiB）。
- 优化器状态报告：`AcceleratedOptimizer` 包装，2,016 个状态张量、22,672,896 个元素、23,451,648 B，dtype 为 uint8 与 float32 混合。该计数口径与旧 Adafactor 的 2,824,512 B 不同，不能直接比较大小。
- 168 个 `Linear4bit` 模块、168 个量化张量；packed storage 339,738,624 个 uint8 元素，逻辑权重 679,477,248 个元素。
- 逻辑参数：基座 1,080,632,832，注入 LoRA 后总计 1,091,839,488，可训练 11,206,656（1.026401%）。
- 1B 模型没有触发显存尖峰，因此分页优化器在本轮未体现显存优势；它的价值主要是与论文机制一致，而不是更低的峰值显存。

验证 loss 是 pilot 诊断指标，独立解题能力结论来自下一节的 GSM8K test。

## 7. GSM8K 独立评测

### 7.1 评测口径

- 数据集：`data/raw/math/gsm8k/main/test-00000-of-00001.parquet`，SHA-256 `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59`
- 样本：按文件顺序前 200 题；基座预测复用 `math-qlora-eval-v1` 的 200 题文件并复制到新评测目录，未覆盖旧文件。
- 解码：`do_sample=False`、`num_beams=1`、`max_new_tokens=512`。
- adapter 重载校验：`peft_type=LORA`、`r=16`、`lora_alpha=32`、dropout 0.05、336 个张量全部有限且存在非零值；记录 base precision 为 `bitsandbytes NF4 4-bit, double quant, BF16 compute`。
- 重载成功，模型位于 `cuda:0`，分词器来自 `data/model/MiniCPM5-1B`。

### 7.2 相对基座结果

| 指标 | 原始基座 | 新 QLoRA | 变化 |
|---|---:|---:|---:|
| 正确题数 | 78 | 96 | +18 |
| **准确率** | **39.00%** | **48.00%** | **+9.00 pp** |
| 无法解析 | 7（3.50%） | 1（0.50%） | -3.00 pp |
| 生成截断 | 164（82.00%） | 3（1.50%） | -80.50 pp |
| 答案标记命中 | 74（37.00%） | 197（98.50%） | +61.50 pp |
| 平均生成 token | 487.36 | 109.06 | -378.30 |

逐题配对：基座错→新 QLoRA 对 36 题，基座对→新 QLoRA 错 18 题，净增 18 题。精确 McNemar 双侧检验 \(p\approx0.0198\)，在该 200 题子集上提升明确。

评测耗时 1,241.62 s，峰值显存 allocated 1,233,829,888 B（约 1.15 GiB）、reserved 1,293,942,784 B（约 1.21 GiB）。

### 7.3 与 FFT / LoRA / Adapter 的同题比较

| 指标 | 基座 | FFT | LoRA | Adapter（另一谱系，见下） | 新 QLoRA |
|---|---:|---:|---:|---:|---:|
| 正确题数 | 78 | 108 | 110 | 113 | 96 |
| 准确率 | 39.00% | 54.00% | 55.00% | 56.50% | 48.00% |
| 截断题数 | 164 | 2 | 5 | 1 | 3 |
| 格式命中 | 74 | 191 | 195 | 199 | 197 |
| 无法解析 | 7 | 2 | 0 | 0 | 1 |

其中 Adapter 列及其配对比较复用 `math-adapter-houlsby-eval-v1` 的 113/200 结果；其 `11da7673…` 权重与现存 `math-adapter-bf16-pilot-v1` 的 `5f5ae934…` 权重不同，故这不是对新 QLoRA 与现存 Adapter 训练 Run 的直接比较。详见 [Adapter 实验文档](task_1_adapter_math.md) 第 7.1 节。

逐题配对如下，括号中为精确 McNemar 双侧 \(p\) 值；新 QLoRA 为“本方法独对”，对方为“对方独对”：

| 比较 | 两者都正确 | 新 QLoRA 独对 | 对方独对 | 两者都错误 | 新 QLoRA 净差 | p |
|---|---:|---:|---:|---:|---:|---:|
| 新 QLoRA vs 基座 | 60 | 36 | 18 | 86 | +18 | 0.0198 |
| 新 QLoRA vs FFT | 78 | 18 | 30 | 74 | -12 | 0.1114 |
| 新 QLoRA vs LoRA | 76 | 20 | 34 | 70 | -14 | 0.0759 |
| 新 QLoRA vs Adapter | 83 | 13 | 30 | 74 | -17 | 0.0137 |

相对 BF16 LoRA / FFT 及另一谱系的 Adapter 记录，新 QLoRA 在该子集上答对题数更少，净差分别为 -14、-12、-17 题。这是单个子集、单次 Run 的三项比较，不能据此推断稳定的方法排序；考虑多组比较，也不应把单项 \(p=0.0137\) 解释为强结论。

### 7.4 与旧 QLoRA 的差异

| Run | 优化器 | 正确题数 | 准确率 | 解析失败 | 截断 | 格式命中 |
|---|---|---:|---:|---:|---:|---:|
| `math-qlora-eval-v1` | Adafactor | 97 | 48.50% | 2 | 7 | 193 |
| `math-qlora-paged-eval-v1` | `paged_adamw_8bit` | 96 | 48.00% | 1 | 3 | 197 |

新旧 QLoRA 逐题配对：两者都正确 85 题，旧版独对 12 题，新版独对 11 题，两者都错误 92 题，净差 -1 题。分页优化器没有在该 200 题子集上带来可辨识的效果提升；本轮重训的主要目的是补齐论文机制并验证其工程可用性。

## 8. 限制与结论

1. 本实验是 2,048 样本、1 epoch、单一随机种子的受控 pilot，不能替代全量或多种子结论。
2. 新 QLoRA 已覆盖论文三项核心机制，但没有照搬论文 65B 实验的全部超参；它仍是受控 pilot，不是完整论文复现。
3. 1B 模型与 8 GB GPU 没有触发分页优化器设计针对的显存尖峰，因此不能据此宣称 `paged_adamw_8bit` 比 Adafactor 更省显存或更快。
4. bitsandbytes 因 CUDA 13.4 无预编译包而回退 CUDA 13.2 内核；两轮训练和评测均成功，但内核版本不匹配仍是环境风险。
5. 训练/评测时的 4-bit adapter 需与 NF4 基座一起部署。现有 GGUF 打包验证基于旧 QLoRA adapter 合并到 BF16 基座，未基于新 adapter 重做，本文 48.00% 的结果不能直接套用到该 GGUF。
6. 200 题子集的配对差异存在波动；新 QLoRA 相对 LoRA 的 -14 题不应被解释为稳定的方法劣势。
7. 基座有 82% 回答在 512 token 处截断，本文各微调方法在该预算下均大幅降低截断率并提高格式命中率；结论不应外推到其他生成预算。
8. 答案抽取只比较 GSM8K 最终数值，不评价推理链每一步的正确性。

综合而言，按论文三项机制重训后的 QLoRA 形成了可独立保存和重载的 LoRA adapter，训练显存低于 BF16 LoRA pilot，验证 loss 明显下降，GSM8K 准确率较基座提升 9.00 pp。其 48.00% 准确率与旧 Adafactor 版 48.50% 基本持平，说明在此 1B 模型与小样本 pilot 中，分页优化器主要提升的是实现与论文机制的一致性，而非可观测的效果指标。

## 9. 复现命令

在项目根目录使用已安装 `bitsandbytes` 的虚拟环境运行：

```powershell
# 语法检查
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" -m py_compile experiments/task_1/scripts/train_qlora.py experiments/task_1/scripts/evaluate_gsm8k.py

# 按论文三项机制重训（请使用新 run id，避免覆盖历史产物）
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" -u experiments/task_1/scripts/train_qlora.py `
  --config experiments/task_1/configs/qlora_math_pilot.json `
  --override run_id=math-qlora-paged-v1 `
  --override optimizer=paged_adamw_8bit

# 复用既有 200 题基座预测
New-Item -ItemType Directory -Force -Path experiments/task_1/Evaluation/test/math-qlora-paged-eval-v1, experiments/task_1/Evaluation/summary/math-qlora-paged-eval-v1
Copy-Item experiments/task_1/Evaluation/test/math-qlora-eval-v1/base_predictions.jsonl `
  experiments/task_1/Evaluation/test/math-qlora-paged-eval-v1/base_predictions.jsonl

# 200 题评测
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" -u experiments/task_1/scripts/evaluate_gsm8k.py `
  --run-id math-qlora-paged-eval-v1 --method qlora `
  --adapter experiments/task_1/QLoRA/tuning/math-qlora-paged-v1 `
  --max-samples 200 --max-new-tokens 512
```

上述命令中的 run ID 是已完成的正式 Run。若要重跑，请同时替换训练 run ID、评测 run ID 和 adapter 路径，保留历史产物不覆盖。
