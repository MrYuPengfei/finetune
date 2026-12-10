# MiniCPM5-1B 数学解题 QLoRA 微调实验

## 1. 实验概况

- **正式训练 Run ID**：`math-qlora-bf16-pilot-v1`
- **正式评测 Run ID**：`math-qlora-eval-v1`
- **参数统计冒烟 Run ID**：`smoke-qlora-paramcount-v1`
- **基座模型**：`openbmb/MiniCPM5-1B`，本地原始未量化 BF16 权重
- **训练目标**：在与 FFT / LoRA / 原生 Adapter pilot 完全相同的数据子集、模板、长度、优化器族和随机种子下，验证 bitsandbytes 4-bit QLoRA 的可用性与效果。
- **训练方式**：NF4 4-bit 基座 + double quant + BF16 compute，冻结量化权重，仅训练与 LoRA pilot 相同的 q/k/v/o/gate/up/down LoRA。
- **独立评测**：GSM8K test 前 200 题，与既有 pilot 使用相同 Prompt、贪心解码、512 token 预算和答案抽取规则。
- **核心结果**：准确率由基座 39.00% 提升至 48.50%（+9.50 pp），但低于同口径 LoRA 55.00%、FFT 54.00% 与 Adapter 56.50%。

本文只记录 PEFT + bitsandbytes 的 QLoRA 路线。已取消的第三方 AdapterHub / `adapters` 路线不参与本文任何结论。

## 2. 方法与结构选择

方法背景见 [2023 QLoRA 论文](../ref-pdf/finetune/2023_QLoRA_Efficient_Finetuning_of_Quantized_LLMs.pdf)。本实验采用 bitsandbytes 的标准 4-bit 配置：

- `load_in_4bit=true`
- `quant_type=nf4`
- `use_double_quant=true`
- `compute_dtype=bfloat16`

基座 168 个线性层被替换为 `Linear4bit`，对应 168 个量化权重张量。LoRA 配置与 LoRA pilot 完全一致：`r=16`、`lora_alpha=32`、`lora_dropout=0.05`、`bias=none`，目标模块为每层 `self_attn` 的 q/k/v/o_proj 与 `mlp` 的 gate/up/down_proj，共 24 × 7 = 168 个模块。

4-bit 权重的参数统计必须区分两种口径：

| 口径 | 数值 | 含义 |
|---|---:|---|
| packed storage | 339,738,624 | `Params4bit.numel()`，uint8 打包存储元素数 |
| logical weights | 679,477,248 | `quant_state.shape`，还原后的原始权重元素数 |
| 非量化逻辑参数 | 401,155,584 | RMSNorm、embedding、lm_head 等 |
| 基座逻辑参数 | 1,080,632,832 | 679,477,248 + 401,155,584 |

训练报告中的 `parameters` 使用逻辑参数口径，`quantization` 单独保留 packed storage 口径。该修正只影响报告字段，不改变训练权重；已用新 run ID `smoke-qlora-paramcount-v1` 的真实训练路径复算验证。

## 3. 可复现脚本与产物

- 训练实现：[train_qlora.py](../../experiments/task_1/scripts/train_qlora.py)
- 训练配置：[qlora_math_pilot.json](../../experiments/task_1/configs/qlora_math_pilot.json)
- 评测入口：[evaluate_gsm8k.py](../../experiments/task_1/scripts/evaluate_gsm8k.py)
- 训练指标：[summary/math-qlora-bf16-pilot-v1](../../experiments/task_1/QLoRA/summary/math-qlora-bf16-pilot-v1)
- LoRA adapter：[tuning/math-qlora-bf16-pilot-v1](../../experiments/task_1/QLoRA/tuning/math-qlora-bf16-pilot-v1)
- 评测指标与配对报告：[summary/math-qlora-eval-v1](../../experiments/task_1/Evaluation/summary/math-qlora-eval-v1)
- 逐题预测：[test/math-qlora-eval-v1](../../experiments/task_1/Evaluation/test/math-qlora-eval-v1)

adapter 目录包含 `adapter_config.json`、`adapter_model.safetensors` 与 PEFT 自动生成的 `README.md`，共 3 个文件、22,464,021 字节。`adapter_model.safetensors` 的 SHA-256 为 `1d2dd34c7a5fe4146182b0df53c92c0475494a406f871f597765a41a0e41d650`。

脚本默认拒绝写入非空 run 目录；重跑训练或评测请使用新 run id，不要删除或覆盖历史产物。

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

训练和评测均出现警告 `No prebuilt binary for CUDA 13.4, loading CUDA 13.2 instead. Set BNB_CUDA_VERSION to override.`。bitsandbytes 自动回退到 CUDA 13.2 内核；4-bit 权重加载、前向与反向、adapter 保存和重载均成功，因此该警告不是本实验的阻断项，但说明当前 wheels 与本机 CUDA 小版本并不完全匹配。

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

| 参数 | QLoRA | LoRA pilot | FFT pilot |
|---|---|---|---|
| 基座精度 | NF4 4-bit + double quant + BF16 compute | BF16 | BF16 |
| 可训练结构 | LoRA r=16/alpha=32/dropout 0.05 | 同左 | 全部参数 |
| 目标模块 | q/k/v/o/gate/up/down_proj | 同左 | — |
| 可训练参数 | 11,206,656（1.0264%） | 11,206,656（1.0264%） | 1,080,632,832（100%） |
| 基座逻辑参数 | 1,080,632,832 | 1,080,632,832 | 1,080,632,832 |
| 学习率 | 1e-4 | 1e-4 | 1e-5 |
| Epochs / 有效 batch | 1 / 8 | 1 / 8 | 1 / 8 |
| 最大长度 | 384 token | 384 token | 384 token |
| 优化器与调度 | Adafactor，cosine，warmup 0.03 | 同左 | 同左 |
| 梯度裁剪 / 精度 | 1.0 / BF16 | 同左 | 同左 |
| 随机种子 | 42 | 42 | 42 |

QLoRA 与 LoRA pilot 的 LoRA 超参、数据、长度和优化器一致，但训练脚本不同（`train_qlora.py` vs `train_sft.py`），且基座由 BF16 变为 4-bit。因此该对照不能直接解释为“仅量化精度差异”的消融。

## 6. 训练结果

正式训练成功完成 256 个 optimizer steps。

| 指标 | 训练前 | 训练后 | 变化 |
|---|---:|---:|---:|
| 验证 loss | 1.821237 | 1.205885 | -0.615352 |
| 验证 mean token accuracy | 0.670211 | 0.735652 | +0.065441 |
| 验证 entropy | 1.182162 | 1.149620 | -0.032542 |

- `train_runtime=959.776s`，训练平均 loss 0.771699；含前后验证的总耗时 1,017.989 s。
- 前 32 步平均 loss 0.917744、后 32 步 0.659660，训练过程稳定下降。
- 训练峰值显存：allocated 1,627,848,192 B（约 1.52 GiB），reserved 2,826,960,896 B（约 2.63 GiB）。作为对照，BF16 LoRA pilot 的 allocated 峰值为 2,631,655,424 B（2.45 GiB）。
- 优化器状态：1,008 个张量、706,128 个元素、2,824,512 B，全部为 float32 且位于 `cuda:0`。
- 梯度范数中位数 0.9492、P95 1.4844、最大 2.7344；99/256 步（38.7%）超过裁剪阈值 1.0。
- 168 个 `Linear4bit` 模块、168 个量化张量；packed storage 339,738,624 个 uint8 元素，逻辑权重 679,477,248 个元素。
- 逻辑参数：基座 1,080,632,832，注入 LoRA 后总计 1,091,839,488，可训练 11,206,656（1.026401%）。

验证 loss 是 pilot 诊断指标，独立解题能力结论来自下一节的 GSM8K test。

## 7. GSM8K 独立评测

### 7.1 评测口径

- 数据：`data/raw/math/gsm8k/main/test-00000-of-00001.parquet`，SHA-256 `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59`
- 样本：按文件顺序前 200 题；base 预测复用既有 200 题文件并复制到新评测目录，未覆盖旧文件。
- 解码：`do_sample=False`、`num_beams=1`、`max_new_tokens=512`。
- adapter 重载校验：`peft_type=LORA`、`r=16`、`lora_alpha=32`、dropout 0.05、336 个张量全部有限且存在非零值；记录 base precision 为 `bitsandbytes NF4 4-bit, double quant, BF16 compute`。
- 重载成功，模型位于 `cuda:0`，分词器来自 `data/model/MiniCPM5-1B`。

### 7.2 相对基座结果

| 指标 | 原始基座 | QLoRA pilot | 变化 |
|---|---:|---:|---:|
| 正确题数 | 78 | 97 | +19 |
| **准确率** | **39.00%** | **48.50%** | **+9.50 pp** |
| 无法解析 | 7（3.50%） | 2（1.00%） | -2.50 pp |
| 生成截断 | 164（82.00%） | 7（3.50%） | -78.50 pp |
| 答案标记命中 | 74（37.00%） | 193（96.50%） | +59.50 pp |
| 平均生成 token | 487.36 | 120.56 | -366.80 |

逐题配对：基座错→QLoRA 对 32 题，基座对→QLoRA 错 13 题，净增 19 题。精确 McNemar 双侧检验 \(p\approx0.0066\)，在该 200 题子集上提升明确。

评测耗时 1,651.50 s，峰值显存 allocated 1,233,829,888 B（约 1.15 GiB）、reserved 1,296,039,936 B（约 1.21 GiB）。

### 7.3 与 FFT / LoRA / Adapter 的同题比较

| 指标 | 基座 | FFT | LoRA | Adapter | QLoRA |
|---|---:|---:|---:|---:|---:|
| 正确题数 | 78 | 108 | 110 | 113 | 97 |
| 准确率 | 39.00% | 54.00% | 55.00% | 56.50% | 48.50% |
| 截断题数 | 164 | 2 | 5 | 1 | 7 |
| 格式命中 | 74 | 191 | 195 | 199 | 193 |
| 无法解析 | 7 | 0 | 0 | 0 | 2 |

逐题配对如下，括号中为精确 McNemar 双侧 \(p\) 值：

| 比较 | 两者都正确 | QLoRA 独对 | 对方独对 | 两者都错误 | QLoRA 净差 | p |
|---|---:|---:|---:|---:|---:|---:|
| QLoRA vs 基座 | 65 | 32 | 13 | 90 | +19 | 0.0066 |
| QLoRA vs FFT | 78 | 19 | 30 | 73 | -11 | 0.1524 |
| QLoRA vs LoRA | 80 | 17 | 30 | 73 | -13 | 0.0789 |
| QLoRA vs Adapter | 84 | 13 | 29 | 74 | -16 | 0.0195 |

四种微调方法共同答对 67 题、共同答错 60 题。QLoRA 相对 LoRA 净少 13 题，方向一致但未达到常规 0.05 阈值；相对 Adapter 的差异在该单项检验中显著，但考虑多组比较后不应据此做强结论。更稳妥的结论是：QLoRA 保持了与 LoRA 相近的 LoRA 参数规模和落盘体积，并显著改善基座，但在本 pilot 的准确率上弱于 BF16 微调方法。

样本 64 出现明显的重复循环，反复生成 “How many miles can Sophia drive on a single tank of gas?” 直至 512 token，导致无法解析。这是 7 个截断样本中最典型的一个，也说明 4-bit 基座上的生成仍有少量退化风险；但 200 题整体平均生成长度仅 120.56 token，未出现系统性重复退化。

## 8. 限制与结论

1. 本实验是 2,048 样本、1 epoch、单一随机种子的受控 pilot，不能替代全量或多种子结论。
2. QLoRA 与 LoRA pilot 虽共享 LoRA 超参和数据，但训练脚本不同且基座精度不同，不能视为纯 4-bit 精度消融。
3. bitsandbytes 因 CUDA 13.4 无预编译包而回退 CUDA 13.2 内核；本轮训练和评测均成功，但内核版本不匹配仍是环境风险。
4. 4-bit adapter 只能与 4-bit 基座一起部署；本实验未合并为独立全权重模型，也未导出 GGUF，不能直接与已合并 LoRA 或 GGUF 的推理延迟比较。
5. 200 题子集的配对差异存在波动；QLoRA 相对 LoRA 的 -13 题不应被解释为稳定的方法劣势，Adapter 对比的 \(p=0.0195\) 也需考虑多组比较。
6. 基座有 82% 回答在 512 token 处截断，所有微调方法都在该预算下显著改善格式和长度；结论不应外推到其他生成预算。
7. 答案抽取只比较 GSM8K 最终数值，不评价推理链每一步的正确性。

综合而言，bitsandbytes NF4 QLoRA 在本 pilot 中形成了可独立保存和重载的 LoRA adapter，训练显存低于 BF16 LoRA pilot，验证 loss 明显下降，GSM8K 准确率较基座提升 9.50 pp。但其 48.50% 的准确率低于同批 BF16 LoRA / FFT / Adapter，说明在这份 1B 模型与小规模数据条件下，4-bit 基座没有带来效果收益；其主要价值是训练显存与基座加载体积的降低。

## 9. 复现命令

在项目根目录使用已安装 `bitsandbytes` 的虚拟环境运行：

```powershell
# 冒烟（2 步，新 run id，验证 4-bit 加载、参数统计与保存）
D:/VMwareShareFolder/venv-pytorch/Scripts/python.exe -u experiments/task_1/scripts/train_qlora.py `
  --config experiments/task_1/configs/qlora_math_pilot.json `
  --override run_id=smoke-qlora-paramcount-v1 `
  --override train_samples=16 --override valid_samples=8 --override max_steps=2

# 正式训练
D:/VMwareShareFolder/venv-pytorch/Scripts/python.exe -u experiments/task_1/scripts/train_qlora.py `
  --config experiments/task_1/configs/qlora_math_pilot.json

# 200 题评测
D:/VMwareShareFolder/venv-pytorch/Scripts/python.exe -u experiments/task_1/scripts/evaluate_gsm8k.py `
  --run-id math-qlora-eval-v1 --method qlora `
  --adapter experiments/task_1/QLoRA/tuning/math-qlora-bf16-pilot-v1 `
  --max-samples 200 --max-new-tokens 512
```

训练脚本默认拒绝写入非空 run 目录。若要复现正式 run，请使用新的 run id，并同步修改评测命令中的 `--run-id` 与 `--adapter`。
