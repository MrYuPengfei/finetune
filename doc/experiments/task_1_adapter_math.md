# MiniCPM5-1B 数学解题瓶颈 Adapter 微调实验

## 1. 实验概况

- **现存训练 Run ID**：`math-adapter-bf16-pilot-v1`（其权重没有对应的 GSM8K 报告）
- **评测 Run ID**：`math-adapter-houlsby-eval-v1`
- **基座模型**：`openbmb/MiniCPM5-1B`，本地原始未量化 BF16 权重
- **训练目标**：在与 FFT / LoRA pilot 完全相同的数据、模板、长度、优化器族和随机种子下，验证瓶颈 Adapter 能否作为可独立保存的数学任务模块。
- **训练方式**：冻结基座，训练 Houlsby 双瓶颈 Adapter 与每层 RMSNorm。
- **独立评测**：GSM8K test 前 200 题；与基座、FFT、LoRA 使用相同 Prompt、贪心解码、512 token 预算和答案抽取规则。
- **已记录的评测结果**：`math-adapter-houlsby-eval-v1` 报告准确率为 56.50%，较同目录基座的 39.00% 高 17.50 pp；该权重与现存训练 Run 的对应关系未获证实，详见第 7.1 节。
- **现存训练 Run 的限制**：`math-adapter-bf16-pilot-v1` 的训练指标和权重完整性可核验，但没有针对其 `5f5ae934…` 权重的独立 GSM8K 评测报告，因此不能把下述 56.50% 直接记作该 Run 的实测结果。

本实验使用 PyTorch / Transformers 原生实现，不依赖 `adapters` 库。早先 `math-adapter-bf16-pilot-v1` 与 `math-pilot-eval-v1` 下的 AdapterHub 产物由不兼容的第三方封装生成，存在 KV cache 被丢弃和生成退化问题，**不参与本文任何结论**。

## 2. 方法与结构选择

方法定义与工程选型见 [Adapter Tuning 方法研究](../research-by-ai/adapter.method.md)。本文选择 Houlsby 双串行结构而不是 Pfeiffer 单模块，理由是：

1. 数学 CoT 需要同时调整注意力后的上下文混合与 FFN 后的表示变换；
2. 其参数量 14.31M 与既有 LoRA pilot 的 11.21M 同量级，便于做受控对照；
3. 模块边界清晰，权重可独立保存、重载和在不同基座实例间迁移。

单个模块计算为：

\[
a(h)=h+W_{\mathrm{up}}\sigma(W_{\mathrm{down}}h+b_{\mathrm{down}})+b_{\mathrm{up}}
\]

其中 \(h\in\mathbb R^{1536}\)，瓶颈 \(m=96\)（`reduction_factor=16`），激活函数为 ReLU，dropout 为 0.05。下投影以 \(\mathcal N(0,0.001^2)\) 初始化，上投影及所有 bias 置零，因此注入瞬间模块是**严格恒等映射**。

插入位置为每层 `self_attn` 输出与 `mlp` 输出，位于原子层残差加回之前，通过 forward hook 实现。这样不改变基座参数名，也不破坏 Transformers 5.x 推理时的 KV cache 语义。24 层共插入 48 个模块。

## 3. 可复现脚本与产物

- 训练实现：[bottleneck_adapter.py](../../experiments/task_1/scripts/bottleneck_adapter.py)
- 训练入口：[train_adapter_sft.py](../../experiments/task_1/scripts/train_adapter_sft.py)
- 训练配置：[adapter_math_pilot.json](../../experiments/task_1/configs/adapter_math_pilot.json)
- 评测入口：[evaluate_gsm8k.py](../../experiments/task_1/scripts/evaluate_gsm8k.py)
- 训练指标：[summary/math-adapter-bf16-pilot-v1](../../experiments/task_1/Adapter/summary/math-adapter-bf16-pilot-v1)
- Adapter 权重：[tuning/math-adapter-bf16-pilot-v1](../../experiments/task_1/Adapter/tuning/math-adapter-bf16-pilot-v1)
- 评测指标与配对报告：[summary/math-adapter-houlsby-eval-v1](../../experiments/task_1/Evaluation/summary/math-adapter-houlsby-eval-v1)
- 逐题预测：[test/math-adapter-houlsby-eval-v1](../../experiments/task_1/Evaluation/test/math-adapter-houlsby-eval-v1)

保存目录包含 `adapter_config.json` 与 `adapter_model.safetensors`，格式为 `bottleneck-adapter-pytorch-v1`。配置记录结构、瓶颈、非线性、初始化、基座路径和是否训练 RMSNorm；权重仅含 241 个可训练张量。

## 4. 基座、环境与数据

### 4.1 基座与环境

- Hugging Face revision：`ac83f813ba7da263c51a9f3ec37c2072597e54af`
- ModelScope revision：`37a6219c41acaf0c4ba9d0e2e39bb29f82f2d6a4`
- 本地目录：`data/model/MiniCPM5-1B`
- 权重 SHA-256：`7ab8fd86563125929be78aeec8cb3969c7ed2ead3be1ab9d3ec0a9fa69c8660d`
- 实际基座参数：1,080,632,832（24 层、hidden size 1,536）
- Windows 11，RTX 4060 Laptop GPU 8 GB
- Python 3.14.2、PyTorch 2.15.0+cu134、Transformers 5.22.1、TRL 1.19.0、PEFT 0.14.0、Datasets 5.2.0
- BF16、SDPA、非重入 gradient checkpointing

### 4.2 数据与模板

| 项目 | 训练集 | 验证集 |
|---|---:|---:|
| 原始样本 | 41,984 | 4,665 |
| 删除与训练集共享 Prompt | 0 | 107 |
| 删除超过 384 token | 218 | 30 |
| 最终样本 | 2,048 | 256 |

训练子集 SHA-256：`ac6f13d90f4234dca75dc5580f17b16dd80b21f020b4bc0ba95b74f4eda86746`，与 FFT / LoRA pilot 完全一致。数据文件哈希分别为 `561868a1…ef1918a9bc` 与 `98d978e6…84898987b81`。

训练使用带 `{% generation %}` 标记的 MiniCPM5 训练模板，只计算 assistant 段 loss；模板只在内存中设置，不写回分词器。评测使用基座原始模板。

## 5. 微调配置

| 参数 | Adapter | LoRA pilot | FFT pilot |
|---|---|---|---|
| 可训练结构 | Houlsby 双 Adapter + RMSNorm | q/k/v/o/gate/up/down LoRA | 全部参数 |
| 结构参数 | `r=16`（m=96）、ReLU、dropout 0.05 | r=16、alpha=32、dropout 0.05 | — |
| 可训练参数 | 14,309,376（1.3070%） | 11,206,656（1.0264%） | 1,080,632,832（100%） |
| 学习率 | 1e-4 | 1e-4 | 1e-5 |
| Epochs / 有效 batch | 1 / 8 | 1 / 8 | 1 / 8 |
| 最大长度 | 384 token | 384 token | 384 token |
| 优化器与调度 | Adafactor，cosine，warmup 0.03 | 同左 | 同左 |
| 梯度裁剪 / 精度 | 1.0 / BF16 | 同左 | 同左 |
| 随机种子 | 42 | 42 | 42 |

参数统计可逐项复算：

- 单 Adapter：\(2\times1536\times96+1536+96=296{,}544\)
- 24 层 × 2 个 Adapter：14,234,112
- 每层 2 个 RMSNorm、共 49 个一维权重：75,264
- 合计：14,309,376；注入后总参数 1,094,866,944

其中 48 个 Adapter 模块初始输出与输入逐元素完全相等（最大偏差 0.0）；训练前移除 hook 与恢复 hook 的输出差为 0.0，训练后最大差为 5.56640625，上投影权重范数范围为 0.3268–0.4874，说明模块确实参与计算且已离开零初始化。

## 6. 训练结果

训练成功完成 256 个 optimizer steps。

| 指标 | 训练前 | 训练后 | 变化 |
|---|---:|---:|---:|
| 验证 loss | 1.797550 | 1.151705 | -0.645845 |
| 验证 mean token accuracy | 0.691932 | 0.742221 | +0.050289 |
| 验证 entropy | 0.952159 | 1.079601 | +0.127442 |

- `train_runtime=410.5488s`，总耗时 440.4900 s；训练平均 loss 0.7235675843548961。
- 前 32 步平均 loss 0.853231、后 32 步 0.614842；对应 token accuracy 0.762964 → 0.805086。
- 训练峰值显存：allocated 2,693,994,496 B（2.51 GiB），reserved 3,860,856,832 B（3.60 GiB）。
- 优化器状态：578 个张量、310,513 个元素、1,242,052 B，全部为 float32 且位于 `cuda:0`。
- 梯度范数中位数 0.9922、P95 1.8516、最大 5.09375；125/256 步（48.8%）超过裁剪阈值 1.0。相对 LoRA 的 11.3% 更频繁，但远低于 FFT 的 100%。
- 产物共 2 个文件、28,646,079 B；`adapter_model.safetensors` SHA-256 为 `5f5ae934b76038783dd9fea6851a868bac4677018742c59f5a176a96a27ac3df`。

## 7. GSM8K 独立评测

### 7.1 评测口径

- 数据：`data/raw/math/gsm8k/main/test-00000-of-00001.parquet`，SHA-256 `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59`
- 样本：按文件顺序前 200 题；题干 ID 与内容逐条校验一致。
- 解码：`do_sample=False`、`num_beams=1`、`max_new_tokens=512`。
- 基座预测复用 `math-pilot-eval-v1` 的同一 200 题文件，仅复制到新评测目录，未覆盖旧文件。
- **权重谱系核验**：评测的 `adapter_metrics.json` 与 `reload_check_adapter.json` 均记录 `Adapter/tuning/math-adapter-houlsby-bf16-pilot-v1`，其 `adapter_model.safetensors` SHA-256 为 `11da7673891c3da7b19194e525d951f90ee0241c2ee05d26e3244e435f5122e7`、大小为 28,645,752 B。该目录现已不存在；现存 `math-adapter-bf16-pilot-v1` 的哈希为 `5f5ae934…`、大小同为 28,645,752 B。配置、张量数和参数量相同不足以证明两份权重相同，现有报告也未记录二者之间的转换关系。
- 因此，第 7.2–7.3 节只能归属于评测记录中的 `11da7673…` 权重，不能作为现存 `5f5ae934…` 训练产物的独立 GSM8K 结果。需保留两份记录并避免改写历史 Run；若需对应现存训练 Run 的结果，应以新评测 Run 重新评测。
- Adapter 重载时校验格式、结构、241 个张量有限性、上投影非零、参数统计与基座路径；随后真实注入模块并使用 KV cache 生成。

### 7.2 相对基座结果

| 指标 | 原始基座 | Adapter（评测记录中的 `11da7673…` 权重） | 变化 |
|---|---:|---:|---:|
| 正确题数 | 78 | 113 | +35 |
| **准确率** | **39.00%** | **56.50%** | **+17.50 pp** |
| 无法解析 | 7（3.50%） | 0（0%） | -3.50 pp |
| 生成截断 | 164（82.00%） | 1（0.50%） | -81.50 pp |
| 答案标记命中 | 74（37.00%） | 199（99.50%） | +62.50 pp |
| 平均生成 token | 487.36 | 109.08 | -378.28 |

配对结果：基座错→Adapter 对 46 题，基座对→Adapter 错 11 题，净增 35 题。评测耗时 764.07 s，峰值显存 allocated 2,251,913,728 B。

### 7.3 与 FFT / LoRA 的同题比较

| 指标 | 基座 | FFT | LoRA | Adapter（`11da7673…`） |
|---|---:|---:|---:|---:|
| 正确题数 | 78 | 108 | 110 | 113 |
| 准确率 | 39.00% | 54.00% | 55.00% | 56.50% |
| 截断题数 | 164 | 2 | 5 | 1 |
| 格式命中 | 74 | 191 | 195 | 199 |

逐题配对：

| 比较 | Adapter 独对 | 对方独对 | Adapter 净差 |
|---|---:|---:|---:|
| Adapter vs LoRA | 15 | 12 | +3 |
| Adapter vs FFT | 21 | 16 | +5 |

三者共同答对 86 题、共同答错 65 题。200 题样本下，Adapter 与 LoRA 仅相差 3 题、与 FFT 相差 5 题，不能排除随机波动；更稳妥的结论是三种方法都大幅改善了基座的答案格式与截断问题，而彼此质量相近。

## 8. 限制与结论

1. **训练与评测谱系未闭合**：56.50% 对应已不存在的 `11da7673…` 权重；现存 `5f5ae934…` 权重没有对应的 GSM8K 报告。任何复现或部署决策都应先以新评测 Run 重新验证现存权重。
2. 单次固定种子实验不含多种子方差与显著性检验；与 LoRA / FFT 的 3–5 题差异不应解释为稳定优势。
3. 基线使用原始后训练模型，所有提升都是“已对齐基座上的继续微调”，不是从预训练 base checkpoint 开始的 SFT。
4. Adapter 的非线性串行模块无法像 LoRA 那样合并回原矩阵，单任务静态部署仍需执行 48 个额外模块；未进行 prefill / decode 延迟实测。
5. 只做了 Houlsby、\(m=96\) 单一配置，未扫描 Pfeiffer、瓶颈宽度或插入层范围；方法研究中的结构消融尚未完成。
6. 验证集 loss 是 pilot 诊断，独立结论来自 GSM8K test；答案抽取只评价最终数值，不评价推理链每一步。

综合而言，现存 `math-adapter-bf16-pilot-v1` 证明原生 Houlsby Adapter 能完成受控训练、独立保存与重载，训练后验证 loss 下降；另一 `11da7673…` 权重的历史评测记录了 56.50% 的 GSM8K 准确率，且该次生成未出现第三方方案的 KV cache 退化。两项证据不能合并为同一 Run 的端到端结论。若要采用现存模块开展后续实验，应先补做独立评测；若目标是单任务静态部署与较低 decode 延迟，还应评估已合并的 LoRA。

## 9. 复现命令

在 Python 环境就绪后，从项目根目录运行：

```powershell
# 冒烟（2 步）
python experiments/task_1/scripts/train_adapter_sft.py `
  --config experiments/task_1/configs/adapter_math_pilot.json `
  --override run_id=smoke-adapter-houlsby-v1 `
  --override train_samples=16 --override valid_samples=8 --override max_steps=2

# 正式训练
python experiments/task_1/scripts/train_adapter_sft.py `
  --config experiments/task_1/configs/adapter_math_pilot.json

# 200 题评测
python experiments/task_1/scripts/evaluate_gsm8k.py `
  --run-id math-adapter-houlsby-eval-v1 --method adapter `
  --adapter experiments/task_1/Adapter/tuning/math-adapter-bf16-pilot-v1 `
  --max-samples 200 --max-new-tokens 512
```

训练脚本默认拒绝写入非空 run 目录。评测脚本默认拒绝覆盖同 label 预测，但支持显式 `--overwrite`；重跑请使用新 run id，不要删除或覆盖历史产物。上述评测命令中的路径指向现存 `5f5ae934…` 权重，执行后将形成新的评测记录，不能沿用历史 `11da7673…` 权重的 56.50%。

## 10. GGUF 导出说明

瓶颈 Adapter 是非线性 forward hook，不能像 LoRA 一样合并进线性权重，也不能由标准 llama.cpp `llama` 计算图执行。已生成并测试的是包含训练后 RMSNorm 的**主干 GGUF**，不含 192 个 Adapter 投影张量，因此不等价于历史评测记录的 56.50% Adapter 结果；该历史权重也与现存 `5f5ae934…` 训练产物不同。完整说明见 [task_1_adapter_gguf.md](task_1_adapter_gguf.md)。
