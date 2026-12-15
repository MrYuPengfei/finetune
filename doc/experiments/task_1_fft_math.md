# MiniCPM5-1B 数学解题专家全参数微调（FFT）实验

## 1. 实验概况

- **正式 Run ID**：`math-fft-bf16-pilot-v1`
- **基座模型**：`openbmb/MiniCPM5-1B`（官方 post-trained release，**不是** SFT-only 或 base checkpoint）
- **训练目标**：在固定数据、固定模板、固定评测口径下，测量「全参数更新」这一条参数更新路线的真实成本与效果。
- **训练方式**：TRL `SFTTrainer` + 全参数更新，仅计算 assistant 回复段 loss。
- **对照实验**：`math-lora-bf16-pilot-v1`，同一基座、同一数据子集、同一训练模板、同一优化器族、同一评测脚本，仅改变参数更新方式与各自学习率。
- **实验范围**：受控 pilot（2,048 条训练样本、1 个 epoch），**不是**完整的三 epoch 全量训练。
- **独立评测**：GSM8K test 前 200 题，base / FFT / LoRA 使用相同 Prompt、贪心解码与最多 512 个生成 token，按 `sample_id` 配对。

本实验全部产物来自官方原始、未量化的 BF16 基座。训练与评测脚本均拒绝包含 GGUF 转换标记或 `quantization_config` 的模型目录。

## 2. 可复现脚本与产物

- 训练脚本：[train_sft.py](../../experiments/task_1/scripts/train_sft.py)
- 训练配置：[fft_math_pilot.json](../../experiments/task_1/configs/fft_math_pilot.json)
- 对照配置：[lora_math_pilot.json](../../experiments/task_1/configs/lora_math_pilot.json)
- 评测脚本：[evaluate_gsm8k.py](../../experiments/task_1/scripts/evaluate_gsm8k.py)
- 目录与 Git 边界说明：[experiments/task_1/README.md](../../experiments/task_1/README.md)
- 训练指标：[FFT/summary/math-fft-bf16-pilot-v1](../../experiments/task_1/FFT/summary/math-fft-bf16-pilot-v1)
- 全参数权重（不入库）：`experiments/task_1/FFT/tuning/math-fft-bf16-pilot-v1`
- 未量化 GGUF（不入库）：`experiments/task_1/FFT/gguf/math-fft-bf16-pilot-v1/math-fft-bf16-pilot-v1-F16.gguf`，打包与验证见 [task_1_qlora_fft_gguf.md](task_1_qlora_fft_gguf.md)
- 评测指标：[Evaluation/summary/math-pilot-eval-v1](../../experiments/task_1/Evaluation/summary/math-pilot-eval-v1)
- 逐题预测（不入库）：`experiments/task_1/Evaluation/test/math-pilot-eval-v1`

脚本通过 `Path(__file__).resolve().parents[3]` 定位项目根目录，模型、数据和输出全部使用项目相对路径。

## 3. 基座模型与运行环境

### 3.1 原始未量化权重核验

- Hugging Face revision：`ac83f813ba7da263c51a9f3ec37c2072597e54af`
- ModelScope 下载 revision：`37a6219c41acaf0c4ba9d0e2e39bb29f82f2d6a4`
- 本地目录：`data/model/MiniCPM5-1B`
- 权重文件：`model-00000-of-00001.safetensors`
- 文件大小：2,161,290,912 字节
- SHA-256：`7ab8fd86563125929be78aeec8cb3969c7ed2ead3be1ab9d3ec0a9fa69c8660d`
- 共 219 个原始 BF16 张量；SHA-256 与 Hugging Face 官方 LFS 元数据一致。
- 实际参数量：1,080,632,832（24 层、hidden size 1536、vocab 130,560）。

详细来源记录见 [origin_verification.json](../../data/model/MiniCPM5-1B/origin_verification.json)。该基座是官方发布的后训练模型，因此本文所有「相对基座的变化」都应理解为「在已对齐模型上的继续微调」，不能等同于从 base checkpoint 开始的 SFT。

### 3.2 环境

- Windows 11，RTX 4060 Laptop GPU 8 GB
- Python 3.14.2
- PyTorch 2.15.0+cu134
- Transformers 5.22.1、TRL 1.19.0、PEFT 0.14.0
- Accelerate 1.15.0、Datasets 5.2.0
- BF16、SDPA、非重入 gradient checkpointing
- `bitsandbytes` 未安装，因此本实验不涉及 8-bit 优化器或 QLoRA。

## 4. 数据处理

| 项目 | 训练集 | 验证集 |
|---|---:|---:|
| 原始样本 | 41,984 | 4,665 |
| 顺序扫描样本 | 2,266 | 286 |
| 删除与训练集共享 Prompt | 0 | 107 |
| 删除超过 384 token | 218 | 30 |
| assistant 监督 token 为空的样本 | 0 | 0 |
| 最终参与训练/验证 | 2,048 | 256 |

样本按文件顺序扫描并取前 N 条可用样本，因此 FFT 与 LoRA 得到**完全相同**的子集：

- 训练子集 SHA-256：`ac6f13d90f4234dca75dc5580f17b16dd80b21f020b4bc0ba95b74f4eda86746`
- 验证子集 SHA-256：`512221f1468b8c8007686ecd8f3e4935d6715a88606a7908a0c362c648f7cc13`

长度分布（应用训练模板后的完整序列）：

| 集合 | min | P50 | P95 | P99 | max | mean | 监督 token |
|---|---:|---:|---:|---:|---:|---:|---:|
| 训练 | 22 | 171 | 342 | 373 | 383 | 181.152 | 250,525 |
| 验证 | 25 | 165 | 335 | 363 | 370 | 173.570 | 30,076 |

数据文件哈希：

- train：`561868a1c7f10e7c2194515be406046774b64c609b5485881ea2e05e1918a9bc`
- validation：`98d978e6405b97d03a130d16ae11b62a5ab4cdfda956146ee44ca84898987b81`

与早期全量 LoRA 实验（`max_length=2048`）相比，本 pilot 为控制 8 GB 显存下的全参数训练，把长度上限收紧到 384 token，并**过滤**超长样本而不是截断，避免丢失 CoT 末尾答案。代价是训练分布偏向较短的解题样本，这一点在结论中必须显式说明。

验证集 loss 仅作为 pilot 诊断，不作为独立解题能力结论；独立结论来自 GSM8K test。

## 5. 微调配置

| 参数 | FFT | LoRA（对照） |
|---|---|---|
| 参数更新方式 | 全部参数 | LoRA 低秩增量 |
| 可训练参数 | 1,080,632,832（100%） | 11,206,656（1.0264%） |
| 可训练参数字节数 | 2,161,265,664 | 44,826,624 |
| LoRA rank / alpha / dropout | — | 16 / 32 / 0.05 |
| LoRA 目标模块 | — | q/k/v/o/gate/up/down_proj（匹配 168 个模块） |
| 学习率 | 1e-5 | 1e-4 |
| Epochs | 1 | 1 |
| 训练样本 | 2,048 | 2,048 |
| Micro batch / gradient accumulation | 1 / 8 | 1 / 8 |
| 有效 batch size | 8 | 8 |
| 最大长度 | 384 token | 384 token |
| 优化器 | Adafactor | Adafactor |
| 学习率调度 | cosine，warmup 8 步（ratio 0.03） | cosine，warmup 8 步（ratio 0.03） |
| 梯度裁剪 | `max_grad_norm=1.0` | `max_grad_norm=1.0` |
| 精度 | BF16 | BF16 |
| Gradient checkpointing | 开启（非重入） | 开启（非重入） |
| 随机种子 | 42 | 42 |
| Loss | assistant-only SFT | assistant-only SFT |

训练模板为带 `{% generation %}` / `{% endgeneration %}` 标记的 MiniCPM5 训练专用模板，仅用于构造训练标签；**该模板不写回分词器**，评测阶段仍使用基座原始模板。

两者的学习率分别取各自路线的常规起点（FFT 1e-5、LoRA 1e-4），这是「各自合理学习率」的对照，而不是「同一学习率」的对照。

## 6. 训练结果

训练成功完成 256 个 optimizer steps，`train_runtime=440.34s`（约 7.34 分钟）。

| 指标 | 训练前 | 训练后 | 变化 |
|---|---:|---:|---:|
| 验证 loss | 1.797550 | 1.159231 | -0.638320 |
| 验证 mean token accuracy | 0.691932 | 0.741960 | +0.050027 |
| 验证 entropy | 0.952159 | 1.091276 | +0.139117 |

- 最终训练平均 loss：0.726092。
- 训练日志共 256 条：前 32 步平均 loss 0.8537，后 32 步平均 loss 0.6192；前 32 步平均 token accuracy 0.7587，后 32 步 0.8035。
- 峰值学习率 1e-5 出现在第 9 步，随后按 cosine 衰减到接近 0。
- 原始基座参数：1,080,632,832；FFT 可训练参数：1,080,632,832，占比 100.0000%，脚本断言 `all_base_parameters_trainable=true`。
- 训练峰值显存：allocated 7,563,813,888 字节（约 7.04 GiB），reserved 7,746,879,488 字节（约 7.21 GiB）。
- 验证阶段峰值显存：allocated 约 2.24 GiB。
- 优化器状态：Adafactor（经 `AcceleratedOptimizer` 包装），608 个状态张量、1,040,091 个元素、4,160,364 字节，全部为 float32 且位于 `cuda:0`。
- 训练耗时拆分：训练前验证 9.29 s、训练 440.52 s、训练后验证 9.18 s，合计 468.43 s。
- 产物：`experiments/task_1/FFT/tuning/math-fft-bf16-pilot-v1`，6 个文件共 2,171,195,943 字节；其中 `model.safetensors` 2,161,290,944 字节，SHA-256 `f2b6ff6e007774723bbde388e2df78de47c7af8f2b3079130268d45c343f3587`。

### 6.1 梯度裁剪：一个必须记录的混杂因素

| 指标 | FFT | LoRA |
|---|---:|---:|
| 梯度范数中位数 | 5.1562 | 0.6992 |
| 梯度范数 P95 | 8.5625 | 1.1328 |
| 梯度范数最大值 | 21.3750 | 2.3906 |
| 超过 `max_grad_norm=1.0` 的步数 | 256 / 256（100.0%） | 29 / 256（11.3%） |

两者使用同一个裁剪阈值 1.0，但 FFT 的梯度范数中位数约为阈值 5 倍，**全部 256 步都被裁剪**；LoRA 只有 11.3% 的步被裁剪。这意味着 FFT 的实际步长被裁剪系统性缩小，本次对照中 FFT 的名义学习率 1e-5 并不等于其有效更新幅度。若要比较「未受裁剪影响」的更新强度，需要提高 FFT 的裁剪阈值或改用梯度范数匹配，这属于后续实验而非本文结论。

## 7. 与 LoRA pilot 的受控对照（训练侧）

两个 run 的训练子集、验证子集、训练模板、序列长度、batch 规模、优化器族、随机种子完全一致；训练前验证 loss 完全相同（1.797550），可确认对照条件成立。

| 指标 | FFT | LoRA |
|---|---:|---:|
| 可训练参数 | 1,080,632,832 | 11,206,656 |
| 可训练参数占比 | 100.0000% | 1.0264% |
| 可训练参数字节数 | 2,161,265,664 | 44,826,624 |
| 训练前验证 loss | 1.797550 | 1.797550 |
| 训练后验证 loss | 1.159231 | 1.145608 |
| 验证 loss 变化 | -0.638320 | -0.651943 |
| 训练后 mean token accuracy | 0.741960 | 0.744037 |
| 训练平均 loss | 0.726092 | 0.720820 |
| 训练耗时 | 440.34 s | 505.59 s |
| 训练峰值显存（allocated） | 7,563,813,888 B（7.04 GiB） | 2,631,655,424 B（2.45 GiB） |
| 训练峰值显存（reserved） | 7,746,879,488 B（7.21 GiB） | 2,694,840,320 B（2.51 GiB） |
| 优化器状态元素数 | 1,040,091 | 706,128 |
| 优化器状态字节数 | 4,160,364 | 2,824,512 |
| 落盘产物大小 | 2,171,195,943 B | 22,464,021 B |
| 产物 SHA-256（权重文件） | `f2b6ff6e…3587` | `a4bdde1d…6469` |

训练侧可以直接读出的结论：

1. **显存差距主要来自可训练参数本身**：FFT 训练峰值比 LoRA 高约 4.59 GiB，量级与「全参数 BF16 权重 + 梯度」相符；Adafactor 把优化器状态压到 MB 级，因此两者优化器状态都很小。
2. **可训练参数少不等于训练更快**：LoRA 反而比 FFT 慢约 65 秒（505.59 s vs 440.34 s），因为 PEFT 逐层包装在 micro batch 1、梯度累积 8 的小批量场景下引入额外开销。
3. **落盘体积相差约 97 倍**：FFT 必须保存完整权重（2.17 GB），LoRA 只需保存 22.5 MB 的 adapter。
4. **本 pilot 的验证 loss 差异很小**（1.159231 vs 1.145608），且 FFT 全程被梯度裁剪压制，不能据此宣称任一方法在收敛质量上更优。

## 8. GSM8K 独立评测

### 8.1 评测口径

- 数据：`data/raw/math/gsm8k/main/test-00000-of-00001.parquet`，SHA-256 `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59`
- 样本：按文件顺序取前 200 题（`sample_id` 0–199），base / FFT / LoRA 题干逐条校验一致。
- 解码：`do_sample=False`、`num_beams=1`、`max_new_tokens=512`。
- Prompt 与答案抽取规则与早期 `evaluate_math.py` 完全一致（支持 `####`、`\boxed{}`、`final answer`、中文最终答案与末数值回退，并做数值归一化比较）。
- 三路分别在独立进程中加载；FFT 额外抽检 24 个张量与基座逐张量比较，**24 个全部发生变化**，最大绝对差 0.003265（`lm_head.weight`），且 `quantization_config=None`、重载成功。
- LoRA 额外校验 `peft_type=LORA`、`r=16`、336 个张量全部有限且存在非零值。
- 汇总文件：[Evaluation/summary/math-pilot-eval-v1/comparison.json](../../experiments/task_1/Evaluation/summary/math-pilot-eval-v1/comparison.json)

### 8.2 三路结果

| 指标 | 原始基座 | FFT | LoRA |
|---|---:|---:|---:|
| 正确题数 | 78 | 108 | 110 |
| **准确率** | **39.00%** | **54.00%** | **55.00%** |
| 无法解析 | 7（3.50%） | 2（1.00%） | 0（0%） |
| 生成截断 | 164（82.00%） | 2（1.00%） | 5（2.50%） |
| 答案标记命中 | 74（37.00%） | 191（95.50%） | 195（97.50%） |
| 平均生成 token | 487.36 | 116.30 | 115.58 |
| 评测耗时 | 2,142.36 s | 499.29 s | 955.69 s |

### 8.3 相对基座的配对变化

| 配对 | 样本数 | 基座正确 | 微调后正确 | 准确率变化 | 基座错→微调对 | 基座对→微调错 | 净增 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base ↔ FFT | 200 | 78 | 108 | +15.00 pp | 46 | 16 | +30 |
| base ↔ LoRA | 200 | 78 | 110 | +16.00 pp | 45 | 13 | +32 |

两种方法都大幅降低了截断率（82% → 1.0% / 2.5%）与解析失败率（3.5% → 1.0% / 0%），并把答案格式命中率从 37% 提到 95.5% / 97.5%。这说明在本 pilot 中，**主要收益来自「学会按格式给出最终答案并控制输出长度」，而不是解题主干能力的根本变化**。

### 8.4 FFT 与 LoRA 的直接配对

| 类别 | 题数 |
|---|---:|
| 两者都正确 | 92 |
| 仅 FFT 正确 | 16 |
| 仅 LoRA 正确 | 18 |
| 两者都错误 | 74 |

净差仅 2 题（54.00% vs 55.00%）。在 34 个不一致样本中 16 : 18 的分布下，McNemar 检验无法拒绝「两者无差异」的原假设；结合 200 题子集约 ±3.5 pp 的标准误，**本 pilot 不能支持「FFT 与 LoRA 在准确率上有差别」的结论**。

### 8.5 典型案例

**案例 A：FFT 正确、LoRA 错误（sample 5）**

题目：Kylar 买玻璃杯，第一个 5 美元，之后每个为前一个的 60%，求 16 个总价（标准答案 64）。

- FFT：给出 64，正确。
- LoRA：把 60% 递推当成几何级数一路算到第 16 个杯子，数值发散到 0.0066 量级，最终解析为 0，错误。

**案例 B：FFT 正确、LoRA 错误（sample 23）**

题目：蜡烛每小时融化 2 厘米，从 1:00 PM 烧到 5:00 PM 后短多少（标准答案 8）。

- FFT：4 小时 × 2 厘米 = 8，正确。
- LoRA：先算出 8，又额外减去 2 得到 6，错误。

**案例 C：LoRA 正确、FFT 错误（sample 28）**

题目：Henry 骑行 60 英里，第一次停在 20 英里处，第二次停在终点前 15 英里处，问两次停靠间距离（标准答案 25）。

- LoRA：给出 25，正确。
- FFT：把 20 与 15 相加得到 35，错误。

**案例 D：LoRA 正确、FFT 错误（sample 33）**

题目：Gretchen 有 110 枚硬币，金币比银币多 30 枚，问金币数（标准答案 70）。

- LoRA：给出 70，正确。
- FFT：先答 30，随后自我纠正但仍以 30 收尾，错误。

案例 A–D 表明：两者的差异是**逐题波动**（单位换算、递推失控、末步多余运算、审题偏差），而不是系统性的能力差距。

## 9. 限制与结论

1. **规模有限**：2,048 条训练样本、1 个 epoch、200 题评测子集。200 题下准确率标准误约 ±3.5 pp，FFT 与 LoRA 的 2 题差异不具统计意义。
2. **FFT 全程被梯度裁剪**：`max_grad_norm=1.0` 而梯度范数中位数为 5.16，256 步全部被裁剪，FFT 的有效更新幅度低于名义学习率 1e-5；LoRA 仅 11.3% 的步被裁剪。该混杂因素必须在后续实验中通过梯度范数匹配或放宽阈值消解。
3. **长度上限收紧到 384 token**：为在 8 GB 显存下完成全参数训练，超长样本被过滤而非截断，训练分布偏向较短的解题样本，与早期 `max_length=2048` 的全量 LoRA 实验不可直接对比。
4. **单次固定种子**：不包含多种子方差或统计显著性检验（除 8.4 的 McNemar 配对检验外）。
5. **基座是 post-trained release**：所有变化都是「在已对齐模型上继续微调」的结果。
6. **评测吞吐差异不可只归因于模型**：base 10.71 秒/题、FFT 2.50 秒/题、LoRA 4.78 秒/题。FFT 与 LoRA 的平均生成 token 几乎相同（116.30 vs 115.58），因此 LoRA 约 1.9 倍的耗时主要来自未合并 adapter 的逐层开销；base 慢则是因为 82% 的回答打满 512 token。
7. **数值归一化匹配**只适合 GSM8K 最终数值答案，不代表对推理过程正确性的全面评价。

**结论**：在本次固定数据、模板、优化器族、评测口径的受控 pilot 中，

- 全参数微调与 LoRA 都把 GSM8K（前 200 题）准确率从 39.00% 提升到 54.00% / 55.00%，并把截断率从 82.00% 压到 1.00% / 2.50%；
- 两者的准确率差异（2 题）在统计上不可区分，**本实验不支持「全参数在质量上优于 LoRA」**；
- 成本差异是明确且可复现的：训练峰值显存 7.04 GiB vs 2.45 GiB，落盘产物 2.17 GB vs 22.5 MB，而训练耗时反而是 LoRA 略长（505.59 s vs 440.34 s）；
- 因此在 8 GB 显存、单任务数学微调的场景下，LoRA 以约 1% 的可训练参数取得了与全参数同等的效果，是更合适的默认选择；全参数路线留作「验证容量上限」的强基线，而不是默认方案。

## 10. 复现命令

在项目根目录使用已配置的环境运行：

```powershell
# 冒烟：2 个 optimizer step，验证显存、保存与重载
python experiments/task_1/scripts/train_sft.py --config experiments/task_1/configs/fft_math_pilot.json `
  --override run_id=smoke-fft-bf16-v1 --override train_samples=16 --override valid_samples=8 --override max_steps=2

# 正式 pilot
python experiments/task_1/scripts/train_sft.py --config experiments/task_1/configs/fft_math_pilot.json
python experiments/task_1/scripts/train_sft.py --config experiments/task_1/configs/lora_math_pilot.json

# GSM8K 独立评测（前 200 题，base / FFT / LoRA 配对）
python experiments/task_1/scripts/evaluate_gsm8k.py --run-id math-pilot-eval-v1 --method base --max-samples 200
python experiments/task_1/scripts/evaluate_gsm8k.py --run-id math-pilot-eval-v1 --method fft `
  --tuned-model experiments/task_1/FFT/tuning/math-fft-bf16-pilot-v1 --max-samples 200
python experiments/task_1/scripts/evaluate_gsm8k.py --run-id math-pilot-eval-v1 --method lora `
  --adapter experiments/task_1/LoRA/tuning/math-lora-bf16-pilot-v1 --max-samples 200
```

逐题预测分别保存在 `Evaluation/test/math-pilot-eval-v1/{base,fft,lora}_predictions.jsonl`，可用于审计每个答案、解析结果、正误与截断状态。
