# LoRA：低秩参数高效微调方法研究

> **总览报告**：[PEFT 研究综述：从结构插件到表示编辑](peft.research.by-AI.md)。本文聚焦 LoRA / QLoRA 主线，综述报告补充 Adapter、Prompt/Prefix、表示编辑等路线及其与 LoRA 的边界。

> **版本**：v1.0　**更新日期**：2026-12-10
> **范围**：LoRA、QLoRA、主要变体、训练调参与部署
> **配套阅读**：[微调总览与全参数基线](finetune.method.md) · [瓶颈 Adapter](adapter.method.md)

## 摘要

LoRA（Low-Rank Adaptation）冻结预训练权重 \(W_0\)，把目标任务所需的权重增量约束为两个可训练小矩阵的乘积 \(BA\)。对单个 \(d\times k\) 权重矩阵，可训练参数由 \(dk\) 降为 \(r(d+k)\)，且 \(r\ll\min(d,k)\)。训练后可以把增量合并回原线性层，因此**标准、非量化、单适配器的合并部署不增加模型层数或额外矩阵分支**。[1]

LoRA 的核心价值是减少**可训练参数对应的梯度、优化器状态和每任务权重副本**，不是把训练总成本也按相同比例缩小：冻结基座仍须加载，前向与反向激活、注意力、logits、数据处理和评估仍然存在。其效果依赖任务所需更新能否被低秩结构充分表达，也取决于目标层、缩放、学习率、初始化和数据质量；“天然追平全参数”“秩越大越好”“QLoRA 无损”都不是无条件结论。

对 MiniCPM5-1B 教育 SFT，建议以 **BF16 LoRA 为通用实验基线，显存不足时使用 QLoRA**。先核对实际模块名称与训练标签，再分别扫描学习率、目标层和秩；不要仅凭任务名称预设数学必须高秩、中文写作必须低秩。

---

## 1. 原理：把权重更新限制在低秩子空间

### 1.1 数学形式

对一个预训练线性层

\[
W_0\in\mathbb R^{d\times k},\qquad h=W_0x,
\]

LoRA 将其改写为：

\[
\boxed{
h=W_0x+sBA\operatorname{Dropout}(x)
}
\]

其中：

\[
A\in\mathbb R^{r\times k},\qquad
B\in\mathbb R^{d\times r},\qquad
s=\frac{\alpha}{r},\qquad r\ll\min(d,k).
\]

训练时 \(W_0\) 冻结，仅优化 \(A,B\)；等效权重为：

\[
W'=W_0+\Delta W,\qquad \Delta W=sBA.
\]

由于 \(\operatorname{rank}(BA)\le r\)，LoRA 能表达的单个矩阵更新受秩约束。训练分支先计算 \(Ax\)（维度 \(r\)），再计算 \(B(Ax)\)（维度 \(d\)），避免显式构造并训练完整的 \(d\times k\) 增量。

上式把 dropout 写在 LoRA 分支输入处以说明其语义；不同实现对 dropout 和矩阵乘法的具体排列可能不同，应查看所用版本源码，而不是假设 dropout 作用于基座权重。

### 1.2 “低秩”是假设与归纳偏置，不是普适定理

LoRA 受预训练模型适配具有较低本征维度的研究启发，**假设下游适配所需的权重更新可用低秩结构有效表示**。原论文在 RoBERTa、DeBERTa、GPT-2、GPT-3 的特定实验中展示了竞争力，并分析了秩 deficiency；这不证明任意新任务、任意层的真实最优 \(\Delta W\) 都低秩。[1]

因此，低秩约束有两种相反作用：

- **有用时**：限制搜索空间、减少状态与副本成本，在有限数据下形成有用的归纳偏置。
- **不足时**：目标任务需要更大幅度、更高秩或未被覆盖模块的变化，出现容量瓶颈。

普通 LoRA 的 \(A,B\) 也不应直接解释为“奇异向量矩阵”，因为分解不唯一，且没有 AdaLoRA 那样的显式奇异值剪枝语义。

### 1.3 初始化：起点保持基座输出，但梯度并不为零

原论文使用随机高斯初始化 \(A\)、零初始化 \(B\)，于是训练开始时：

\[
BA=0\quad\Longrightarrow\quad W'=W_0.
\]

这保证第 0 步的输出与基座一致。若 \(A\) 已随机且输入/上游梯度非零，则第一步通常有：

\[
\frac{\partial\mathcal L}{\partial B}\ne0,
\qquad
\frac{\partial\mathcal L}{\partial A}=0
\quad(B=0\text{ 时}).
\]

所以“初始增量为零”不等于“第一步学不到东西”；随着 \(B\) 更新，\(A\) 也获得非零梯度。

Hugging Face PEFT 的 `init_lora_weights=True` 采用与参考实现一致的默认方案，线性层通常表现为 \(A\) 的 Kaiming-uniform 初始化、\(B\) 置零；`"gaussian"` 是另一种可选约定。不同版本还提供 PiSSA、LoftQ、EVA、CorDA、OLoRA 等初始化，使用时必须锁定 PEFT 版本并保存 `adapter_config.json`。[11]

---

## 2. 三个最容易混淆的超参数：\(r\)、\(\alpha\)、学习率

### 2.1 秩 \(r\)：容量与参数预算

- \(r\) 决定 \(BA\) 的最大秩以及每个目标矩阵的参数规模。
- 增大 \(r\) 增加表达自由度，但不增加基座本身知识，也不能补救标签错误。
- 秩的有效性与目标层覆盖共同决定；只适配 q/v 的高秩不一定优于覆盖注意力和 MLP 的较低秩。

### 2.2 \(\alpha/r\)：适配分支的缩放

\(\alpha\) 不是第二个秩，\(\alpha/r\) 直接缩放整个增量：

\[
\Delta W=\frac{\alpha}{r}BA.
\]

它与学习率共同决定有效更新强度。比较不同秩时，可采用两种不同实验问题：

1. **固定 \(\alpha/r\)**，例如 \(\alpha=2r\)：隔离秩和参数量的影响。
2. **固定 \(\alpha\) 再改变 \(r\)**：同时改变缩放，不再是单纯的秩对照。

原论文把 \(\alpha\) 视为近似学习率的调节手段，并在其实验中减少随秩变化的重复调参；这不构成“所有任务都应令 \(\alpha=2r\)”的规则。[1]

### 2.3 rsLoRA：较高秩下改变缩放规则

rsLoRA 将缩放改为：[7]

\[
s_{\mathrm{rsLoRA}}=\frac{\alpha}{\sqrt r},
\]

以避免原始 \(\alpha/r\) 在较大秩下使适配分支更新尺度过度缩小。PEFT 通过 `use_rslora=True` 启用。它与普通 LoRA 不是只改秩的等价配置：开启后必须重新核验 \(\alpha\) 与学习率，不能直接沿用“\(\alpha/r=2\)”的直觉。

### 2.4 学习率与其他正则项

| 配置 | 常见实验起点，不是最优值承诺 | 调参时应注意 |
|---|---|---|
| `r` | 8、16、32 分层扫描 | 先固定目标层与缩放，再扩大范围 |
| `lora_alpha` | 普通 LoRA 可试 \(r\) 或 \(2r\) | 与学习率耦合，记录实际 \(\alpha/r\) |
| `learning_rate` | SFT 可从 \(10^{-4}\) 附近做数量级扫描 | 通常比全参数学习率大，但依模型/数据而变 |
| `lora_dropout` | 0、0.05、0.1 对照 | 小数据可尝试正则化，数据充足时不一定需要 |
| `bias` | `none` | 训练 bias 会增加保存/禁用适配器的语义差异 |
| 有效 batch | 由显存与训练稳定性共同决定 | 微批、累积、数据并行数必须一起记录 |

TRL 文档也将约 \(10^{-4}\) 作为适配器训练常见起点，但最终仍应通过目标验证和通用能力回归选点。[16]

---

## 3. 目标模块与参数量：必须按真实模型求和

### 3.1 目标层比“秩”更能决定适配范围

| 目标范围 | 价值 | 局限 |
|---|---|---|
| q/v（历史常用） | 参数少、适合作为最小基线 | 不直接修改 k/o 与 MLP 的权重增量 |
| q/k/v/o | 覆盖全部注意力投影 | 仍不覆盖 MLP、embedding、输出头 |
| q/k/v/o + gate/up/down | 同时覆盖注意力和 MLP | 参数、训练计算与过拟合自由度增加 |
| embedding / lm_head | 新 token、词表或输入输出分布确有需要时 | 可能参数很大，且并非所有部署后端都支持 |

原论文在不同模型上研究了不同注意力矩阵组合，不能简化成“LoRA 只能用于 q/v”。QLoRA 的实验配置把 LoRA 应用于各 Transformer 块的全部线性层，并将其作为匹配 16-bit 基线的重要配置之一。[2]

PEFT 的 `target_modules="all-linear"` 选择所有受支持的 Linear/Conv1D 模块，并排除输出层；因此它**不等于自动训练 `lm_head` 或 embedding**。新分类头等随机初始化模块通常还需 `modules_to_save`，但 causal LM 是否应训练输出头要按任务决定。[11]

对 GQA/MQA，k/v 投影的输入输出维度可能不同；对 SwiGLU，gate/up/down 也不是全部同形。打印实际模块形状，比套用 LLaMA 旧配置可靠。

### 3.2 通用参数公式

不含 bias 和额外保存模块时：

\[
\boxed{
P_{\mathrm{LoRA}}=\sum_{j\in\mathcal T}r_j(d_j+k_j)
}
\]

其中 \(\mathcal T\) 为所有被适配矩阵，\(r_j\) 可通过 `rank_pattern` 按层变化。相对全矩阵更新的参数比为：

\[
\frac{P_{\mathrm{LoRA}}}{P_{\mathrm{target\ weights}}}
=
\frac{\sum_j r_j(d_j+k_j)}{\sum_j d_jk_j}.
\]

若以整个模型参数量 \(N\) 为分母，比例会进一步不同。报告中必须说明分母是“目标矩阵参数”还是“模型全部参数”。

### 3.3 可复算示例

对一个 \(4096\times4096\) 矩阵：

| 更新方式 | 参数计算 | 可训练参数 | 占该矩阵比例 |
|---|---:|---:|---:|
| 全量矩阵 | \(4096^2\) | 16,777,216 | 100% |
| LoRA \(r=8\) | \(8(4096+4096)\) | 65,536 | 0.390625% |
| LoRA \(r=16\) | \(16(4096+4096)\) | 131,072 | 0.78125% |

若一个假设模型有 32 层，每层恰好有 7 个 \(4096\times4096\) 目标矩阵，统一 \(r=16\)：

\[
P_{\mathrm{LoRA}}=32\times7\times131{,}072
=29{,}360{,}128\approx29.36\mathrm M.
\]

这是**形状假设下的计算示例**，不是 MiniCPM5-1B 的实测参数量；真实 GQA/MLP 形状、权重绑定和额外模块都要另行计算。

原论文在 GPT-3 175B 特定设置中报告可训练参数减少 10,000 倍、GPU 显存需求减少 3 倍。两个数字不能互换，也不能外推成“任何 LoRA 都省 10,000 倍显存”。[1]

---

## 4. 显存：LoRA 省什么，又完全保留什么

### 4.1 BF16 基座的静态估算

设模型总参数为 \(N\)，LoRA 参数为 \(P\)。一个简化估算为：

\[
M_{\mathrm{static}}
\approx \underbrace{2N}_{\text{冻结 BF16 基座}}
+\underbrace{16P}_{\text{适配器混合精度 Adam 状态}}
+M_{\mathrm{extra}}.
\]

其中 \(16P\) 仍按“2 字节工作权重 + 2 字节梯度 + 4 字节主权重 + 8 字节 Adam 矩”估算，实际会随 dtype、优化器和框架变化。\(M_{\mathrm{extra}}\) 包括额外训练模块、buffer 与碎片。

| 组件 | LoRA 是否消除 | 说明 |
|---|---|---|
| 基座权重 | 否 | BF16 通常仍需约 \(2N\) bytes |
| 基座参数梯度与 Adam 状态 | 是（基座完全冻结时） | 这是主要参数侧节省 |
| LoRA 梯度与优化器状态 | 否 | 规模随 \(P\) 增长 |
| 前向/反向激活 | 否 | 受层数、微批、长度、实现影响 |
| LoRA 分支激活与计算 | 否 | 相比基座通常较小，但并非零 |
| 词表 logits / loss 中间量 | 否 | 大词表、长序列下可能主导峰值 |
| 通信与临时 buffer | 否 | 分布式、量化、合并均可能产生额外峰值 |

### 4.2 OOM 时的正确调节顺序

1. 用训练日志/profiler 区分权重状态、激活、logits 和临时峰值。
2. 减小**微批**并配合梯度累积，而不是只减小有效 batch。
3. 启用梯度检查点，接受重算带来的时间成本；训练时按框架要求关闭 KV cache。
4. 检查长度分布、padding、注意力实现和交叉熵实现。
5. 基座权重本身放不下或占用过高时，再使用 QLoRA 或分片/offload。
6. 最后才通过减秩/减少目标层节省适配器状态；如果 \(P\ll N\) 时仍 OOM，单纯减秩通常收益有限。

---

## 5. QLoRA：量化的是冻结基座，不是全部训练状态

### 5.1 三项核心技术

QLoRA 在冻结的 4-bit 基座上反向传播到高精度 LoRA 分支，原论文提出：[2]

1. **NF4（4-bit NormalFloat）**：针对近似零中心正态分布权重设计的 4-bit 数据类型。
2. **双重量化（Double Quantization）**：进一步量化分块量化常数。论文在块大小 64、二级块大小 256 的设定下，将量化常数平均开销从 0.5 bit/参数降至约 0.127 bit/参数。
3. **分页优化器（Paged Optimizers）**：利用统一内存处理优化器状态的显存尖峰，并不消除 CPU-GPU 换页成本。

概念上，前向可写为：

\[
Y=X\,\operatorname{Dequant}(W_{\mathrm{NF4}})+XBA
\]

（省略缩放与量化常数）。基座在计算时反量化到计算 dtype，LoRA 分支保持较高精度；并不是用 4-bit 数完成所有梯度与 Adam 运算。

若仅对全部 \(N\) 个权重做理想化的 4.127-bit 估算：

\[
M_{\mathrm{quant\ base}}\gtrsim
N\times\frac{4.127}{8}\ \text{bytes}.
\]

真实模型可能保留 embedding、lm_head 或部分层为高精度，并有对齐和元数据开销，因此不能只凭 \(0.5N\) 宣称最终显存。

### 5.2 典型配置骨架

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quant_config,
)
model = prepare_model_for_kbit_training(model)
config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules="all-linear",
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, config)
model.print_trainable_parameters()
```

这只是配置骨架，不包含数据集、标签和训练器。`prepare_model_for_kbit_training` 的具体行为与默认参数随版本演进；梯度检查点、`use_cache`、优化器名称及硬件支持均应按项目锁定版本显式核验。[12]

### 5.3 量化与合并的正确边界

- QLoRA 的论文结论对应其 NF4、双重量化、目标层和训练设置，不能推出“任意 4-bit 量化 + LoRA 都与全参数等效”。
- 反量化/量化内核会增加训练时间；若 BF16 LoRA 已能稳定运行，QLoRA 主要价值是省显存而非提速或提高质量。
- 标准合并公式 \(W_0+sBA\) 面对的是可加权重的数值表示。当前 PEFT 对支持的量化后端可在 `merge_adapter()` 中执行**反量化 → 加适配器 → 再量化**；这不再是完全无损的原始权重恢复。[12]
- `unmerge_adapter()` 的逆向过程可能累积舍入误差。需要精确恢复基座时应重新加载基座，而不是反复 merge/unmerge。
- 若导出为 16-bit 合并模型，体积会回到基座量级；若再量化部署，必须重新评估质量，不能假设训练时的 NF4 与线上量化等价。

---

## 6. 训练、保存、合并与多适配器服务

### 6.1 生命周期

```text
固定基座 revision / tokenizer
  → 注入 LoRA 并检查实际命中模块
  → 检查 trainable 参数与首步梯度
  → 保存 adapter_config + adapter 权重 + 训练元数据
  → 用同一基座重载并做输出回归
  → 二选一：保留适配器热切换 / 合并为单任务模型
```

适配器与**基座权重、模型结构、目标层名称、tokenizer/词表**绑定。只保存适配器文件而没记录基座精确版本，会导致无法复现；新增 token 后 embedding 尺寸变化也会使旧适配器配置不完整。

### 6.2 合并推理

对单个标准 LoRA：

\[
W_{\mathrm{merged}}=W_0+\frac{\alpha}{r}BA.
\]

`merge_and_unload()` 等接口把分支物化进原权重并移除适配器封装。合并后的模型与原模型具有相同线性层结构，但浮点求值顺序可能带来微小数值差异，仍应做输出或指标回归。

| 部署形态 | 优点 | 代价 |
|---|---|---|
| 单适配器合并 | 推理图简单、无 LoRA 分支开销 | 每任务一份完整合并模型，回滚粒度较粗 |
| 单适配器未合并 | 基座可共享、便于禁用/回滚 | 每次目标层有额外 LoRA 计算 |
| 多 LoRA 动态服务 | 单基座承载多个任务/租户 | 调度、缓存、批处理和显存更复杂，不等于零开销 |

### 6.3 多 LoRA 不是简单平均

多个独立 LoRA 对应不同任务更新，直接相加或平均可能相互干扰。PEFT 提供 TIES、DARE 等合并工具，也不保证能力无损叠加。[14]

在线服务应评估专门的多 LoRA 后端。以 vLLM 为例，`max_lora_rank` 应按计划加载适配器的最大秩设置，过高会浪费内存并可能影响性能；还需核对支持的目标模块、量化格式、最大适配器数和动态加载限制。[15]

---

## 7. 主要变体：针对明确瓶颈，而不是全部叠加

| 方法 | 核心变化 | 适用问题 | 新增成本/限制 |
|---|---|---|---|
| **QLoRA** | 4-bit 冻结基座 + LoRA | 基座权重显存受限 | 量化误差、反量化开销、部署一致性 [2] |
| **DoRA** | 将权重分解为逐列幅度 \(m\) 与方向，方向增量使用 LoRA | 希望缩小与全参数更新模式的差距 | 额外幅度参数、归一化计算；应先与同预算 LoRA 对照 [4] |
| **AdaLoRA** | 以 \(P\Lambda Q\) 参数化，按重要性调整奇异值/秩预算 | 各层重要性不同且总预算严格 | 需配置总步数、初始/目标预算和剪枝日程 [3] |
| **LoRA+** | \(A,B\) 使用不同学习率 | 相同学习率不利于有效特征学习 | 增加学习率比例搜索维度 [5] |
| **rsLoRA** | \(\alpha/r\to\alpha/\sqrt r\) | 较大秩下保持前反向尺度 | 缩放改变后需重新调参 [7] |
| **PiSSA** | 用主奇异值/奇异向量初始化，冻结残余成分 | 改善初始化与收敛 | SVD/近似 SVD 预处理成本 [6] |
| **LoftQ** | 联合考虑量化误差初始化 LoRA | 量化基座上的更好起点 | 依赖原始/量化权重和初始化流程 [8] |
| **EVA / CorDA** | 利用激活或任务数据做初始化/秩分配 | 数据驱动初始化 | 需要代表性数据及额外预处理 [9][10] |
| **VeRA** | 跨层共享冻结随机矩阵，只学习缩放向量 | 极大量适配器的存储 | 结构与目标不同，不能默认替代 LoRA [17] |

DoRA 可概括为：

\[
W'=m\frac{W_0+\Delta W}
{\lVert W_0+\Delta W\rVert_c},
\]

其中 \(m\) 可训练、\(\Delta W\) 由 LoRA 表示，\(\lVert\cdot\rVert_c\) 为逐列范数。训练完成后仍可物化为普通权重，但“推理可合并”不表示训练没有额外成本。[4]

**变体选择顺序**：先修数据与训练管线 → 调整目标层/学习率/秩 → 有明确高秩问题才试 rsLoRA → 有明确质量差距才比较 DoRA → 有严格异构秩预算才试 AdaLoRA。不要把所有开关同时打开后把收益归因于某一个方法。

---

## 8. 调参与评估：一个可复现的实验设计

### 8.1 推荐实验矩阵

| 组别 | 固定项 | 唯一主要变量 | 回答的问题 |
|---|---|---|---|
| A | 数据、r=16、q/v、缩放、训练 token | 学习率 | 优化尺度是否合适？ |
| B | A 的最佳学习率、r=16、缩放 | q/v vs 全注意力 vs 注意力+MLP | 容量瓶颈来自覆盖范围吗？ |
| C | B 的最佳目标层、固定 \(\alpha/r\) | r=8/16/32 | 增加秩是否带来超噪声收益？ |
| D | 最佳普通 LoRA 配置 | 0 / 0.05 / 0.1 dropout 或训练轮次 | 是否过拟合？ |
| E | 相同数据与评估 | QLoRA、DoRA 或全参数强基线 | 量化/变体/全参数的真实差距是什么？ |

每次只改一类主变量，并给不同方法合理的学习率搜索预算。若比较“q/v 高秩”与“全线性低秩”，应同时报告总参数和训练计算，不能只比较秩数字。

### 8.2 训练期间应检查的数值

- 目标模块实际命中清单及各层 \(d,k,r\)。
- `trainable_params / all_params`，以及是否包含额外保存模块。
- 首步前后 \(A,B\) 的范数，确认不是全程零更新。
- 有效监督 token 数、梯度范数、学习率、吞吐与峰值显存。
- 目标任务指标和通用能力回归，而非仅看训练 loss。
- 至少对关键结论做重复实验，报告波动，避免把随机差异当作变体收益。

### 8.3 常见误区对照

| 误区 | 正确认识 |
|---|---|
| “冻结基座后训练显存只剩 LoRA 大小” | 基座权重、完整反向激活和 logits 仍存在 |
| “\(B=0\)，所以首轮没有梯度” | 初始输出增量为零，但 \(B\) 通常立即获得非零梯度 |
| “只把 r 从 16 改成 32，其余不变，就是纯秩对照” | 若 \(\alpha\) 不变，\(\alpha/r\) 也同时减半 |
| “`all-linear` 包含 lm_head” | PEFT 明确排除输出层，额外模块需单独配置 |
| “LoRA 文件只有几 MB，所以训练只需几 MB 额外显存” | 文件大小不含基座、激活、优化器和运行时 buffer |
| “合并多份 LoRA 就得到多任务模型” | 更新可能冲突，需要组合方法与全任务回归 |
| “量化模型 merge/unmerge 完全可逆” | 再量化有舍入误差，精确恢复应重载基座 |
| “提高秩可以修复不收敛” | 先检查标签、模板、学习率、梯度与数据质量 |

---

## 9. MiniCPM5-1B 项目建议

### 9.1 初始配置只作为基线

可从下列**待验证起点**开始，而不是直接认定为项目最优：

```python
LoraConfig(
    r=16,
    lora_alpha=32,          # 普通 LoRA 缩放为 2
    lora_dropout=0.05,
    target_modules="all-linear",
    bias="none",
    task_type="CAUSAL_LM",
)
```

若目标框架/模型不能正确识别 `all-linear`，打印模块树后显式列出候选：

```text
q_proj, k_proj, v_proj, o_proj,
gate_proj, up_proj, down_proj
```

这些名称不是 MiniCPM5-1B 的已验证事实。尤其要检查实际模块是否融合为 `qkv_proj`、是否使用 GQA，以及目标模块命中数是否为零或遗漏。

### 9.2 资源与质量决策

- BF16 LoRA 可运行时，先不引入量化变量；记录真实峰值显存和吞吐。
- 基座权重使显存不足时使用 NF4 + 双重量化 QLoRA，并独立验证部署路径。
- 长序列 OOM 优先调微批、检查点、注意力/logits，不要只降秩。
- 若全线性 LoRA 仍不足，先排查数据和学习率，再比较高秩/rsLoRA、DoRA或全参数。
- 数学、作文、通用教学可分别保存适配器，但最终是否分任务部署要由交叉任务干扰实验决定。

### 9.3 交付前检查

- [ ] `adapter_config.json`、适配器权重、基座 revision、tokenizer/模板一并归档。
- [ ] 保存精确模块清单、参数量、dtype、量化配置与依赖版本。
- [ ] 从全新进程加载适配器，确认输出与训练末期一致。
- [ ] 若合并，比较合并前后质量；若量化部署，再做一次独立回归。
- [ ] 测量真实并发下的 TTFT、TPOT、吞吐和 P95/P99，而非只报告“可合并”。

### 9.4 本项目实测索引（已完成的核验与实验）

9.1 中「模块名称未经核验」的保留意见已经可以取消：本仓库已打印 `named_modules()` 并核对 PEFT 命中数。

- 目标模块 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj` 在 MiniCPM5-1B 上实际命中 **168 个模块**（24 层 × 7），不存在 `qkv_proj` 融合，也没有遗漏层。
- `r=16`、`lora_alpha=32`、`lora_dropout=0.05`、`bias="none"` 时，可训练参数为 **11,206,656**，注入后占总参数 **1.0264%**；按 3.2 的公式可逐层复算。
- 受控 pilot（与全参数同数据子集、同模板、同优化器族）：训练峰值显存 2.45 GiB、训练耗时 505.59 s、落盘 adapter 22.5 MB。详见 [task_1_lora_math.md](../experiments/task_1_lora_math.md) 与 [task_1_fft_math.md](../experiments/task_1_fft_math.md)。
- 全量正式实验（`r=32`、`lr=2e-4`、`max_length=2048`、有效 batch 32、3 epoch）：可训练参数 22,413,312（2.0319%），训练峰值 4.44 GiB，耗时约 9.40 小时，GSM8K 准确率 43.59% → 56.71%。
- 评测吞吐实测（GSM8K 前 200 题、相同 512 生成预算）：基座 10.71 秒/题、全参数权重 2.50 秒/题、未合并 LoRA adapter 4.78 秒/题。全参数与 LoRA 的平均生成 token 几乎相同（116.30 vs 115.58），因此这 1.9 倍差距可归因于未合并 adapter 的逐层开销，直接支持 6.2「部署前评估合并推理」的建议。
- 受控 pilot 的 GSM8K 前 200 题配对评测：基座 39.00% → LoRA 55.00%（截断率 82.00% → 2.50%）；同条件下全参数为 54.00%。两者直接配对净差仅 2 题（仅 LoRA 对 18 题 / 仅全参数对 16 题），McNemar 检验不显著，因此本 pilot 不支持「LoRA 与全参数在准确率上有差别」的结论。

---

## 10. 总结

LoRA 用 \(sBA\) 对权重更新施加低秩归纳偏置，以极小的每任务参数副本换取足够的下游适配能力。其三个核心工程判断是：**目标层是否覆盖需要改变的能力、\((r,\alpha,\text{learning rate})\) 是否共同提供合适更新尺度、基座/激活/量化是否满足真实资源约束**。

QLoRA 进一步压缩冻结基座，但不消除激活和量化误差；DoRA、AdaLoRA、LoRA+、rsLoRA、PiSSA 等分别解决不同问题，只有相对稳定 LoRA 基线的受控收益才值得增加复杂度。对于本项目，先把数据、模板、模块命中和评估做实，再讨论更复杂变体，通常比直接堆高秩更有效。

---

## 参考资料

1. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), ICLR 2022。
2. Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314), NeurIPS 2023。
3. Zhang et al., [AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.10512), ICLR 2023。
4. Liu et al., [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353), ICML 2024。
5. Hayou et al., [LoRA+: Efficient Low Rank Adaptation of Large Models](https://arxiv.org/abs/2402.12354), ICML 2024。
6. Meng et al., [PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models](https://arxiv.org/abs/2404.02948), NeurIPS 2024。
7. Kalajdzievski, [A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732), 2023。
8. Li et al., [LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models](https://arxiv.org/abs/2310.08659), ICLR 2024。
9. Paischer et al., [EVA: Explained Variance Adaptation](https://arxiv.org/abs/2410.07170), 2024。
10. Wang et al., [CorDA: Context-Oriented Decomposition Adaptation of Large Language Models](https://arxiv.org/abs/2406.05223), 2024。
11. Hugging Face, [PEFT LoRA API](https://huggingface.co/docs/peft/package_reference/lora) 与 [LoRA Developer Guide](https://huggingface.co/docs/peft/developer_guides/lora)。
12. Hugging Face, [PEFT Quantization Guide](https://huggingface.co/docs/peft/developer_guides/quantization)。
13. Hugging Face, [PEFT Checkpoint Format](https://huggingface.co/docs/peft/developer_guides/checkpoint)。
14. Hugging Face, [PEFT Model Merging](https://huggingface.co/docs/peft/developer_guides/model_merging)。
15. vLLM, [LoRA Adapters](https://docs.vllm.ai/en/latest/features/lora/)。
16. Hugging Face, [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer)。
17. Kopiczko et al., [VeRA: Vector-based Random Matrix Adaptation](https://arxiv.org/abs/2310.11454), ICLR 2024。
