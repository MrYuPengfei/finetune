# Adapter Tuning：瓶颈适配器方法研究

> **总览报告**：[PEFT 研究综述：从结构插件到表示编辑](peft.research.by-AI.md)。本文聚焦 Houlsby/Pfeiffer 瓶颈 Adapter，综述报告补充 LoRA、Prompt/Prefix、表示编辑等路线及工程选型边界。

> **版本**：v1.0　**更新日期**：2026-12-10
> **范围**：Houlsby/Pfeiffer 瓶颈 Adapter、结构变体、组合、多任务与工程实践
> **配套阅读**：[微调总览与全参数基线](finetune.method.md) · [LoRA](lora.method.md)

## 摘要

Adapter Tuning 在冻结的预训练网络中插入小型任务模块，只训练模块及实现明确指定的少量原网络参数。经典 Houlsby Adapter 使用“降维 → 非线性 → 升维 → 内部残差”的瓶颈结构，并在每个 Transformer 层的注意力子层和 FFN 子层之后各插入一个模块。原论文还训练每任务 LayerNorm 参数和任务头，而非只训练两个投影矩阵。[1]

其核心优势不是“参数必然比 LoRA 少”，而是**任务边界清晰、基座共享、模块可独立保存与组合**。代价是模型结构被改变，通常产生额外计算、内核调用和串行依赖；不同架构、硬件、batch 和序列长度下，延迟可从小幅增加到显著恶化，不能套用固定百分比。

本文区分 Houlsby 双串行 Adapter、Pfeiffer 单 Adapter、并行 Adapter、AdapterFusion、AdapterDrop、Compacter 和 MAD-X，给出可复算的参数/FLOPs 公式与工程选型。对 MiniCPM5-1B 教育生成任务，Adapter 更适合作为**多任务组合需求驱动的对照方案**，不应在缺乏模块支持和端侧延迟实测时替代 LoRA 默认基线。

---

## 1. 定义与问题设定

### 1.1 本文的 Adapter 是哪一种

“Adapter”在工程中有广义和狭义两种用法：

- **广义**：任何挂在基座上的任务增量，包括 LoRA 文件、软提示和表示干预。
- **狭义/本文含义**：插入隐藏状态通路的瓶颈前馈模块，即 Houlsby、Pfeiffer 及其后续结构。

二者不能混用。PEFT 生态中的 `adapter_model.safetensors` 常常是 LoRA 权重，并不意味着模型里存在瓶颈 MLP。

### 1.2 从完整任务模型到共享基座 + 任务模块

设预训练网络为 \(\phi_{\theta_0}\)。全参数微调为每个任务得到新的 \(\theta_i\)；Adapter 则构造：

\[
\phi_i(x)=\psi_{\theta_0,\vartheta_i}(x),
\]

其中共享参数 \(\theta_0\) 冻结，仅训练任务参数 \(\vartheta_i\)。若 \(K\) 个任务各自保存独立模块，存储从 \(K\) 份完整基座变为：

\[
\text{一份基座}+\sum_{i=1}^{K}\text{任务模块}_i.
\]

只要旧任务模块、基座和路由均保持不变，新增任务不必改写旧任务参数。这是顺序任务扩展的重要优点；但若后续训练共享基座、共享 Adapter 或 Fusion 层，仍需重新回归旧任务，不能宣称所有组合都“零遗忘”。

---

## 2. Houlsby 原始架构：位置、公式与初始化

### 2.1 单个 Adapter 的计算

设输入隐藏状态为 \(h\in\mathbb R^d\)，瓶颈维度为 \(m\ll d\)：

\[
\boxed{
\operatorname{Adapter}(h)
=h+W_{\mathrm{up}}\,
\sigma(W_{\mathrm{down}}h+b_{\mathrm{down}})+b_{\mathrm{up}}
}
\]

其中：

\[
W_{\mathrm{down}}\in\mathbb R^{m\times d},\qquad
W_{\mathrm{up}}\in\mathbb R^{d\times m}.
\]

原论文使用非线性与内部 skip connection；投影参数采用接近零的初始化，使模块在训练开始时**近似恒等**。这与 LoRA 的 \(B=0\) 可在数学上给出精确零增量略有区别：Adapter 的偏置、具体初始化和实现决定其是否严格恒等，不能一概写成精确 \(U D=0\)。[1]

内部残差使梯度可以绕过瓶颈分支，也允许模块在不需要时接近恒等。初始化偏离恒等过大时，原论文观察到训练可能失败，因此“随便插入一个随机 MLP”并不等价于稳定 Adapter。

### 2.2 在 Transformer 中的精确位置

Houlsby 原版针对当时标准的 post-LN Transformer，在每个层中插入**两个串行 Adapter**：

1. 多头注意力输出投影之后；
2. 两层 FFN 输出之后。

两者都位于**原子层残差加回之前、后续 LayerNorm 之前**。若 \(F(x)\) 表示子层及其输出投影，则：

\[
\boxed{
y=\operatorname{LN}\left(x+\operatorname{Adapter}(F(x))\right)
}
\]

展开即：

\[
y=\operatorname{LN}\left(x+F(x)
+U\sigma(DF(x)+b_d)+b_u\right).
\]

这里存在两个不同残差：

- Transformer 子层原有的 \(x+\cdots\)；
- Adapter 内部的 \(F(x)+\cdots\)。

只画成“在 Transformer 层间插入一个 MLP”会丢失关键位置。现代 pre-LN、RMSNorm 或不同 decoder 结构不能机械照搬原公式，需以支持库的具体实现为准。

### 2.3 原版到底训练哪些参数

原论文图 2 和 §2.1 明确包括：[1]

- 新增的 Adapter 参数；
- **每任务新的 LayerNorm 参数**；
- 最终任务分类层；
- 其余预训练权重冻结。

后续框架可能冻结原 LayerNorm、使用不同任务头，或只将新增模块列入任务参数。因此比较参数量时，必须说明是否统计 LayerNorm、任务头、invertible adapter 和其他可训练组件。

### 2.4 原始实验结论的适用范围

Houlsby 等在 BERT、26 个分类任务上验证方法，报告 GLUE 上以每任务新增约 3.6% 参数达到与全参数微调相差 0.4% 以内的结果。[1]

这是该模型、任务、瓶颈和训练协议下的实证结果，**不是“所有 LLM 生成任务只用 3.6% 就必然接近全参数”的保证**。将其直接外推到 MiniCPM 教育生成、数学推理或端侧部署，需要重新实验。

---

## 3. 参数量：逐模块计算，不套固定比例

### 3.1 单个模块与整层

含两个线性层 bias 时，单个 Adapter 的参数量为：

\[
\boxed{P_{\mathrm{one}}=2dm+d+m}
\]

来源为：下投影 \(dm+m\)，上投影 \(dm+d\)。Houlsby 每层有两个 Adapter，因此 \(L\) 层总 Adapter 参数为：

\[
\boxed{P_{\mathrm{Houlsby}}=2L(2dm+d+m)}.
\]

若还统计每层两个 LayerNorm，每个 LayerNorm 有 \(\gamma,\beta\in\mathbb R^d\)，则：

\[
P_{\mathrm{LN}}=4Ld,
\qquad
P_{\mathrm{task}}=P_{\mathrm{Houlsby}}+P_{\mathrm{LN}}+P_{\mathrm{head}}.
\]

无 bias 实现则应使用 \(2dm\)，不能一边忽略 bias 一边引用含 bias 的总数。

### 3.2 reduction factor 与近似缩放

AdapterHub 等实现常用缩减因子 \(\rho\) 间接指定瓶颈：[10]

\[
\rho=\frac{d}{m},\qquad m=\frac d\rho.
\]

忽略 bias 和 LayerNorm，Houlsby 双模块总参数近似：

\[
P_{\mathrm{Houlsby}}\approx4Ldm=\frac{4Ld^2}{\rho}.
\]

Pfeiffer 每层仅一个模块时约为上式的一半。缩减因子越大，参数越少，但隐藏状态必须经过更窄的非线性瓶颈，容量也可能下降。

### 3.3 可复算示例

假设 \(L=24,d=4096,m=64\)，不含任务头：

| 项目 | 计算 | 参数量 |
|---|---:|---:|
| 单个 Adapter | \(2\times4096\times64+4096+64\) | 528,448 |
| 24 层、每层两个 | \(2\times24\times528,448\) | 25,365,504 |
| 两个 LN/层的仿射参数 | \(4\times24\times4096\) | 393,216 |
| **合计** | 以上两项相加 | **25,758,720** |

该结果只依赖上述形状假设。不能仅凭“24 层、d=4096”就精确推出模型总参数或参数占比，因为还缺少 FFN 宽度、embedding、权重绑定等结构信息。

### 3.4 与 LoRA 比较时容易犯的错误

对同形矩阵，LoRA 参数量为 \(r(d+k)\)，Adapter 则沿每个 token 的隐藏状态作用，且每层插入次数可能不同。两者不是同一对象上的两种简单分解：

- 比较“q/v LoRA”与“每层两个 Adapter”，往往有利于 LoRA 参数更少；
- 比较“所有注意力 + MLP 高秩 LoRA”与“单个窄 Adapter”，结论可能变化；
- 是否统计 LayerNorm、分类头、bias 和额外保存模块也会改变排名。

因此应同时报告**精确参数数、目标位置、任务质量和推理成本**，而不是一句“Adapter 通常是 LoRA 的 3–5 倍”。

---

## 4. 计算量与推理延迟：参数量小不代表延迟低

### 4.1 每 token 的额外矩阵计算

忽略 bias、非线性和残差，单个 Adapter 有：

\[
dm+md=2dm\ \text{MACs/token},
\]

若按一次乘法和一次加法各算一个 FLOP，则约为：

\[
4dm\ \text{FLOPs/token}.
\]

Houlsby 每层两个、共 \(L\) 层时约为：

\[
8Ldm\ \text{FLOPs/token}.
\]

这是线性投影的近似，不含 softmax、LayerNorm、内存访问和调度开销。自回归推理中 KV cache 能复用历史注意力 K/V，但新 token 仍要通过所有 Adapter，因此不能把 Adapter 当成只在 prefill 出现的成本。

### 4.2 为什么实际延迟可能高于 FLOPs 直觉

1. 小矩阵运算可能受 kernel launch、内存访问和硬件利用率限制，而非只受 FLOPs 限制。
2. 串行 Adapter 位于主通路，难以像 LoRA 那样直接合并进原矩阵。
3. 中间非线性使 \(h+U\sigma(Dh)\) 通常不能无损折叠为相邻层的一个线性变换。
4. 小 batch、短序列、在线低并发更容易暴露额外 kernel 和串行依赖。
5. 多任务 Fusion 会同时执行多个任务模块，成本随组合方式继续增加。

LoRA 论文在 GPT-2 Medium、Quadro RTX 8000、特定串行 Adapter 配置下测得单次前向延迟增加约 2.2%–30.3%，并明确指出短序列在线场景影响可能显著。[2] 该区间不是现代 GPU、所有模型和所有 Adapter 的固定常数。

**正确做法是分别测量 prefill 与 decode**：固定输入/输出长度、batch、并发、精度、硬件和编译选项，报告吞吐、TTFT、TPOT、P95/P99。只说“增加一个瓶颈层”不足以预测线上表现。

---

## 5. 主要结构与训练变体

### 5.1 Houlsby、Pfeiffer 与并行 Adapter

| 架构 | 插入方式 | 参数/计算特点 | 适用认识 |
|---|---|---|---|
| **Houlsby / DoubleSeqBn** | 注意力后与 FFN 后各一个串行模块 | 每层两个，原版含每任务 LN 训练 | 经典强基线，但额外路径较多 [1][10] |
| **Pfeiffer / SeqBn** | 通常仅 FFN 后一个串行模块 | 参数与额外计算约为双模块的一半（其他条件相同） | 更紧凑的常用瓶颈配置 [3][10] |
| **Parallel / ParBn** | 模块与原子层并行，而非全部串在主通路之后 | 改变隐藏状态组合方式与计算依赖 | 是独立结构选择，不等于“自动无延迟” [4][10] |

“Pfeiffer 只保留一个”不意味着位置可在所有模型中随意替换。对 post-LN、pre-LN、encoder-decoder 和 decoder-only，支持库的具体位置可能不同。

### 5.2 AdapterFusion：先独立学习，再学习组合

AdapterFusion 的典型两阶段流程为：[5]

1. 分别训练各任务 Adapter，保留任务特有知识；
2. 冻结基座和任务 Adapter，训练 Fusion 层，通过注意力机制组合多个 Adapter 输出。

优点是有监督地利用多任务知识、避免直接平均权重；代价是：

- 第二阶段需要组合训练数据与额外 Fusion 参数；
- 推理时需保留并执行多个任务 Adapter，计算和显存高于单 Adapter；
- 组合效果依赖任务关系与训练数据，不能保证任意任务都正向迁移。

它与“加载多个 LoRA 后求平均”不是同一种机制，也不等于简单的运行时任务路由。

### 5.3 AdapterDrop：训练鲁棒性与推理剪枝

AdapterDrop 在训练时随机丢弃部分 Adapter，使模型适应缺少某些模块的情况；推理时可移除部分较早层 Adapter，以在质量和速度之间折中。[6]

它不是“所有 Adapter 都能免费删除”，也不是默认按请求动态决定最优层数。应针对每个任务绘制“保留层数—质量—延迟”曲线，并确认框架是否实现相应剪枝语义。

### 5.4 Compacter：压缩投影矩阵本身

Compacter 将普通瓶颈线性层替换为基于参数化超复数乘法（PHM）的低秩超复数层，并可共享/分解部分权重，进一步降低参数量。[7]

因此把 Compacter 仅描述为“用 Kronecker 积压缩”不完整。其目标是更小的任务模块，而不是自动消除 Adapter 的非线性推理路径；还需核对内核效率、模型支持和与同参数预算普通 Adapter 的质量。

### 5.5 MAD-X：语言与任务模块解耦

MAD-X 面向跨语言迁移，将 language adapter、task adapter 和 embedding 后的 invertible adapter 组合：先学习语言变换，再在目标任务上训练任务模块，迁移时替换语言模块。[8]

这说明 Adapter 的价值不只是“少训参数”，还包括**模块语义与组合接口**。但跨语言零样本效果仍受语言资源、基座多语能力和任务相似性限制，不是任意语言对的无条件保证。

---

## 6. 训练资源与调参

### 6.1 显存构成

Adapter 冻结基座后，同样省去基座参数的梯度和常规优化器状态，但仍保留：

- 完整基座权重；
- 所有基座层为反向传播所需的激活；
- Adapter 自身的参数、梯度、优化器状态与中间激活；
- logits、loss、通信和临时 buffer。

Adapter 比 LoRA 多出瓶颈隐藏状态和额外算子，但真实显存谁高谁低仍取决于秩、瓶颈、目标层、LayerNorm 和实现。不能用保存文件大小代替峰值显存测量。

梯度检查点、减小微批、梯度累积、注意力和交叉熵优化对 Adapter 同样适用。若模型结构本身不受支持，先解决前向正确性，再讨论这些优化。

### 6.2 关键超参数

| 超参数 | 控制什么 | 建议实验方式 |
|---|---|---|
| \(m\) / `reduction_factor` | 瓶颈容量、参数和计算 | 先固定插入结构，对 \(m\) 做数量级/倍数扫描 |
| 插入结构 | 修改哪些子层、串行或并行 | 比较双模块、单模块；不要只比较瓶颈宽度 |
| 插入层范围 | 浅层/深层是否适配 | 依据任务与质量-延迟曲线剪枝，不默认全部层必需 |
| 初始化 | 初始扰动和训练稳定性 | 使用近恒等默认方案，记录是否严格零增量 |
| 学习率 | 新模块与可训练 LN 的更新 | 与全参数分开扫描，必要时为模块/LN 分组 |
| 训练 LN/head | 实际可训练范围 | 明确统计并单独做消融，避免配置误解 |
| dropout / weight decay | 正则化 | 小数据与多任务设置下独立验证 |

不要把 LoRA 的 `r=16` 与 Adapter 的 `m=16` 当作等效容量：前者约束矩阵增量的秩，后者约束每个 token 经过非线性 MLP 的隐藏宽度。

### 6.3 工程配置示意

下面是 Hugging Face `adapters` 生态的配置语义示意，不代表 MiniCPM 已被该库支持：

```python
from adapters import SeqBnConfig

config = SeqBnConfig(
    reduction_factor=16,   # m = hidden_size / 16
    non_linearity="relu",
)
model.add_adapter("education", config=config)
model.train_adapter("education")
# 训练后保存 education 模块；重载时必须使用兼容基座和配置。
```

`DoubleSeqBnConfig` 对应 Houlsby 双插入，`SeqBnConfig` 对应单插入，`ParBnConfig` 对应并行结构。[10] 实际模型加载、激活、保存和训练因果语言模型头的方法，应按锁定版本 API 与模型支持矩阵核验，不能把这段代码当成无需修改的项目训练脚本。

---

## 7. 多任务、持续学习与部署

### 7.1 模块化的真实收益

| 需求 | Adapter 的适配方式 | 必须额外验证 |
|---|---|---|
| 任务顺序到达 | 冻结基座，为新任务新增模块 | 基座 revision、旧模块保留、任务路由 |
| 单共享模型多任务 | 按任务激活相应 Adapter | 批内异构任务调度与吞吐 |
| 跨任务知识共享 | AdapterFusion 或其他组合算子 | 负迁移、额外训练数据、组合推理成本 |
| 跨语言迁移 | 语言/任务模块堆叠 | invertible 模块、语言覆盖与零样本质量 |
| 在线速度优先 | AdapterDrop/减少插入层 | 每个任务的质量损失和尾延迟 |

独立 Adapter 能避免新增任务直接覆盖旧任务参数，但生产系统仍可能因基座升级、tokenizer 变化、共享任务头、错误路由或 Fusion 再训练而回归。版本兼容和全任务测试不可省略。

### 7.2 与 LoRA 的部署差异

| 维度 | 瓶颈 Adapter | LoRA |
|---|---|---|
| 结构改动 | 新增非线性隐藏状态模块 | 在线性层旁增加低秩分支 |
| 单任务静态部署 | 通常仍需执行 Adapter | 可合并回原矩阵 |
| 多任务部署 | 激活、堆叠或融合模块 | 加载、切换或组合低秩分支 |
| 每任务文件 | 小，但大小依瓶颈与层数 | 小，但大小依秩与目标矩阵 |
| 模型/内核支持 | 需要结构级支持 | 线性层替换生态更广，但也有模块限制 |
| 主要测量重点 | 串行路径、kernel、Fusion 成本 | 未合并分支、多 LoRA 调度、量化一致性 |

如果最终系统只允许一个静态任务模型且极度重视端侧 decode 延迟，LoRA 合并通常更简洁。如果系统核心需求是显式语言/任务模块组合，Adapter 的额外结构可能值得付出成本。

---

## 8. 常见误区与失败排查

| 误区/现象 | 正确认识与排查 |
|---|---|
| “所有 Adapter 都是每层两个” | 两个是 Houlsby 原版；Pfeiffer 常用单个，另有并行等结构 |
| “只训练 Adapter 两个矩阵” | 原版还训练每任务 LayerNorm 和任务头；现代实现需看配置 |
| “Adapter 初始必然严格恒等” | 原文是 near-identity；是否严格为零取决于具体初始化和 bias |
| “参数比例 3.6% 是通用最佳点” | 这是 BERT/GLUE 原实验结果，不是 LLM 通用常数 |
| “Adapter 固定增加 20%–30% 延迟” | 延迟依架构、硬件、batch、序列和内核，必须实测 |
| “新任务不覆盖旧参数，所以整个系统永不遗忘” | 基座、共享模块、Fusion 或路由变化仍会导致旧任务回归 |
| “Fusion 等于把任务能力无损相加” | Fusion 需要训练，可能负迁移，并增加多模块推理成本 |
| “训练 loss 降但模型不变” | 检查 Adapter 是否激活、基座/任务头是否正确冻结、梯度是否到达模块 |
| “保存后加载输出不同” | 检查基座版本、活动 Adapter、LN/head 是否保存、组合顺序和 tokenizer |
| “小 batch 下吞吐严重下降” | 分析小矩阵 kernel 与串行开销，比较单模块、剪枝和 LoRA 合并路径 |

---

## 9. 公平评估与项目建议

### 9.1 最小评估矩阵

| 对照组 | 配置 | 目的 |
|---|---|---|
| A0 | 已验证的 LoRA 基线 | 提供质量、显存和部署参照 |
| A1 | Pfeiffer 单 Adapter，固定 \(m\) | 最小瓶颈 Adapter 基线 |
| A2 | Houlsby 双 Adapter，相同 \(m\) | 测量插入位置/模块数量收益与成本 |
| A3 | A1/A2 的不同 \(m\) | 判断瓶颈容量是否限制质量 |
| A4 | 最佳结构 + LN/层范围消融 | 核实额外可训练参数和插入层贡献 |
| A5 | 多任务独立 / Fusion（确有需求时） | 测量迁移收益、旧任务回归和组合成本 |

比较时保持数据、模板、训练 token、评估解码一致，并为各方法合理扫描学习率。除目标质量外，还应报告通用能力、训练峰值显存、每任务文件大小、prefill/decode 吞吐和尾延迟。

### 9.2 MiniCPM5-1B 的条件化建议

1. **先确认支持**：目标模型是否已有可靠的 `adapters` 结构实现，causal LM 训练、保存和重载是否完整。
2. **先明确组合需求**：若只有三个独立教育 SFT 任务，没有跨语言或 Fusion 需求，LoRA 通常具有更简单的部署路径。
3. **端侧必须测 decode**：不要因模块小就推断手机/PC 延迟可接受，尤其关注小 batch 的 kernel 开销。
4. **数学/写作任务不预设瓶颈**：分别扫描 \(m\)，以独立测试表现和跨任务回归决定，而不是把任务名称映射到固定参数比例。
5. **保留全参数或 LoRA 强基线**：若 Adapter 效果不足，先区分数据、优化、插入位置和容量问题，再决定是否增加模块。

### 9.3 交付清单

- [ ] 架构名称、插入位置、层范围、\(d,m,L\)、非线性和初始化。
- [ ] 是否训练 LayerNorm、任务头、invertible 模块及其参数统计。
- [ ] 基座 revision、tokenizer、活动模块名与保存/加载路径。
- [ ] 单任务与组合任务的独立测试、旧任务回归和安全评估。
- [ ] 单 Adapter、剪枝、Fusion 的资源测量与线上 batch/并发条件。
- [ ] 基座升级、任务路由错误和模块缺失时的回滚方案。

---

## 10. 总结

瓶颈 Adapter 用一个小型非线性残差模块改变隐藏状态，在共享冻结基座的同时提供清晰的任务模块边界。其技术核心不是某个固定参数比例，而是**插入位置、瓶颈容量、近恒等初始化、可训练 LayerNorm/任务头以及组合协议**。

与 LoRA 相比，Adapter 通常更难消除额外推理路径，却在任务顺序扩展、AdapterFusion 和跨语言模块组合方面提供独特表达。工程上应以真实任务质量与延迟为依据：需要组合语义时认真研究 Adapter；只需单任务或简单多适配器部署且重视端侧 decode 时，优先保留 LoRA 合并基线。

---

## 参考资料

1. Houlsby et al., [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751), ICML 2019。原始双插入、近恒等初始化、LayerNorm 训练与参数公式。
2. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), ICLR 2022。特定 GPT-2 环境下的 Adapter 延迟对照。
3. Pfeiffer et al., [AdapterHub: A Framework for Adapting Transformers](https://arxiv.org/abs/2007.07779), EMNLP 2020 System Demonstrations。模块化适配框架。
4. He et al., [Towards a Unified View of Parameter-Efficient Transfer Learning](https://arxiv.org/abs/2110.04366), ICLR 2022。串行、并行及其他 PEFT 的统一分析。
5. Pfeiffer et al., [AdapterFusion: Non-Destructive Task Composition for Transfer Learning](https://arxiv.org/abs/2005.00247), EACL 2021。
6. Rücklé et al., [AdapterDrop: On the Efficiency of Adapters in Transformers](https://arxiv.org/abs/2010.11918), EMNLP 2020。
7. Karimi Mahabadi et al., [Compacter: Efficient Low-Rank Hypercomplex Adapter Layers](https://arxiv.org/abs/2106.04647), NeurIPS 2021。
8. Pfeiffer et al., [MAD-X: An Adapter-Based Framework for Multi-Task Cross-Lingual Transfer](https://arxiv.org/abs/2005.00052), EMNLP 2020。
9. Bapna and Firat, [Simple, Scalable Adaptation for Neural Machine Translation](https://arxiv.org/abs/1909.08478), EMNLP 2019。语言模型中插入式适配器的扩展背景。
10. Hugging Face, [Adapters: Adapter Methods](https://docs.adapterhub.ml/methods.html)。`BnConfig`、`DoubleSeqBnConfig`、`SeqBnConfig`、`ParBnConfig`、invertible adapter 与 Compacter 配置。
11. Han et al., [Parameter-Efficient Fine-Tuning for Large Models: A Comprehensive Survey](https://arxiv.org/abs/2403.14608), 2024。PEFT 方法分类背景。
