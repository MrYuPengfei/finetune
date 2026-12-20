# LoRA 类参数高效微调技术与成熟方案调研

> 报告日期：2026-12-08  
> 研究范围：以大语言模型和 Transformer 为主，兼顾多模态与扩散模型中的适配器应用。  
> 资料范围：原始论文、综述、Hugging Face PEFT/TRL 官方文档，以及主流训练与推理框架文档。

## 摘要

LoRA 所属的技术大类是**参数高效微调**（Parameter-Efficient Fine-Tuning，PEFT）。其共同目标不是完全消除训练成本，而是在冻结大部分预训练参数的前提下，仅训练少量新增参数或少量原有参数，从而降低优化器状态、梯度和每任务模型副本的开销。[cite:15](#source-15)[cite:16](#source-16)

- **[CONFIRMED]** LoRA 用低秩矩阵表示权重增量，适配器合并回基础权重后可避免额外推理路径；**[MAJORITY]** 综合论文证据、工具支持和部署成本，可将 LoRA 作为通用基线。[cite:1](#source-1)[cite:19](#source-19)
- **[CONFIRMED]** QLoRA 将冻结的 4-bit 量化基础模型与 LoRA 结合，并引入 NF4、双重量化和分页优化器；**[MAJORITY]** 综合原论文和官方工具支持，可将其作为低显存微调基线。[cite:2](#source-2)[cite:20](#source-20)
- **[CONFIRMED]** DoRA、AdaLoRA、LoRA+、rsLoRA、PiSSA 和 VeRA 分别从权重分解、动态秩预算、学习率、缩放、初始化和参数共享等角度改进 LoRA，但原论文中的收益不能直接外推到所有模型和任务。[cite:3](#source-3)[cite:4](#source-4)[cite:5](#source-5)[cite:6](#source-6)[cite:7](#source-7)[cite:8](#source-8)
- **[MAJORITY]** 工程上可优先采用“LoRA 为通用基线、QLoRA 为低显存基线、DoRA/AdaLoRA 为经验证后的增强方案”。Adapter、Prompt/Prefix/P-Tuning v2、BitFit 和 IA3 也已成熟，但更适合特定任务结构或极端参数预算，而非所有生成式大模型微调的默认选择。[cite:9](#source-9)[cite:10](#source-10)[cite:11](#source-11)[cite:12](#source-12)[cite:13](#source-13)[cite:14](#source-14)
- **[DISPUTED]** “某种 PEFT 方法普遍达到或超过全参数微调”不是可跨模型、跨任务成立的无条件结论。官方 PEFT 文档也明确指出，更少可训练参数意味着更低表达能力，相同性能并无保证。[cite:18](#source-18)

## 1. 概念边界与成熟度标准

### 1.1 LoRA 一类方法不等于所有微调方法

PEFT 描述的是**更新哪些参数、如何参数化更新**。指令微调（SFT）、继续预训练、DPO、RLHF 等描述的是**使用什么数据和训练目标**。两组概念可以组合，例如：

- LoRA + SFT：使用指令数据训练低秩适配器。
- QLoRA + DPO：在量化基础模型上，以低秩适配器进行偏好优化。
- 全参数 + 继续预训练：更新全部权重，以适应大规模领域语料。

DPO 本身通过偏好数据优化策略模型，并不是低秩适配方法；是否使用 LoRA 取决于参数更新方式。[cite:26](#source-26)

### 1.2 本报告的“成熟”判断标准

成熟度是综合工程判断，不代表统一性能排名，主要考察：

1. 是否有公开原始论文和可复现实验。
2. 是否有主流框架实现及持续维护。
3. 是否支持常见的混合精度、量化、分布式训练或部署流程。
4. 是否有明确的保存、加载、合并、切换和回滚路径。
5. 调参复杂度和架构限制是否可控。

据此将方案分为三档：

| 档位 | 含义 |
|---|---|
| 高 | 可作为默认基线，论文、工具链和部署路径均较完整 |
| 中高 | 已有可靠论文与工程实现，适合作为基线之外的对照或增强 |
| 场景化 | 方法本身成熟，但优势依赖任务、模型结构或极端资源约束 |

## 2. 参数高效微调技术全景

统一研究可以将多种 PEFT 方法理解为对模型隐藏状态或权重施加不同形式、不同位置的修改。[cite:15](#source-15) 从工程角度，可分为以下路线：

| 技术路线 | 代表方法 | 训练对象 | 主要优势 | 主要代价 |
|---|---|---|---|---|
| 全参数微调，非 PEFT | Full Fine-Tuning | 全部模型参数 | 表达能力上限高 | 优化器、梯度、模型副本成本最高 |
| 稀疏/选择性更新 | BitFit、LayerNorm Tuning | 偏置或指定层参数 | 实现简单、参数极少 | 表达能力受所选参数限制 |
| 瓶颈适配器 | Houlsby Adapter 等 | 插入网络的小型 MLP | 模块化、多任务扩展清晰 | 通常增加推理计算和延迟 |
| 低秩权重增量 | LoRA、QLoRA、DoRA、AdaLoRA | 低秩矩阵或相关分解参数 | 通用性强，可合并部署 | 仍需反向传播激活，容量受秩和目标层影响 |
| 软提示 | Prompt、Prefix、P-Tuning v2 | 连续提示向量或前缀 | 每任务存储很小，基础模型共享 | 对模型规模、任务类型和提示配置敏感 |
| 激活缩放 | IA3 | 学习得到的缩放向量 | 适配器极小，计算改动少 | 复杂行为塑形的表达能力通常不如权重更新路线 |
| 量化与 PEFT 组合 | QLoRA、LoftQ 等 | 量化冻结权重上的适配器 | 显著降低基础权重显存 | 增加量化配置及训练/部署一致性要求 |

上述分类与 Hugging Face PEFT 官方的 Prompt-based、Layer Tuning、Adapter Methods 分组大体对应；但需注意综述 taxonomy 中 LoRA 属“重参数化”而非“加性/适配器”，加性路线的代表是 Adapter（Houlsby 瓶颈模块），二者是并列路线。[cite:18](#source-18)

## 3. LoRA 的核心机制与工程价值

### 3.1 核心公式

对于预训练权重 \(W_0 \in \mathbb{R}^{d \times k}\)，LoRA 冻结 \(W_0\)，用两个低秩矩阵学习增量：

\[
W = W_0 + \Delta W = W_0 + \frac{\alpha}{r}BA
\]

其中 \(A \in \mathbb{R}^{r \times k}\)，\(B \in \mathbb{R}^{d \times r}\)，且 \(r \ll \min(d,k)\)。单个被适配矩阵的可训练参数量由全量更新的 \(dk\) 降为 \(r(d+k)\)，实际总参数量还取决于适配层数、层形状和秩。[cite:1](#source-1)

### 3.2 为什么成为默认基线

- **训练状态更小**：基础权重不更新，无需为其保存梯度和常规优化器状态。
- **每任务存储更小**：同一基础模型可对应多个轻量适配器。
- **部署路径灵活**：可动态加载适配器，也可将单个适配器合并进基础权重。合并后可避免额外推理路径。[cite:1](#source-1)[cite:19](#source-19)
- **适用模型广**：除语言模型外，LoRA 也广泛用于扩散模型和其他含线性/卷积层的模型。[cite:18](#source-18)

原论文在 GPT-3 175B 的特定实验设置中报告了约 10,000 倍可训练参数缩减和约 3 倍 GPU 显存需求缩减；这些数字是原实验结果，不应作为任意模型上的固定收益承诺。[cite:1](#source-1)

### 3.3 常见误解

**LoRA 并不等于显存需求接近适配器大小。** 基础模型权重仍需加载，反向传播仍需要中间激活；序列长度、微批大小、词表 logits、注意力实现和梯度检查点都会影响峰值显存。LoRA 主要减少可训练参数对应的梯度与优化器状态，而不是消除全部训练开销。[cite:18](#source-18)

**秩越大不必然越好。** 秩控制适配容量，但数据量、目标层、学习率和初始化同样重要。PEFT 文档将 LoRA 推荐为起始方案，同时建议根据任务检查目标层，而不是仅机械增大秩。[cite:19](#source-19)

## 4. LoRA 家族及代表方案

### 4.1 方案对比

| 方法 | 核心改动 | 适用价值 | 主要限制 | 成熟度判断 |
|---|---|---|---|---|
| LoRA | 固定秩的低秩权重增量 | 通用 SFT、领域适配、多任务适配器 | 固定秩和均匀预算未必最优 | 高，默认基线 |
| QLoRA | 4-bit 冻结基础权重 + LoRA | 单卡或低显存训练大模型 | 量化内核、硬件和部署组合需核验 | 高，低显存基线 |
| DoRA | 将权重分为幅度与方向，方向使用 LoRA 更新 | 希望缩小 LoRA 与全参数微调差距 | 训练和参数管理略复杂于 LoRA | 中高，优先增强候选 |
| AdaLoRA | 按重要性动态分配秩预算 | 总参数预算严格、不同层重要性差异明显 | 需管理预算调度、初始/最终秩等配置 | 中高，预算敏感场景 |
| LoRA+ | 为 A、B 矩阵设置不同学习率 | 几乎不改变结构的情况下改善优化 | 增加学习率比例超参数 | 中高，可作为 LoRA 对照 |
| rsLoRA | 将缩放从 \(\alpha/r\) 改为 \(\alpha/\sqrt{r}\) | 需要探索较高秩时稳定缩放 | 仍需验证学习率与秩的联动 | 中高，秩搜索时有用 |
| PiSSA | 用主奇异值/奇异向量初始化适配器 | 改善初始化与收敛 | 初始化需要 SVD 或近似 SVD | 中高，已有官方集成路径 |
| VeRA | 跨层共享冻结随机低秩矩阵，仅训练缩放向量 | 极大量任务或用户适配器存储 | 应用广度和默认工具链不及 LoRA | 场景化至极小存储 |
| LoHa、LoKr、OFT 等 | Hadamard、Kronecker 或正交参数化 | 特定模型、研究或生成模型工作流 | 不能默认替代 LLM 的 LoRA 基线 | 场景化 |

### 4.2 QLoRA：低显存成熟方案

QLoRA 反向传播时穿过冻结的 4-bit 量化基础模型，将梯度传入 LoRA 适配器。原论文的三个关键组件是 4-bit NormalFloat（NF4）、双重量化和分页优化器；原研究报告在单张 48GB GPU 上微调 65B 模型，并在其实验中保持 16-bit 微调任务表现。[cite:2](#source-2)

工程上可将 QLoRA 理解为**量化基础模型 + 高精度适配器训练**，而非简单地把所有训练张量都转成 4-bit。PEFT 官方量化指南提供了 bitsandbytes 4-bit 与 LoRA 的组合流程。[cite:20](#source-20)

适用条件：

- 基础权重加载已成为主要显存瓶颈。
- 训练框架、量化后端、硬件和目标模型组合已经验证。
- 能接受额外的量化配置与部署一致性测试。

不应直接套用原论文的模型规模与显存数字。长序列、大词表和较大微批仍可能使激活或 logits 成为主要瓶颈。

### 4.3 DoRA：质量优先的增强候选

DoRA 将预训练权重分解为幅度和方向，方向部分通过 LoRA 更新。原论文在 LLaMA、LLaVA 和 VL-BART 的常识推理、视觉指令微调及图文/视频文本理解实验中报告了相对 LoRA 的一致改进，并指出合并后无额外推理开销。[cite:4](#source-4)

更适合以下情况：

- 已有稳定 LoRA 基线，但验证集仍存在可复现的能力差距。
- 愿意增加少量训练复杂度和显存/计算开销，换取潜在质量收益。
- 能在相同数据、目标层和近似参数预算下进行公平对照。

DoRA 不应在未做对照时被视为 LoRA 的必然上位替代。

### 4.4 AdaLoRA：自适应秩预算

AdaLoRA 以类似奇异值分解的形式参数化增量，根据重要性剪枝不重要的奇异值，把更多参数预算分配给重要权重矩阵。原论文在低预算设置中报告了相对基线的明显改善。[cite:3](#source-3) PEFT 官方文档也提供了独立实现与配置入口。[cite:18](#source-18)

它解决的是“**把有限秩预算放在哪里**”，而不是单纯降低总秩。代价是需要理解总预算、目标平均秩、初始/最终预算及调度过程；若训练预算允许先建立 LoRA 基线，通常更容易定位数据和优化问题。

### 4.5 LoRA+、rsLoRA 与 PiSSA：低成本改进点

- **LoRA+**：原论文指出相同学习率不利于大宽度模型中的有效特征学习，因此为 A、B 矩阵采用不同学习率。其优势是结构改动小，适合加入 LoRA 超参数搜索。[cite:5](#source-5)
- **rsLoRA**：将秩相关缩放改为 \(\alpha/\sqrt{r}\)，用于避免原始缩放在秩增大时出现的梯度塌缩问题。适合较大范围的秩搜索；比较时应明确区分缩放规则，并重新核验学习率与秩的联动。[cite:8](#source-8)
- **PiSSA**：以原始权重的主奇异成分初始化适配器，冻结残余成分。PEFT 已提供 `init_lora_weights="pissa"` 及近似迭代配置；初始化阶段的 SVD 成本需要纳入实验。[cite:6](#source-6)[cite:19](#source-19)

这三种方法分别作用于**优化器学习率、秩缩放和初始化**，可与目标层选择共同搜索，但组合过多会显著增加调参空间。

### 4.6 VeRA：极小适配器存储

VeRA 在所有层共享一对冻结的随机低秩矩阵，仅学习小型缩放向量。原论文在 GLUE、E2E、图像分类及 7B/13B 指令微调上验证了有效性。[cite:7](#source-7)

其突出价值是大量用户或任务适配器的存储，而不是必然降低全部训练显存。若主要目标是通用生成任务质量、广泛模型兼容和成熟部署，LoRA 仍应作为首个基线。

## 5. 非 LoRA 的成熟 PEFT 方案

### 5.1 瓶颈 Adapter

Houlsby 等提出的 Adapter 在 Transformer 中插入小型瓶颈 MLP，冻结原网络，仅训练每任务适配器。原论文在 GLUE 上报告以每任务约 3.6% 的参数达到全参数微调结果的 0.4% 以内差距；该数字对应其 BERT 实验设置。[cite:9](#source-9)

优势是多任务扩展和模块边界清晰；不足是额外网络层通常不能像标准 LoRA 那样简单合并为完全相同的原始推理路径。若在线服务对延迟敏感，应实测适配器开启后的吞吐和尾延迟。

### 5.2 Prompt Tuning、Prefix-Tuning 与 P-Tuning v2

- **Prompt Tuning**只学习输入处的连续软提示。原论文发现其竞争力随 T5 模型规模增长而提高，在大模型上可缩小与全量模型微调的差距。[cite:11](#source-11)
- **Prefix-Tuning**优化一组可被后续 token 访问的连续前缀（可理解为虚拟 token），原论文在 GPT-2 表格生成和 BART 摘要任务上仅学习约 0.1% 参数，并在低数据设置中显示了优势。[cite:10](#source-10)
- **P-Tuning v2**采用深层提示，将可训练提示扩展到更深层；原论文在多规模和多种 NLU 任务上报告约 0.1%–3% 可调参数即可接近全参数微调。[cite:12](#source-12)

这些方法适合共享冻结模型、每任务存储极小的场景。对于现代解码器式 LLM 的复杂指令跟随和领域行为塑形，是否优于 LoRA 必须在目标任务上验证，不能仅依据早期 NLU 或生成任务结果。

### 5.3 BitFit

BitFit 只更新模型中的偏置项。原论文在 BERT 和小到中等规模训练数据上展示了与全参数微调竞争的结果。[cite:13](#source-13)

其优点是简单、参数少、几乎不改变模型结构；局限是原始证据主要来自掩码语言模型和判别式任务。将其直接作为现代大模型复杂生成微调的默认方案，超出了原论文证据范围。

### 5.4 IA3

IA3 使用学习向量缩放注意力中的 key、value 以及前馈网络中间激活。原论文将其用于 T-Few，并在少样本任务中展示了参数高效微调相对上下文学习的精度与推理成本优势。[cite:14](#source-14) PEFT 官方实现也将其定位为极小适配器方案。[cite:21](#source-21)

适合：

- 极端适配器大小限制。
- 少样本任务。
- 希望通过极小改动获得任务偏置的场景。

若需要较大幅度改变生成风格、任务策略或领域行为，应同时与 LoRA 对照。

## 6. 可直接落地的成熟组合方案

### 6.1 通用指令微调：BF16/FP16 LoRA

**推荐作为第一条完整实验链路。**

- 冻结基础模型，使用 LoRA 训练指令数据。
- 以官方模型适配配置为起点，优先验证目标模块是否覆盖注意力和 MLP 中需要调整的线性层。
- PEFT 文档指出，QLoRA 风格配置可使用 `target_modules="all-linear"`；相比只适配 query/value，这会改变参数量和能力上限。[cite:19](#source-19)
- 先建立小规模 LoRA 基线，再调整秩、学习率、训练轮次和目标层。
- 部署时可选择合并权重以简化单模型推理，或保留适配器以便回滚和多任务切换。

适合数据质量较高、需要稳定复现、希望兼顾质量与训练成本的通用 SFT。

### 6.2 单卡或显存受限：4-bit QLoRA

**推荐作为低显存基线。**

- 使用 4-bit NF4 加载冻结基础模型。
- 启用双重量化；在支持的场景使用分页优化器处理显存峰值。[cite:2](#source-2)
- 使用 LoRA 适配器，并根据容量需求选择目标层。
- 配合梯度检查点、较小的微批和梯度累积控制激活显存。
- 固定序列长度、微批、量化配置和基础模型版本，记录实际峰值显存。

如果 LoRA BF16 已能稳定运行且显存充足，QLoRA 不是必然更优；量化主要用于资源约束，而不是质量保证。

### 6.3 质量增强：DoRA 或 AdaLoRA 对照

当初始 LoRA 未达到目标时，建议按以下顺序排查：

1. 数据质量、标签一致性、训练/验证泄漏和评估方法。
2. 学习率、训练轮次、目标模块及秩是否不足或过量。
3. 在相同数据和近似预算下比较 DoRA。
4. 参数预算严格时比较 AdaLoRA。
5. 若 PEFT 仍稳定不足且资源允许，再评估选择性全层训练或全参数微调。

该顺序避免用更复杂算法掩盖数据或训练配置问题。

### 6.4 多任务、多租户：共享基础模型 + 多 LoRA

每任务或每租户保存独立 LoRA，线上按请求选择适配器。vLLM 官方文档提供 LoRA 加载、动态服务及相应配置能力，可作为多适配器推理的评估入口。[cite:25](#source-25)

- 需要热切换、独立更新和快速回滚时，保留独立适配器。
- 只有一个固定任务且追求最简单推理图时，可合并进基础模型。
- 不应把多个独立 LoRA 简单平均后默认认为能力会叠加。PEFT 提供 TIES、DARE 等多适配器合并方法，但仍需检查冲突、词表变化和任务性能。[cite:27](#source-27)

### 6.5 指令微调后进行偏好优化：SFT + DPO + LoRA/QLoRA

先通过 SFT 建立任务能力和输出格式，再使用偏好数据进行 DPO。LoRA/QLoRA 负责降低参数更新成本，DPO 负责偏好目标，两者解决不同问题。[cite:26](#source-26)

TRL 的 SFTTrainer 支持标准文本和对话数据，并与 Hugging Face 后训练生态集成，可作为自定义训练管线的起点。[cite:23](#source-23)

### 6.6 全参数微调的保留条件

以下情况应将全参数或更大范围的选择性训练纳入对照，而不是持续叠加 LoRA 变体：

- 多组 PEFT 配置在可靠验证集上均明显不足。
- 需要大范围更新嵌入、特殊模块或模型中未被目标适配器覆盖的部分。
- 领域迁移规模较大，且有足够高质量数据与分布式训练资源。
- 业务目标更重视能力上限，而非每任务存储和训练成本。

## 7. 工程工具链

| 工具 | 角色 | 适合场景 | 注意事项 |
|---|---|---|---|
| Hugging Face PEFT | LoRA、AdaLoRA、IA3、软提示等算法实现 | 自定义训练、研究和生产基线 | 不同方法对量化、合并、多适配器和层类型支持不同[cite:17](#source-17)[cite:18](#source-18) |
| Transformers + TRL | 模型加载、SFT 与后训练流程 | 需要完全控制数据、损失和评估 | 需锁定版本并检查聊天模板[cite:23](#source-23) |
| Accelerate + DeepSpeed/FSDP | 混合精度、分布式和显存优化 | 多卡训练、较大模型 | PEFT 与分布式策略的组合需按模型验证[cite:17](#source-17) |
| bitsandbytes | 4/8-bit 量化及相关训练支持 | QLoRA、低显存加载 | 核验硬件、量化类型和保存/部署路径[cite:20](#source-20) |
| LLaMA-Factory | 低代码/无代码统一微调平台 | 快速比较多模型、多算法和训练阶段 | 官方文档列出 LoRA、QLoRA、DoRA、LoRA+、PiSSA 等，但仍需固定配置复测[cite:22](#source-22)[cite:24](#source-24) |
| Axolotl | 配置驱动的开源后训练框架 | YAML 管理实验、复用训练配方 | 模型与分布式特性更新快，应锁定版本[cite:28](#source-28) |
| Unsloth | 针对训练速度和显存的优化实现 | 支持模型上的资源优化 | 官方指南区分 LoRA 与 QLoRA；使用前核验模型和算子支持[cite:29](#source-29) |
| vLLM | 高吞吐推理及 LoRA 服务 | 单模型或多 LoRA 在线部署 | 检查最大秩、模块支持和动态加载配置[cite:25](#source-25) |

推荐的工具链组合：

- **需要可控、可扩展**：Transformers + PEFT + TRL + Accelerate。
- **需要低代码快速实验**：LLaMA-Factory。
- **需要配置驱动和团队训练配方**：Axolotl。
- **需要针对支持模型进一步优化速度/显存**：评估 Unsloth，并保留标准 PEFT 基线。
- **需要多 LoRA 在线服务**：评估 vLLM 的 LoRA 功能。

## 8. 选型决策

### 8.1 快速决策表

| 场景 | 首选方案 | 第二对照 | 不建议的直接做法 |
|---|---|---|---|
| 通用 LLM 指令微调 | LoRA | DoRA 或 LoRA+ | 未建基线就组合大量变体 |
| 单卡显存不足 | QLoRA | 更长序列优化、梯度检查点 | 仅依据参数规模估算显存 |
| 严格适配器参数预算 | AdaLoRA 或 IA3 | VeRA | 默认所有层应使用相同秩 |
| 多任务/多租户 | 多 LoRA | 瓶颈 Adapter | 未经验证直接合并全部适配器 |
| 少样本分类或任务偏置 | IA3、BitFit 或 Prompt 系列 | LoRA | 将早期 BERT/T5 结果直接外推到所有 LLM |
| 低数据生成任务 | Prefix-Tuning 可作为对照 | LoRA | 只比较训练损失 |
| 偏好对齐 | LoRA/QLoRA + DPO | 全参数 DPO，资源允许时 | 将 DPO 当作 PEFT 算法 |
| PEFT 多次验证仍不足 | 选择性全层或全参数微调 | 更高秩 LoRA/DoRA | 持续盲目增加秩 |

### 8.2 实际决策顺序

1. 先确认不训练的提示、检索或工具调用是否已经满足要求，避免为动态知识或简单格式问题进行不必要微调。[cite:18](#source-18)
2. 建立简单、可复现的 LoRA 或 QLoRA 基线。
3. 优先检查数据、学习率、目标层和训练轮次。
4. 根据明确瓶颈选择变体：质量差距看 DoRA，预算分配看 AdaLoRA，优化问题看 LoRA+/rsLoRA，初始化看 PiSSA，适配器存储看 VeRA/IA3。
5. 对最终候选进行任务质量、通用能力保持、训练成本、推理延迟和部署一致性的统一验收。

## 9. 实验设计与验收清单

### 9.1 公平比较原则

- 固定基础模型版本、tokenizer、聊天模板、训练数据和数据顺序策略。
- 固定训练/验证/测试划分，清除重复样本和测试集泄漏。
- 尽量匹配有效批大小、序列长度、训练 token 数和评估解码参数。
- 比较变体时记录可训练参数、目标模块和实际峰值资源，而非只比较秩。
- 至少保留一个简单 LoRA 基线；资源允许时增加全参数或更强基线。

### 9.2 必测指标

| 维度 | 建议指标 |
|---|---|
| 目标任务质量 | 准确率、F1、任务专用指标或经人工校准的成对评价 |
| 通用能力保持 | 与业务相关的通用能力回归集，检查灾难性遗忘 |
| 训练资源 | 峰值显存、训练时间、吞吐、可训练参数量 |
| 存储与运维 | 适配器大小、加载时间、切换时间、回滚成本 |
| 推理性能 | 合并与未合并两种路径的吞吐、首 token 延迟和尾延迟 |
| 稳定性 | 多随机种子或重复实验，记录失败和发散情况 |
| 部署一致性 | 量化加载、合并权重和线上推理结果的差异 |

QLoRA 原论文同时指出部分聊天机器人基准并不可靠，因此开放式生成任务不宜只依赖单一自动评价或单一 LLM 评审。[cite:2](#source-2)

### 9.3 交付物清单

- 基础模型的精确名称、版本或修订哈希。
- 适配器配置、目标模块、秩、alpha、dropout 和初始化方式。
- 数据版本、清洗规则、聊天模板和训练参数。
- 训练框架、量化后端及依赖版本。
- 验证报告、通用能力回归结果和资源测量结果。
- 合并或未合并模型的推理一致性检查。
- 数据、基础模型和适配器的许可证及使用限制。

## 10. 风险与局限

1. **原论文结果不可直接横向拼接。** 不同论文使用的模型、数据、秩、目标层和评估协议不同，报告中的数字只用于说明原始证据，不构成统一排行榜。
2. **PEFT 不是免费训练。** 激活、logits、注意力、数据加载和分布式通信仍可能成为瓶颈。
3. **量化训练与线上量化不是同一件事。** 需要分别验证训练量化配置、适配器保存方式、合并过程和线上推理后端。
4. **适配器与基础模型强绑定。** 基础权重、词表或目标模块命名变化可能导致加载失败或静默性能下降。
5. **多适配器合并存在干扰。** TIES、DARE 等提供合并手段，但不能保证所有能力无损叠加。[cite:27](#source-27)
6. **模型结构支持并不一致。** MoE、卷积、嵌入和多模态模块需要单独确认 PEFT 方法支持情况。[cite:18](#source-18)
7. **能力保持需要主动测试。** PEFT 官方方法指南明确建议测量既有知识保持情况。[cite:18](#source-18)

## 11. 结论

对于“LoRA 一类的微调有哪些、哪些已经成熟”的问题，可归纳为：

1. **通用首选 LoRA**：机制简单、工具链完整、可合并部署，应作为所有复杂变体的对照基线。[cite:1](#source-1)[cite:19](#source-19)
2. **低显存首选 QLoRA**：4-bit 冻结基础模型与 LoRA 的组合已有明确论文和官方工程路径。[cite:2](#source-2)[cite:20](#source-20)
3. **质量增强优先比较 DoRA、LoRA+、rsLoRA 或 PiSSA**：分别针对权重分解、学习率、秩缩放和初始化；应根据瓶颈选择，而不是全部叠加。[cite:4](#source-4)[cite:5](#source-5)[cite:6](#source-6)[cite:8](#source-8)
4. **预算严格时选择 AdaLoRA、IA3 或 VeRA**：分别面向动态秩预算、极小激活缩放向量和极小共享随机矩阵适配器。[cite:3](#source-3)[cite:7](#source-7)[cite:14](#source-14)
5. **Adapter、Prompt/Prefix/P-Tuning v2、BitFit 属于成熟但场景化方案**：是否适合现代 LLM 任务必须由目标数据上的对照实验决定。[cite:9](#source-9)[cite:10](#source-10)[cite:11](#source-11)[cite:12](#source-12)[cite:13](#source-13)
6. **最终选型应由统一验收决定**：任务效果、能力保持、显存、训练时间、推理延迟和部署维护成本缺一不可。

## Sources

<a id="source-1"></a>[cite:1] Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), 2021.

<a id="source-2"></a>[cite:2] Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314), 2023.

<a id="source-3"></a>[cite:3] Zhang et al., [AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.10512), ICLR 2023.

<a id="source-4"></a>[cite:4] Liu et al., [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353), ICML 2024.

<a id="source-5"></a>[cite:5] Hayou et al., [LoRA+: Efficient Low Rank Adaptation of Large Models](https://arxiv.org/abs/2402.12354), 2024.

<a id="source-6"></a>[cite:6] Meng et al., [PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models](https://arxiv.org/abs/2404.02948), 2024.

<a id="source-7"></a>[cite:7] Kopiczko et al., [VeRA: Vector-based Random Matrix Adaptation](https://arxiv.org/abs/2310.11454), ICLR 2024.

<a id="source-8"></a>[cite:8] Kalajdzievski, [A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732), 2023.

<a id="source-9"></a>[cite:9] Houlsby et al., [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751), 2019.

<a id="source-10"></a>[cite:10] Li and Liang, [Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://arxiv.org/abs/2101.00190), 2021.

<a id="source-11"></a>[cite:11] Lester et al., [The Power of Scale for Parameter-Efficient Prompt Tuning](https://arxiv.org/abs/2104.08691), EMNLP 2021.

<a id="source-12"></a>[cite:12] Liu et al., [P-Tuning v2: Prompt Tuning Can Be Comparable to Fine-tuning Universally Across Scales and Tasks](https://arxiv.org/abs/2110.07602), ACL 2022.

<a id="source-13"></a>[cite:13] Ben-Zaken et al., [BitFit: Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models](https://arxiv.org/abs/2106.10199), ACL 2022.

<a id="source-14"></a>[cite:14] Liu et al., [Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning](https://arxiv.org/abs/2205.05638), 2022.

<a id="source-15"></a>[cite:15] He et al., [Towards a Unified View of Parameter-Efficient Transfer Learning](https://arxiv.org/abs/2110.04366), ICLR 2022.

<a id="source-16"></a>[cite:16] Han et al., [Parameter-Efficient Fine-Tuning for Large Models: A Comprehensive Survey](https://arxiv.org/abs/2403.14608), 2024.

<a id="source-17"></a>[cite:17] Hugging Face, [PEFT Documentation](https://huggingface.co/docs/peft/index).

<a id="source-18"></a>[cite:18] Hugging Face, [PEFT Methods Overview](https://raw.githubusercontent.com/huggingface/peft/main/docs/source/methods/overview.md).

<a id="source-19"></a>[cite:19] Hugging Face, [PEFT LoRA Guide](https://huggingface.co/docs/peft/main/en/package_reference/lora).

<a id="source-20"></a>[cite:20] Hugging Face, [PEFT Quantization Guide](https://huggingface.co/docs/peft/main/en/developer_guides/quantization).

<a id="source-21"></a>[cite:21] Hugging Face, [PEFT IA3 Guide](https://huggingface.co/docs/peft/main/en/package_reference/ia3).

<a id="source-22"></a>[cite:22] LLaMA-Factory, [Official Documentation](https://llamafactory.readthedocs.io/en/latest/).

<a id="source-23"></a>[cite:23] Hugging Face, [TRL SFTTrainer Documentation](https://huggingface.co/docs/trl/main/en/sft_trainer).

<a id="source-24"></a>[cite:24] Zheng et al., [LlamaFactory: Unified Efficient Fine-Tuning of 100+ Language Models](https://arxiv.org/abs/2403.13372), ACL 2024 System Demonstration.

<a id="source-25"></a>[cite:25] vLLM, [Serving LoRA Adapters](https://docs.vllm.ai/en/latest/features/lora/).

<a id="source-26"></a>[cite:26] Rafailov et al., [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290), 2023.

<a id="source-27"></a>[cite:27] Hugging Face, [PEFT Model Merging Guide](https://huggingface.co/docs/peft/main/en/developer_guides/model_merging).

<a id="source-28"></a>[cite:28] Axolotl, [Official Documentation](https://docs.axolotl.ai/).

<a id="source-29"></a>[cite:29] Unsloth, [Fine-tuning LLMs Guide](https://docs.unsloth.ai/get-started/fine-tuning-llms-guide).
