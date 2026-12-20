# 参数高效微调（PEFT）研究综述：从结构插件到表示编辑

**语料与说明**：本报告整合 `doc/ref-pdf/peft-ref-pdf/` 中 30 篇 PEFT 核心文献与 4 篇背景文献（BERT、FLAN、InstructGPT、DPO）。PDF 解析产物位于 `doc/ref-pdf/recognize/`，逐篇笔记见 `doc/note/peft-ref-notes/*.research.by-AI.md`，题录见 `doc/ref-pdf/peft-refs.bib`。文中数据取自各论文摘要或正文；路线归纳、代表性作者选择及未来趋势属于本报告基于这些文献所作的分析，而非论文原文结论。引用采用作者-年份制。

## 01 研究背景与意义

大模型的能力来自“大规模预训练 + 下游适配”这一两段式范式。BERT 证明了一个统一基座可以通过轻量任务头迁移到 11 类 NLP 任务（Devlin et al., 2019），FLAN 与 InstructGPT 则把“适配”从任务层推向指令与人类偏好层（Wei et al., 2022；Ouyang et al., 2022）。问题随之出现：当基座从 1 亿参数涨到 1750 亿，全量微调意味着每个任务、每个用户、每个领域都保存一份完整副本。LoRA 给出的测算是，GPT-3 175B 为每个任务部署独立实例“成本高到不可行”；它用低秩分解把可训练参数减少 10,000 倍、显存减少 3 倍（Hu et al., 2022）。QLoRA 进一步把 65B 模型的微调压进单张 48GB 显卡（Dettmers et al., 2023）。

PEFT 的意义不只是“省显存”，它改变了模型定制的经济结构：

- **存储与部署**：一个基座挂多个适配器，任务切换从“换模型”变成“换权重增量”，多租户服务成为可能。
- **训练门槛**：在论文给定的配置与硬件条件下，单张消费级或数据中心显卡可完成部分 7B–65B 模型的适配；是否可行仍取决于序列长度、批量、量化格式与可用显存。
- **知识复用**：adapter 可插拔、可组合（Pfeiffer et al., 2021），为持续学习与模型路由提供基础设施。
- **对齐与个性化**：LoRA/QLoRA 与 DPO 组合，把“偏好对齐”的成本降到单卡小时级（Rafailov et al., 2023）。
- **新的研究问题**：参数效率之外，更新是否保持语义结构、是否占上下文、是否可合并、是否可服务化，成为同等重要的设计维度。

## 02 研究现状

### 2.1 综述四类分类与本文研究对象

Han 等人的综述按计算流把 PEFT 分为加性（Additive）、选择性（Selective）、重参数化（Reparameterized）和混合（Hybrid）四类。以下保留本文对后续方法的组织，但分类归属以该综述为准：Adapter、软提示与 IA³ 属加性；BitFit 等属选择性；LoRA、AdaLoRA、DoRA、VeRA、LoRA+ 与 Compacter 属重参数化；UniPELT、MAM Adapter、NOAH/AUTOPEFT、LLM-Adapters 属混合。

**（1）加性（Additive）：Adapter 与软提示/激活变换。** Houlsby 等人在每层 attention 与 FFN 后插入瓶颈模块，冻结 BERT 主干，仅训练 3.6% 参数，GLUE 上距全量微调 0.4 个百分点（Houlsby et al., 2019）。AdapterFusion 把“各自学 adapter”与“学习融合”拆成两阶段，在 16 个 NLU 任务上优于全量微调与多任务学习（Pfeiffer et al., 2021）。Compacter 用 Kronecker 积与超复数乘法把参数压到 0.047%，低资源场景反超全量微调（Karimi Mahabadi et al., 2021；综述将其归入重参数化方向）。LLaMA-Adapter 以零初始化门控注意力、约 1.2M 参数完成 7B 模型的指令微调（Zhang et al., 2024）。UniPELT 是混合类方法，用三组门控把 adapter、prefix、LoRA 组合起来（Mao et al., 2022）。串行 adapter 结构清晰、可解释，但会增加推理路径上的计算。

**（2）重参数化（Reparameterized）：LoRA 及低秩变体。** LoRA 假设权重更新具有低秩性，用 ΔW=BA 逼近，训练后合并回原权重，推理零额外开销（Hu et al., 2022）。这使它成为工程主流，并衍生出一条密集的改进链：AdaLoRA 按重要性动态分配秩预算（Zhang et al., 2023）；QLoRA 用 NF4、双重量化与分页优化器把基座压到 4-bit（Dettmers et al., 2023）；DoRA 把权重拆成幅度与方向分别学习（Liu et al., 2024）；LoRA+ 为 A、B 设不同学习率，换来 1–2% 提升与最高约 2 倍加速（Hayou et al., 2024）；VeRA 共享随机矩阵、只学缩放向量，把参数降到 LoRA 的约 1/10（Kopiczko et al., 2024）；Compacter 也属综述的重参数化方向，用 Kronecker 积与超复数乘法降低 adapter 权重复杂度（Karimi Mahabadi et al., 2021）；PiSSA 用主奇异成分初始化，GSM8K 上 72.86% 对 LoRA 的 67.7%，QPiSSA 86.05% 对 QLoRA 的 81.73%（Meng et al., 2024）；LoFT 把 Adam 一阶/二阶动量也投影到低秩子空间，省掉 α 调参（Tastan et al., 2026）；GateRA 在 LoRA 分支上加 token 级门控（Ou et al., 2026）。

**（3）加性（Additive，续）：输入侧软提示。** Prefix-Tuning 在每层 K/V 前拼可训练前缀，0.1% 参数在低资源生成任务上反超全量微调（Li and Liang, 2021）。Prompt Tuning 把软提示简化为输入前的一段向量，T5-11B 上追平全量微调（Lester et al., 2021）。P-Tuning v2 把提示铺到每一层，在 330M–10B 的 NLU 与序列标注任务上全面可比全量微调（Liu et al., 2022a）。这类方法参数极少、实现简单，但占用上下文长度，生成任务稳定性弱于 LoRA。

**（4）选择性（Selective）与扩展方法。** BitFit 只调 bias，BERT-base/large 上约 0.09%/0.08% 参数，中小数据上追平全量微调（Ben Zaken et al., 2022）。IA³ 属综述的加性激活变换：只学 K、V、FFN 的缩放向量，0.01% 参数，在 few-shot 上优于 in-context learning（Liu et al., 2022b）。OFT 用正交变换保持超球能量，服务扩散模型适配（Qiu et al., 2023）。ReFT 直接在隐藏表示上做低秩线性干预，参数效率比 LoRA 高 15–65 倍（Wu et al., 2024）。TARE 在 FFN 后按 token 选 top-k 表示编辑器，仅 0.0392% 参数，在 LLaMA-3-8B 知识推理 86.7%、数学推理 76.7%，RoBERTa GLUE 88.3%（Wang and Zhao, 2026）。Subtractive Fine-tuning 反向操作，把冗余模块替换为 filter block，参数减少 12%，VTAB 上 74.04% 对全量微调 65.57%（Jiang et al., 2026b）。

### 2.2 主要方法对比（按综述四类归纳）

| 综述类别 | 代表方法 | 可训练参数占比 | 推理开销 | 主要优势 | 主要短板 |
|---|---|---|---|---|---|
| 加性：Adapter | Houlsby、AdapterFusion、LLaMA-Adapter | 0.047%–3.6% | 串行增层，吞吐下降 | 模块化、可插拔、多任务融合 | 推理变慢，跨任务不共享 |
| 加性：软提示/激活变换 | Prefix-Tuning、Prompt Tuning、P-Tuning v2、IA³、SSF、IPA | 0.01%–3% | 占用上下文与 KV 计算 | 参数极少，不改结构 | 挤占输入长度，生成任务不稳 |
| 选择性 | BitFit、Diff Pruning、FishMask、LT-SFT | 0.01%–0.09% | 多数为零或很小 | 实现简单、参数极少 | 表达能力受所选参数限制 |
| 重参数化 | LoRA、AdaLoRA、QLoRA、DoRA、LoRA+、VeRA、Compacter、PiSSA、LoFT、GateRA | 约 0.01%–1%（随 rank） | 合并后为零 | 效果接近全量微调，易部署 | 低秩容量有限，rank/目标模块依赖经验 |
| 混合 | UniPELT、S4、MAM Adapter、NOAH/AUTOPEFT、LLM-Adapters | 取决于组合 | 取决于组合 | 可组合多种方法优势 | 设计与调参成本高 |
| 扩展方向（非综述原始四类） | OFT、ReFT、TARE、SFP | 按干预维度 | 多数为零或很小 | 极省参数，可解释 | 容量小，复杂任务易触顶，通用性待验证 |

### 2.3 2024–2026 年的五个新动向

1. **从“改权重”扩展到“改表示 / 改 token”。** ReFT 在其评测设置中以比低秩权重更新更少的参数取得有竞争力的效果（Wu et al., 2024）；TARE 把编辑细化到 token 级（Wang and Zhao, 2026）；GateRA 则给 LoRA 加 token 门控（Ou et al., 2026）。这三条路线共同表明，输入相关的表示或参数调制是值得研究的方向；它们并未在所有任务上证明统一的、输入无关的更新必然次优。
2. **对齐优化器动力学。** LoFT 不再改结构，而是把 Adam 的动量与方差投影到低秩子空间，使低秩训练“像”全量训练（Tastan et al., 2026）；LoRA+ 用学习率比例修正大宽度下的特征学习（Hayou et al., 2024）。低秩的瓶颈可能不在表达力，而在优化过程。
3. **结构化扩容。** TuckA 用 Tucker 分解把多个小专家装进一个 3D 张量，分层组织、批级路由（Lei et al., 2026），回应“单一低秩矩阵覆盖不了复杂数据多样性”的问题。
4. **几何与结构保持。** OFT 用正交变换保持超球能量（Qiu et al., 2023）；MPS-Tuning 用 Gram 矩阵对齐保持语义流形，并理论上近似 Gromov-Wasserstein 上界（Chen et al., 2026）。适配不再只问“调多少参数”，还问“调完什么不能变”。
5. **数据与约束侧的效率。** DUCL 用难度-效用联合打分重排课程（Jiang et al., 2026a）；Skill-Aware 蒸馏只选 1,000 条弱技能样本，在 5 个数学基准上比随机 SFT 高 1.6%/1.4%（Zhang et al., 2026）；DP-SFT 把隐私噪声只注入任务子空间（Zheng et al., 2026）；TraDy 用动态通道重采样做到 99% 激活稀疏、97% 权重导数 FLOPs 下降（Quélennec et al., 2026）。**效率竞争正从“参数”扩展到“数据、隐私、内存”。**

### 2.4 30 篇核心文献清单

> 注：下表“路线”列是本文按具体机制细分的分析标签，不替代综述的 Additive / Selective / Reparameterized / Hybrid 四类 taxonomy。具体地，Compacter 归入重参数化，IA³ 归入加性，UniPELT 归入混合；OFT、ReFT、TARE、数据选择与隐私类工作属于综述之后或综述之外的扩展方向。

| # | 年份 | 文献 | 路线 | 一句话贡献 |
|---|---|---|---|---|
| 1 | 2019 | Houlsby et al. | Adapter | 首次以 3.6% 参数逼近全量微调 |
| 2 | 2020 | Pfeiffer et al. | Adapter | 两阶段 adapter 融合，16 任务超全量微调 |
| 3 | 2021 | Karimi Mahabadi et al. | Adapter | Kronecker/PHM 把参数压到 0.047% |
| 4 | 2021 | Li and Liang | Prompt | 每层 K/V 前缀，0.1% 参数反超低资源全量微调 |
| 5 | 2021 | Lester et al. | Prompt | 软提示随规模追平全量微调 |
| 6 | 2021 | Liu et al. | Prompt | 深层 prompt，NLU 全域可比全量微调 |
| 7 | 2021 | Hu et al. | LoRA | 低秩重参数化，合并后零推理开销 |
| 8 | 2022 | Ben Zaken et al. | Sparse | 只调 bias，0.08% 参数 |
| 9 | 2022 | Liu et al. | Sparse | IA3：三组缩放向量，0.01% 参数 |
| 10 | 2022 | Mao et al. | Hybrid | 门控组合 LoRA/prefix/adapter |
| 11 | 2023 | Zhang et al. | LoRA | AdaLoRA：按重要性分配秩预算 |
| 12 | 2023 | Dettmers et al. | LoRA | QLoRA：4-bit 基座 + LoRA，65B 单卡 |
| 13 | 2023 | Qiu et al. | Orthogonal | OFT：正交变换保持超球能量 |
| 14 | 2023 | Zhang et al. | Adapter | LLaMA-Adapter：零初始化门控，1.2M 参数 |
| 15 | 2024 | Liu et al. | LoRA | DoRA：幅度-方向分解，缩小与全量微调差距 |
| 16 | 2024 | Hayou et al. | LoRA | LoRA+：A/B 不同学习率，1–2% 提升 |
| 17 | 2024 | Kopiczko et al. | LoRA | VeRA：共享随机矩阵 + 缩放向量 |
| 18 | 2024 | Meng et al. | LoRA | PiSSA：主奇异成分初始化 |
| 19 | 2024 | Wu et al. | Representation | ReFT：表示干预，参数效率高 15–65 倍 |
| 20 | 2024 | Han et al. | Survey | PEFT 分类、评测与系统综述 |
| 21 | 2026 | Tastan et al. | LoRA | LoFT：对齐 Adam 动量/方差，省 α |
| 22 | 2026 | Ou et al. | LoRA | GateRA：token 级门控调制 |
| 23 | 2026 | Wang and Zhao | Representation | TARE：FFN 后 top-k 表示编辑器，0.0392% 参数 |
| 24 | 2026 | Lei et al. | Tensor | TuckA：Tucker 张量多专家，分层路由 |
| 25 | 2026 | Chen et al. | VLM-PEFT | MPS-Tuning：流形保持 + 雕刻 |
| 26 | 2026 | Jiang et al. | Sparse | 减法式 PEFT：filter block 替代冗余模块 |
| 27 | 2026 | Jiang et al. | Data-efficient | DUCL：难度-效用课程学习 |
| 28 | 2026 | Zhang et al. | Data-efficient | Skill-Aware：弱技能定向蒸馏 |
| 29 | 2026 | Zheng et al. | PEFT-extension | DP-SFT：子空间差分隐私微调 |
| 30 | 2026 | Quélennec et al. | Memory-efficient | TraDy：动态通道选择，99% 激活稀疏 |

## 03 三条技术路线的代表性作者（本报告选例）

这一节按本报告设定的分析视角选择三位作者，分别对应结构插件、低秩重参数化和量化系统路线；不将其解释为基于引用量、奖项或全面文献计量得出的领域排名。选择标准是：**是否提出被后续工作沿用的方法、是否提供可复现的工程路径，以及其工作是否出现在本报告收录的后续研究中**。

### 3.1 Neil Houlsby：结构式 PEFT 的开山者

2019 年，Houlsby 与 Google Research 团队在 BERT 每层插入瓶颈 adapter，冻结主干，只训练 3.6% 参数，在 GLUE 上只差全量微调 0.4 个百分点（Houlsby et al., 2019）。这篇论文做了三件奠定领域的事：明确了“冻结预训练权重 + 训练少量新增参数”的问题设定；给出了可复用的 adapter 结构（降维-非线性-升维 + 残差）；用 26 个任务的规模证明 PEFT 不是玩具。此后 AdapterFusion、Compacter、UniPELT、LLaMA-Adapter 均以它为结构原型。他代表的是“**结构主义**”路线：相信适配能力应来自精心设计的小模块。

### 3.2 Edward J. Hu：主流范式的定义者

2021 年，Edward J. Hu 与微软团队提出 LoRA：把权重更新写成低秩乘积 ΔW=BA，训练后合并回原权重（Hu et al., 2022）。技术上它只改了一个假设，工程上却解决了 adapter 的致命短板——推理零额外延迟。论文给出的 GPT-3 175B 测算（参数减少 10,000 倍、显存减少 3 倍）成为 PEFT 最常被引用的数字。更关键的是生态效应：HuggingFace PEFT、vLLM/SGLang 的多 LoRA 动态加载、社区 LoRA 合并与堆叠，全部以 LoRA 为基座；QLoRA、AdaLoRA、DoRA、LoRA+、VeRA、PiSSA、LoFT 构成一条持续五年的改进链。他代表“**重参数化主义**”：用数学结构换取工程无损。

### 3.3 Tim Dettmers：把 PEFT 推向普惠的量化派

Dettmers 长期研究低比特深度学习（LLM.int8、bitsandbytes）。2023 年的 QLoRA 把 4-bit NormalFloat、双重量化、分页优化器与 LoRA 组合，使 65B 模型能在单张 48GB GPU 上微调，性能接近 16-bit 全量微调；Guanaco 在 Vicuna 榜达到 ChatGPT 的 99.3%，单卡训练约 24 小时（Dettmers et al., 2023）。这项工作把 PEFT 从“实验室省参数”变成“个人开发者可用”，也让“量化 + 低秩”成为私有化部署的标准配方。他代表“**系统主义**”：真正的效率来自算法、数值格式与内存管理的联合设计。

**补充说明**：P-Tuning 系列的 Xiao Liu、AdapterHub 与 AdapterFusion 的 Jonas Pfeiffer、DoRA 的 Shih-Yang Liu 也是本报告收录路线中的重要作者。本节的取舍服务于结构、重参数化、系统三条主线的叙述，不构成对学者整体贡献或影响力的排序。

## 04 存在问题与挑战

1. **效果上限仍未完全追平全量微调。** DoRA、PiSSA、LoFT 都在缩小差距，但没有任何一篇能宣称“所有任务、所有 rank 下等价”。DoRA 明确指出 LoRA 与全量微调存在精度差（Liu et al., 2024），LoFT 也承认 LoRA 收敛更慢（Tastan et al., 2026）。
2. **低秩容量与任务多样性的矛盾。** 单一低秩矩阵难以覆盖复杂数据分布，TuckA 因此引入多专家（Lei et al., 2026）；但多专家又带来路由与负载均衡成本。
3. **推理开销与上下文占用。** Adapter/prefix 类方法在推理时增加串行层或占用上下文（Houlsby et al., 2019；Li and Liang, 2021）；LoRA 的“可合并”正是针对这一点的工程反击。
4. **量化误差与数值稳定性。** QLoRA 的 4-bit 基座在极低比特下仍有精度损失，PiSSA 的 QPiSSA 通过更好的初始化减小量化误差（Meng et al., 2024），但通用误差界仍缺失。
5. **多任务、多租户与适配器干扰。** AdapterFusion 在其 16 个 NLU 任务实验中显示，学习融合可改善部分多任务组合表现（Pfeiffer et al., 2021），但这不等于在所有场景消除干扰；LoRA 多适配器合并时的相互抵消、路由与版本管理仍需系统化评估。
6. **评测口径不统一。** 参数量、可训练参数占比、显存、吞吐、训练 token 数常被混用；综述指出跨方法比较缺乏统一再实验（Han et al., 2024）。
7. **数据效率被长期忽视。** 多数 PEFT 默认数据充足；DUCL 与 Skill-Aware 表明数据顺序与样本选择能带来独立于结构的增益（Jiang et al., 2026a；Zhang et al., 2026）。
8. **隐私与安全。** DP-SFT 说明标准 DP 噪声在高维参数上会严重损伤性能，需要与低维子空间结合（Zheng et al., 2026）；PEFT 适配器的版权、数据残留与恶意注入尚缺规范。
9. **内存墙仍在。** 即使参数高效，激活与优化器状态仍可能爆显存；TraDy 用通道稀疏把激活压到 99% 稀疏（Quélennec et al., 2026），但通用性待验证。
10. **多模态与扩散模型的适配规律不同。** OFT 的几何约束、MPS 的流形保持说明文本领域的“低秩即好”不能直接迁移（Qiu et al., 2023；Chen et al., 2026）。
11. **理论解释滞后。** LoRA+ 用大宽度尺度分析解释学习率，GateRA 用软梯度掩码解释门控（Hayou et al., 2024；Ou et al., 2026），但“为什么低秩足够”“rank 如何选”仍主要是经验结论。
12. **工程生态碎片化。** PEFT 库、量化格式、推理引擎之间的兼容性仍是落地成本的主要来源。

## 05 基于现有文献的趋势研判

1. **表示与 token 级适配是值得跟踪的候选主线。** ReFT、TARE、GateRA 分别在各自实验中展示了“编辑表示/按 token 调制”以较少参数取得竞争力的可能性；能否成为通用主线，仍取决于跨任务复现以及与 KV cache、长上下文推理的结合效果。
2. **优化器感知的 PEFT。** LoFT 把动量与方差纳入低秩投影，LoRA+ 调学习率比例；未来 PEFT 的设计对象会从“参数矩阵”扩展到“优化轨迹”。
3. **结构化扩容而非简单加 rank。** TuckA 的张量专家、MoE 式稀疏路由与分层参数共享，会在“容量-参数-路由”三角中寻找更优解。
4. **几何与流形约束。** OFT 的超球能量、MPS 的 Gram 对齐指向“保结构微调”；对多模态、扩散、世界模型，这类约束可能比低秩假设更根本。
5. **数据-参数联合优化。** DUCL、Skill-Aware 说明效率的另一半在数据；未来的 PEFT 配方会同时给出“调多少参数”和“用哪些样本、以什么顺序”。
6. **量化-PEFT-服务一体化。** QLoRA、QPiSSA、VeRA 与 vLLM 多 LoRA 服务结合，形成“一个 4-bit 基座 + 多个轻适配器”的私有化标准栈。
7. **约束条件下的 PEFT。** 隐私（DP-SFT）、内存（TraDy）、端侧（VeRA）会把“约束”变成方法设计的第一性输入，而不是事后补丁。
8. **适配器作为可组合知识模块。** AdapterFusion 的两阶段思想会在 Agent、持续学习与模型路由中复活：适配器不只是压缩包，而是可检索、可组合、可审计的能力单元。
9. **统一评测与理论。** 领域需要一套跨任务、跨规模的 PEFT 基准，区分“参数效率、训练效率、推理效率、数据效率”四种效率，并给出 rank/目标模块的选择理论。
10. **多模态与生成模型的原生 PEFT。** 扩散模型的 OFT、VLM 的 MPS 只是开始；视频、3D、世界模型的适配会要求新的不变量与新的参数化。

## 附录：背景文献（4 篇）

| 年份 | 文献 | 作用 |
|---|---|---|
| 2019 | Devlin et al., BERT | 确立“预训练基座 + 轻量任务头”范式 |
| 2022 | Wei et al., FLAN | 指令微调，零样本泛化 |
| 2022 | Ouyang et al., InstructGPT | RLHF 三阶段对齐 |
| 2023 | Rafailov et al., DPO | 把 RLHF 折叠为分类损失 |

## 参考文献

1. Ben Zaken, E., Ravfogel, S., & Goldberg, Y. (2022). BitFit: Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models. ACL. https://arxiv.org/abs/2106.10199
2. Chen, D., Zhu, Q., Li, W., Yu, Y., Zhang, T., & Wang, R. (2026). Preserve and Sculpt: Manifold-Aligned Fine-tuning of Vision-Language Models for Few-Shot Learning. ICLR. https://arxiv.org/abs/2508.12877
3. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS. https://arxiv.org/abs/2305.14314
4. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL-HLT. https://arxiv.org/abs/1810.04805
5. Han, Z., Gao, C., Liu, J., Zhang, J., & Zhang, S. Q. (2024). Parameter-Efficient Fine-Tuning for Large Models: A Comprehensive Survey. arXiv. https://arxiv.org/abs/2403.14608
6. Hayou, S., Ghosh, N., & Yu, B. (2024). LoRA+: Efficient Low Rank Adaptation of Large Models. ICML. https://arxiv.org/abs/2402.12354
7. Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., de Laroussilhe, Q., Gesmundo, A., Attariyan, M., & Gelly, S. (2019). Parameter-Efficient Transfer Learning for NLP. ICML. https://arxiv.org/abs/1902.00751
8. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR. https://arxiv.org/abs/2106.09685
9. Jiang, T., Yang, L., Zhao, X.-L., Qin, Z., & Hu, Q. (2026b). Less Is More: Rethinking Parameter-Efficient Fine-Tuning from a Subtractive Perspective. AAAI. （本地 PDF）
10. Jiang, Z., Han, J., Li, T., Wang, X., Jiang, S., Meng, X., Wei, J., Liang, J., & Xiao, Y. (2026a). Difficulty Is Not Enough: Curriculum Learning for LLMs Fine-tuning Must Consider Utility. AAAI. （本地 PDF）
11. Karimi Mahabadi, R., Henderson, J., & Ruder, S. (2021). Compacter: Efficient Low-Rank Hypercomplex Adapter Layers. NeurIPS. https://arxiv.org/abs/2106.04647
12. Kopiczko, D. J., Blankevoort, T., & Asano, Y. M. (2024). VeRA: Vector-based Random Matrix Adaptation. ICLR. https://arxiv.org/abs/2310.11454
13. Lei, Q., Yang, Z., Xu, Q., Hua, C., Wen, P., & Huang, Q. (2026). TuckA: Hierarchical Compact Tensor Experts for Efficient Fine-Tuning. AAAI. https://arxiv.org/abs/2511.06859
14. Lester, B., Al-Rfou, R., & Constant, N. (2021). The Power of Scale for Parameter-Efficient Prompt Tuning. EMNLP. https://arxiv.org/abs/2104.08691
15. Li, X. L., & Liang, P. (2021). Prefix-Tuning: Optimizing Continuous Prompts for Generation. ACL-IJCNLP. https://arxiv.org/abs/2101.00190
16. Liu, H., Tam, D., Muqeeth, M., Mohta, J., Huang, T., Bansal, M., & Raffel, C. (2022b). Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning. NeurIPS. https://arxiv.org/abs/2205.05638
17. Liu, S.-Y., Wang, C.-Y., Yin, H., Molchanov, P., Wang, Y.-C. F., Cheng, K.-T., & Chen, M.-H. (2024). DoRA: Weight-Decomposed Low-Rank Adaptation. ICML. https://arxiv.org/abs/2402.09353
18. Liu, X., Ji, K., Fu, Y., Tam, W. L., Du, Z., Yang, Z., & Tang, J. (2022a). P-Tuning v2: Prompt Tuning Can Be Comparable to Fine-tuning Universally Across Scales and Tasks. ACL. https://arxiv.org/abs/2110.07602
19. Mao, Y., Mathias, L., Hou, R., Almahairi, A., Ma, H., Han, J., Yih, W., & Khabsa, M. (2022). UniPELT: A Unified Framework for Parameter-Efficient Language Model Tuning. ACL. https://arxiv.org/abs/2110.07577
20. Meng, F., Wang, Z., & Zhang, M. (2024). PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models. NeurIPS. https://arxiv.org/abs/2404.02948
21. Ou, J., Jiang, S., Du, Y., & Snoek, C. G. M. (2026). GateRA: Token-Aware Modulation for Parameter-Efficient Fine-Tuning. AAAI. https://arxiv.org/abs/2511.17582
22. Ouyang, L., Wu, J., Jiang, X., et al. (2022). Training Language Models to Follow Instructions with Human Feedback. NeurIPS. https://arxiv.org/abs/2203.02155
23. Pfeiffer, J., Kamath, A., Rücklé, A., Cho, K., & Gurevych, I. (2021). AdapterFusion: Non-Destructive Task Composition for Transfer Learning. EACL. https://arxiv.org/abs/2005.00247
24. Qiu, Z., Liu, W., Feng, H., Xue, Y., Feng, Y., Liu, Z., Zhang, D., Weller, A., & Schölkopf, B. (2023). Controlling Text-to-Image Diffusion by Orthogonal Finetuning. NeurIPS. https://arxiv.org/abs/2306.07280
25. Quélennec, A., Hezbri, N., Mozharovskyi, P., Nguyen, V.-T., & Tartaglione, E. (2026). Study of Training Dynamics for Memory-Constrained Fine-Tuning. ICLR. https://arxiv.org/abs/2510.19675
26. Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model. NeurIPS. https://arxiv.org/abs/2305.18290
27. Tastan, N., Laskaridis, S., Takáč, M., Nandakumar, K., & Horváth, S. (2026). LoFT: Low-Rank Adaptation That Behaves Like Full Fine-Tuning. ICLR. https://arxiv.org/abs/2505.21289
28. Wang, Y., & Zhao, S. (2026). TARE: Lightweight Token-Aware Representation Editing for Fine-tuning Transformer-like Models. ACL. （本地 PDF）
29. Wei, J., Bosma, M., Zhao, V. Y., et al. (2022). Finetuned Language Models Are Zero-Shot Learners. ICLR. https://arxiv.org/abs/2109.01652
30. Wu, Z., Arora, A., Wang, Z., Geiger, A., Jurafsky, D., Manning, C. D., & Potts, C. (2024). ReFT: Representation Finetuning for Language Models. ICML. https://arxiv.org/abs/2404.03592
31. Zhang, L., Zhang, Y., Hu, W., & Wang, L. (2026). Skill-Aware Data Selection and Fine-Tuning for Data-Efficient Reasoning Distillation. ACL. https://arxiv.org/abs/2601.10109
32. Zhang, Q., Chen, M., Bukharin, A., Karampatziakis, N., He, P., Cheng, Y., Chen, W., & Zhao, T. (2023). AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning. ICLR. https://arxiv.org/abs/2303.10512
33. Zhang, R., Han, J., Liu, C., Gao, P., Zhou, A., Hu, X., Yan, S., Lu, P., Li, H., & Qiao, Y. (2024). LLaMA-Adapter: Efficient Fine-tuning of Language Models with Zero-init Attention. ICLR. https://arxiv.org/abs/2303.16199
34. Zheng, L., Wang, X., Zhang, T., Cao, Y., Cheng, K., & Shen, Y. (2026). Differentially Private Subspace Fine-Tuning for Large Language Models. AAAI. https://arxiv.org/abs/2601.11113
