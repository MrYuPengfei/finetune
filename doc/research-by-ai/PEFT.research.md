# 参数高效微调（PEFT）及其在教育中的应用研究

> **主线文献**：Han Z., Gao C., Liu J., Zhang J. J., Zhang S. Q., *Parameter-Efficient Fine-Tuning for Large Models: A Comprehensive Survey*, arXiv:2403.14608, 2024.
>
> **证据边界**：本报告以该综述为分类框架和算法、系统事实的主要来源；Adapter、LoRA、QLoRA 等奠基工作的指标来自 `peft-ref-notes/` 中的对应论文笔记。第 6 部分「教育应用」是综述框架向教育场景的延伸，教育案例来自补充检索材料 `PEFT-for_Edu.md`，并在表中标注证据强度。综述原文应用章只覆盖 LLM、ViT、VLA 与扩散模型，并未设置教育专章。

---

## 0 文献概况

### 0.1 作者与单位

依据综述首页署名，五位作者及其单位如下：

| 作者 | 单位 | 综述中的角色 |
|---|---|---|
| Zeyu Han | Northeastern University | 作者之一 |
| Chao Gao | University of California, Riverside | 作者之一 |
| Jinyang Liu | Northeastern University | 作者之一 |
| Jeff (Jun) Zhang | Arizona State University | 作者之一 |
| Sai Qian Zhang | New York University | 通讯作者 |

### 0.2 综述结构

综述共七章，主线是「算法分类 × 系统实现 × 应用场景 × 未来方向」：

| 章 | 标题 | 核心内容 |
|---|---|---|
| I | Introduction | 大模型价值、全量微调成本、PEFT 兴起与全文路线 |
| II | Background | LLM 计算流程、KV-cache、PEFT 定义、下游任务与评测基准 |
| III | PEFT Taxonomy | 加性、选择性、重参数化、混合四类方法 |
| IV | Efficient PEFT Design | KV-cache 管理、剪枝、量化、内存高效方法 |
| V | PEFT for DNNs of Other Applications | LLM、ViT、VLA、扩散模型四类架构应用 |
| VI | System Design Challenge | 集中式服务、分布式训练、并行训练框架与系统指标 |
| VII | Conclusion and Future Directions | 超参、基准、训练效率、缩放规律、新架构、隐私与压缩 |

### 0.3 研究方法与本报告定位

综述采用文献综述与案例分析结合的方式：先以 LLaMA-7B 为例剖析 Transformer 计算流和 KV-cache 成本，再按计算流对 PEFT 算法分类，随后讨论效率设计、跨架构应用与系统部署。本报告沿用这一框架：先解释 PEFT 的背景、分类与系统成本，再把同一框架映射到教育场景。

### 0.4 综述边界

综述的覆盖重点是算法与系统，不代表所有教育任务都已有充分验证。其未充分展开的指标包括真实课堂效果、跨学段与跨学科泛化、评分公平性、未成年人数据隐私的端到端保护，以及教育场景下的适配器自动选型。

---

## 1 研究背景与问题

### 1.1 大模型适配的成本矛盾

大模型通过「大规模预训练 + 下游微调」获得跨任务能力。模型规模从 GPT-2 的 1.5B 增长到 GPT-3 的 175B 后，全量微调在存储、显存和计算上变得难以持续：每个下游任务都可能需要保存一份完整权重副本，训练也需要大量并行 GPU。综述指出，标准全量微调在大规模模型上高度低效且不可持续。

参数高效微调（Parameter-Efficient Fine-Tuning, PEFT）的目标是：在把预训练大模型适配到特定任务或领域时，**尽量减少新增可训练参数数量，同时尽量降低计算资源与部署开销**。它最初主要服务于 NLP，随后扩展到视觉 Transformer、视觉-语言模型和扩散模型。

### 1.2 本报告围绕的问题

- **RQ1 算法侧**：不同 PEFT 方法「改哪里、改多少、能否合并回权重」，各自的性能边界和开销是什么？
- **RQ2 系统侧**：参数效率之外，训练显存、KV-cache、量化、多适配器调度、隐私与服务延迟等真实成本如何？
- **RQ3 教育侧**：PEFT 框架如何映射到算力有限、数据稀缺、学科版本多、隐私要求高的教育场景？教育场景又提出了哪些综述尚未系统回答的问题？

---

## 2 研究现状：四类 PEFT 方法

综述按计算流将 PEFT 分为加性、选择性、重参数化和混合四类。需要先强调：**参数高效不等于计算高效，也不等于推理高效**。

### 2.1 加性 PEFT（Additive）

加性方法在冻结主干的前提下，向模型结构中注入新的可训练模块、参数或激活变换。

#### （1）Adapter

Adapter 在 Transformer 层内插入小型瓶颈模块：先把隐藏维度降维，经非线性激活后再升维回原维度，并通常配合残差连接。代表工作包括：

- **Serial Adapter / Houlsby Adapter**：在 attention 与 FFN 之后插入串行瓶颈模块，是结构式 PEFT 的开山之作。
- **Parallel Adapter**：把串行 adapter 改为并行旁路，以降低主干路径上的额外计算。
- **CoDA**：用软 top-k 选择重要 token，只让部分 token 经过重型分支。
- **AdapterFusion**：保留多任务 adapter，通过融合模块组合任务知识。
- **MerA**：基于最优传输把已有 adapter 合并，不额外增加训练参数。

Adapter 的优势是模块清晰、可插拔、便于多任务组合；代价是串行模块会增加推理路径上的计算，部分变体不能在部署时折叠进原权重。

#### （2）Soft Prompt（软提示）

软提示不在模型结构中插入模块，而是在输入序列或每层 K/V 前拼接可训练向量：

- **Prefix-Tuning**：在所有 Transformer 层的 Key/Value 前加入可学习前缀，并用 MLP 生成前缀向量以稳定优化。
- **P-Tuning v2**：去除重参数化约束，把软提示铺到多层结构中，扩展到更宽的模型与任务类型。
- **Prompt Tuning**：只在输入嵌入层加入软提示；综述指出，它主要在超过 11B 参数的模型上表现出明显优势。
- **Xprompt**：通过层级剪枝去除无效提示向量，缓解小模型上的差距。

软提示参数很少、不改主干结构，但会占用上下文预算；在生成任务上的稳定性通常弱于可合并的低秩方法。

#### （3）其他加性激活变换

- **IA³**：学习缩放 K、V 和 FFN 激活的三个向量，推理时可并入权重。
- **SSF**：对每层操作后的特征做 scale 与 shift，只训练少量 SSF-ADA 参数。
- **IPA**：在解码阶段组合基座模型策略与小型 adapter 策略，用于在不改动基座参数的前提下对齐特定要求。

### 2.2 选择性 PEFT（Selective）

选择性方法不新增参数，而是用二值掩码从已有参数中选出一小部分参与梯度更新：

$$\theta'_i = \theta_i - \eta \cdot m_i \cdot \frac{\partial L}{\partial \theta_i},\quad m_i \in \{0,1\}$$

- **非结构化掩码**：Diff Pruning 用 L0 正则化学习二值掩码；PaFi 按幅值选择参数；FishMask 依据 Fisher 信息选择 top-k 参数；LT-SFT 借鉴 Lottery Ticket Hypothesis 选择初始变化最大的参数；Child-tuning 每次迭代选择一个子网络。
- **结构化掩码**：S-Diff Pruning、FAR、Xattn Tuning、SPT 等按层、模块或注意力组组织选择范围，以改善硬件效率和梯度分布。
- **BitFit**：只训练各层 bias 参数，在小模型和中小数据上可取得有竞争力的结果，但对大模型的适配能力有限。

选择性方法的核心问题是：选择准则按幅值、Fisher 信息还是结构分组，本身就会影响稳定性、遗忘和硬件利用率。

### 2.3 重参数化 PEFT（Reparameterized）

重参数化方法在训练时使用低维或低秩表示，推理时可等价变换回原始权重结构。最具代表性的是 **LoRA**：

$$h_{out} = W_0 h_{in} + \frac{\alpha}{r} W_{up}W_{down} h_{in},\quad r \ll \min(d,k)$$

训练时冻结 $W_0$，只训练低秩矩阵 $W_{up}$ 与 $W_{down}$；$W_{down}$ 高斯初始化、$W_{up}$ 零初始化，使初始增量为零。训练完成后，$W_{up}W_{down}$ 可合并回 $W_0$，推理阶段不保留额外低秩分支。

LoRA 及后续变体可分为三条支线：

| 支线 | 代表方法 | 核心机制 |
|---|---|---|
| 动态秩与预算 | DyLoRA、AdaLoRA、SoRA | 训练秩范围、按重要性分配奇异值、门控稀疏化 |
| 进一步压缩参数 | VeRA、Compacter、KronA | 共享冻结随机矩阵、缩放向量、Kronecker/超复数分解 |
| 训练与组合改进 | LoRA+、MoSLoRA、LoRAHub、MOELoRA、DoRA | 差异化学习率、子空间混合、免梯度组合、MoE 专家、幅度-方向分解 |

**DoRA** 把原权重分解为幅度向量与方向矩阵，只对方向部分做低秩更新；**VeRA** 在所有层共享一对冻结随机矩阵，只学习小的缩放对角向量；**LoRA+** 为上下投影矩阵设置不同学习率。综述还将 Compacter 归入重参数化方向：用 Kronecker 积和超复数乘法降低 adapter 权重的参数复杂度。

### 2.4 混合 PEFT（Hybrid）

混合方法组合不同 PEFT 路线，或用自动搜索寻找最优配置：

- **UniPELT**：每层同时集成 LoRA、Prefix 和 Adapter，用三组门控控制激活；综述报告其在多种设置下带来 1%–4% 的准确率提升。
- **S4**：探索 Adapter、Prefix、BitFit、LoRA 的设计空间，发现相似层行为可分组，可训练参数宜在层间均匀分配。
- **MAM Adapter**：揭示加性方法的内在相似性，最优配置是 SA 层使用 prefix、FFN 层使用 scaled parallel adapter。
- **NOAH / AUTOPEFT**：用 NAS 或贝叶斯优化按数据集选择 PEFT 组合。
- **LLM-Adapters**：基准给出三条经验：串行 adapter 宜在 MLP 层后、并行 adapter 宜在 MLP 旁、LoRA 可同时作用于 Attention 与 MLP；同分布微调数据充足时，小模型加 PEFT 可在特定任务上竞争甚至超过大模型。

### 2.5 效率边界

综述提醒，Adapter 和 LoRA 这类仍需反向传播的方法，训练内存通常只能降到全量微调的约 **70%**。也就是说，少训练参数并不自动等于少存激活、少传梯度、少占 KV-cache；评估 PEFT 必须同时看可训练参数、训练显存、推理时延、交付产物大小和可合并性。

---

## 3 代表工作与方法谱系

模板汇报中的「三条代表性路线」对应三篇奠基工作，其指标来自对应论文笔记，不作为综述原文结论。

### 3.1 Houlsby Adapter：把适配变成结构问题

- **代表工作**：Houlsby et al., *Parameter-Efficient Transfer Learning for NLP*, ICML 2019, arXiv:1902.00751。
- **方法**：在 BERT 每层 attention 与 FFN 后插入瓶颈 adapter，冻结主干，只训练 adapter 与 LayerNorm。
- **证据**：26 个文本分类任务与 SQuAD 上，GLUE 仅用 3.6% 可训练参数，与全量微调相差约 0.4 个百分点。
- **定位**：奠定「冻结主干 + 注入小模块」的结构式路线，后续 AdapterFusion、Compacter、UniPELT 均沿这一方向发展。

### 3.2 LoRA：让增量适配可合并回权重

- **代表工作**：Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022, arXiv:2106.09685。
- **方法**：把权重更新写为低秩乘积 $\Delta W=BA$，冻结原权重 $W_0$，训练后把 $BA$ 合并回 $W_0$。
- **证据**：GPT-3 175B 上可训练参数减少约 10,000 倍、显存减少约 3 倍，任务质量不输全量微调，且推理阶段无额外低秩分支。
- **定位**：以「重参数化 + 可合并」解决了 Adapter 的推理开销问题，成为 HuggingFace PEFT、vLLM 多 LoRA 服务及后续 QLoRA、DoRA 等变体的工程基座。

### 3.3 QLoRA：把量化与低秩适配合成单卡方案

- **代表工作**：Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023, arXiv:2305.14314。
- **方法**：4-bit NormalFloat 量化、双重量化、分页优化器与 LoRA 组合；基座量化冻结，梯度只回传到 LoRA。
- **证据**：65B 模型可在单张 48GB GPU 上微调，性能接近 16-bit 全量微调；Guanaco 在 Vicuna 榜达到 ChatGPT 水平的约 99.3%，单卡训练约 24 小时。
- **定位**：把「量化 + PEFT」变成消费级硬件可尝试的标准配方，是 PEFT 走向私有化部署和个人开发者的关键一步。

---

## 4 高效设计与系统落地

### 4.1 四个效率杠杆

综述第 IV 章把进一步压低训练和推理成本的策略归纳为四类：

| 杠杆 | 代表方法/机制 | 解决的问题 |
|---|---|---|
| KV-cache 管理 | S-LoRA 统一分页内存池，按适配器分块分配与回收 KV-cache | 多适配器并发时的显存碎片、驻留和吞吐问题 |
| 剪枝策略 | AdapterDrop、SparseAdapter、SPLoRA、Lo-RAPruning、ProPETL | 移除低贡献 adapter、LoRA 通道或子网，在参数预算内保留容量 |
| 量化策略 | QLoRA、LoftQ、LQ-LoRA、QA-LoRA、BitDelta | 降低权重与增量存储；处理低比特初始化失配和合并时精度问题 |
| 内存高效方法 | Side-Tuning、LST、Res-Tuning-Bypass、MEFT、LoRA-FA、MeZO、GaLore 类免梯度/旁路反传路线 | 避免缓存全模型激活与主干梯度，降低训练峰值内存 |

**S-LoRA** 用统一分页机制在共享内存池中动态分配各适配器的 KV-cache，减少碎片，支撑同时服务上千个适配器。**QLoRA** 证明 4-bit 基座 + LoRA 可在单张 48GB GPU 上微调 65B 模型。**BitDelta** 进一步把微调增量压到 1-bit，便于在共享服务器上用一个全精度基座加多个低比特增量部署。

### 4.2 跨架构应用

综述第 V 章说明 PEFT 不限于纯文本 LLM：

- **LLM**：视觉指令遵循、持续学习、上下文窗口扩展；代表工作包括 VL-BART 类 adapter、LLaMA-Adapter、CPT、O-LoRA、LongLoRA、LongQLoRA 等。
- **ViT**：图像分类与视频识别，代表包括 AdaptFormer、VPT、ST-Adapter、AIM 等。
- **VLA**：开放词汇图像分类，代表包括 CoOp、CoCoOp、ProGrad、MaPLe、CLIP-Adapter、Tip-Adapter 等。
- **扩散模型**：额外输入控制与定制生成，代表包括 GLIGEN、ControlNet、Concept Sliders、T2I-Adapter、Textual Inversion、Custom Diffusion、IP-Adapter 等。

### 4.3 系统设计：从单模型训练到多适配器服务

综述第 VI 章把系统挑战分为三个方向：

1. **集中式 PEFT 查询服务**：云端保存一个基座和多个任务适配器，按 API 查询调度对应适配器；关注吞吐、显存占用、准确率、延迟和截止期缺失率。
2. **分布式 PEFT 训练**：同时保护数据所有者与模型所有者。Offsite-Tuning 向数据所有者发送压缩模拟器和 adapter，在本地微调后只回传 adapter，不共享原始数据，也不暴露完整模型权重。
3. **并行 PEFT 训练框架**：管理多基座、多适配器的显存、梯度、权重存储和批内异构计算。

代表系统包括：

| 系统 | 定位 | 关键机制 |
|---|---|---|
| PetS | 集中式多任务 PEFT 服务 | 任务注册 → 任务管理 → 调度 → 服务；把不同 PEFT 任务翻译成统一计算内核，编排批处理 |
| DLoRA | LoRA 适配器服务与分布式适配 | 动态合并/卸载 LoRA、请求-适配器协同迁移；也涉及云侧基座与端侧适配器的分工 |
| Offsite-Tuning | 隐私保护式分布式微调 | 压缩模拟器 + 本地 adapter 微调，数据不出本地、完整权重不出模型方 |
| Punica | 多 LoRA 并发训练/服务 | SGMV 分段 gather 矩阵向量乘内核，按模型分组并用 Tensor Core 加速；按需加载 LoRA 权重 |

系统层面的关键判断是：**一个基座 + N 个小适配器**降低了权重存储，却把复杂度转移到调度、驻留、批内异构、版本绑定、KV-cache 淘汰和尾延迟上。适配器越小，版本管理、缓存与回归评测越成为主要矛盾。

---

## 5 开放问题与未来趋势

综述第 VII 章从算法和系统两侧提出七个方向：

1. **简化超参选择**：Adapter 瓶颈维度、LoRA 秩、加性层排列仍依赖手工调参，需要自动搜索或更稳健的默认配置。
2. **建立统一基准**：已有 HuggingFace PEFT、AdapterHub 等工具生态，但仍缺可复现、可公平比较性能与效率的统一 PEFT 基准。
3. **提升训练效率**：参数效率不一定带来计算和内存节省，需与剪枝、量化、内存优化和免梯度方法结合。
4. **探索缩放规律**：小 Transformer 上有效的 PEFT 方法未必随基座规模同步有效，需要研究随模型规模成立的规律。
5. **服务更多模型与任务**：面向 Sora、Mamba、LVM 等新架构设计适配方法。
6. **增强数据隐私**：集中式服务存在通过中间结果反演用户数据的风险，需要为数据和训练/推理中间结果设计加密与协议。
7. **与模型压缩结合**：量化、剪枝在真实硬件上的运行成本，以及压缩模型配套平台，仍需专门研究。

### 5.1 从工程到生态的两条延伸

- **工程趋势**：从「每个任务一个完整模型」转向「一个基座、多个适配器」。适配器按需加载/卸载，并处理版本绑定、显存与缓存、组合后回归。
- **生态趋势**：适配器从训练脚本中的增量权重，发展为可登记、可扫描、可回归、可签名发布的交付资产；模型包需要记录基座哈希、分词器、模板、运行环境和验证报告。

---

## 6 教育应用：综述框架的延伸研究

> **声明**：本章不是综述原文结论。综述应用章未设教育章节；以下教育案例来自补充检索材料，指标均为论文在特定数据集、模型和任务上的自报结果，不能直接外推为通用教育效果。

### 6.1 教育约束与 PEFT 能力的对应

| 教育场景约束 | PEFT 对应能力 | 综述位置 |
|---|---|---|
| 学校没有千卡集群、算力预算有限 | QLoRA 以 4-bit 基座 + LoRA 降低训练显存，使消费级显卡可尝试 7B–8B 级模型适配 | IV-C 量化策略 |
| 教育数据稀缺、教师标注成本高 | LoRA/Adapter 以少量可训练参数适配同分布任务，配合数据选择与少样本学习 | III-A/III-C |
| 学科 × 学段 × 教材版本组合爆炸 | 一个共享基座挂多个适配器，数学、物理、小学版、高中版各自对应独立 LoRA/Adapter | VI-B 集中式服务 |
| 未成年人数据隐私敏感 | 旁路反传、本地适配器、压缩模拟器等路线支持校内机房或端侧适配；隐私保护仍需端到端协议验证 | IV-D、VI-C |

### 6.2 已检索到的教育应用案例

| 场景 | 文献与来源 | PEFT 方法 | 基座/数据设置 | 论文自报结果 |
|---|---|---|---|---|
| 课堂对话分析 | Parameter-Efficiently Fine-tuning LLMs for Classroom Dialogue Analysis, IEEE TLT, 2025 | LoRA | Llama-3.2-3B、Gemma-2-9B、Mistral-7B-v0.3；K-12 数学课堂师生对话 | 可训练参数减少 300 倍以上，效果超过全量微调 BERT/RoBERTa 与提示工程 LLM |
| 自动作文评分 | CRITIC, ICANN, 2026 | 细则条件化通道 adapter | 7B 开源 LLM；ASAP 全 8 题型 | QWK 0.824，高于 DeBERTa-v3 回归 0.766 与普通 LoRA 0.779 |
| 自动作文评分 | The Order Matters, ICLR, 2026 | LoRA + 4-bit 量化 | LLaMA-3.1-8B；按引论、论点、论据、结论顺序建模 | conclusion 要素 F1 87%，超过 LLaMA-70B 基线 |
| 试题生成 | DL-CQG, IEEE Access, 2026 | Prompt + LoRA | Llama-3.2-3B-Instruct；Bloom 分类学难度标注 | 难度评测准确率 0.85，难度控制准确率 0.824，BLEU-4 45.20 |
| 试题生成 | KCSAT QLoRA, IEEE Access, 2025 | QLoRA | LLaMA-3-8B-Instruct；韩国高考 22 种题型 | 出题较未微调基线 +41.5%，答题 +16.1% |
| 知识追踪 | Coda, KDD, 2025 | 轻量 adapter + 代码图 GCN | 模型无关插件；编程知识追踪去噪 | 4 个真实数据集上超过基线 |
| 知识追踪 | AdaptKT, WSDM, 2022 | 领域可适配适配器 | 跨领域知识追踪 | 知识追踪跨域适配的早期代表 |
| 智能辅导 | EduChat, 2023 | 教育语料预训练 + 指令微调（非纯 PEFT） | 教育大模型底座 | 开放问答、作文评估、苏格拉底式教学、情感支持，开源 |
| 学业辅导 | SPM-LoRA, ICFTIC, 2025 | 场景-参数-模块定制化 LoRA | DeepSeek 等 | 面向学业辅导和医疗咨询的低成本场景适配 |

### 6.3 可迁移规律与证据强度

综述 LLM-Adapters 的经验提示：同分布微调数据充足时，小模型加 PEFT 可在特定任务上超过大模型。教育案例中也出现类似信号：8B 微调模型在作文要素上反超 70B 基线，3B–9B 微调模型超过全量微调的 BERT/RoBERTa。对预算有限的教育机构，这意味着「把一个 7B 级开源模型用 PEFT 调透」比盲目追逐更大模型更现实。

但需要保留三点限定：

- 多数结果是特定数据集上的任务级评测，不是真实课堂长期有效性试验。
- 「超过 70B」类结论只在对应模型、任务和数据分布内成立，不能外推为通用规律。
- EduChat 属于教育大模型生态底座，并非纯 PEFT 方法；本地部署也不等同于绝对隐私保护。

### 6.4 教育场景尚未回答的问题

1. **持续学习与课标迭代**：教材和课标逐年更新，适配器级增量更新如何避免灾难性遗忘并保留旧课标能力？
2. **多校联邦微调**：多所学校共训一个适配器，而不共享学生原始数据，效果、隐私和通信成本如何兼得？
3. **评分公平性与可解释性**：作文评分、答题评分中，rubric 条件化、偏差控制和评分理由生成仍缺系统化框架。
4. **适配器自动选型**：教育任务的 LoRA 秩、alpha、adapter 位置和层排列仍多靠网格搜索，综述中的 NOAH/AUTOPEFT 式自动配置尚未在教育任务落地。
5. **评测口径**：教育任务普遍缺少真实课堂有效性、跨学段/跨学科泛化、长期学习保持与安全回归的统一基准。

---

## 7 结语

PEFT 的价值是把模型定制从「全量复制一份权重」转为「冻结主干 + 轻量增量」。它同时改变了模型定制的经济结构：适配器体积小、可组合、可服务化，使教育机构、小团队和私有化部署重新获得适配大模型的可能。

但参数少只是起点。判断一个 PEFT 方案是否适合教育场景，需要同时看四件事：**能否在有限算力下训得动，能否在多学科、多版本下供得起，能否在隐私约束下放得下，效果是否可验证、可回滚**。综述提供的分类、效率杠杆和系统框架，正是回答这些问题的地图；教育落地则需要补充课堂证据、公平性评测和长期持续学习研究。

---

## 附录 A：主综述题录

- **标题**：Parameter-Efficient Fine-Tuning for Large Models: A Comprehensive Survey
- **作者**：Zeyu Han, Chao Gao, Jinyang Liu, Jeff (Jun) Zhang, Sai Qian Zhang
- **标识**：arXiv:2403.14608, 2024
- **结构**：引言 → 背景 → 四类分类学 → 高效设计 → 跨架构应用 → 系统设计 → 结论与未来方向

## 附录 B：奠基 PEFT 工作题录

1. Houlsby et al., *Parameter-Efficient Transfer Learning for NLP*, ICML 2019, arXiv:1902.00751.
2. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022, arXiv:2106.09685.
3. Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023, arXiv:2305.14314.
4. Lester et al., *The Power of Scale for Parameter-Efficient Prompt Tuning*, EMNLP 2021, arXiv:2104.08691.
5. Ben Zaken et al., *BitFit: Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models*, 2021.
6. Liu et al., *IA³: Few-Shot Parameter-Efficient Fine-Tuning by Inhibiting and Amplifying Inner Activations*, 2022.
7. Mao et al., *UniPELT: A Unified Framework for Parameter-Efficient Language Model Tuning*, 2022.

## 附录 C：教育延伸文献线索

教育案例的完整链接、基座模型和指标见 `PEFT-for_Edu.md`。这些文献属于综述之外的补充检索，不代表主综述已覆盖教育方向。
