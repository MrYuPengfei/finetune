# Parameter-Efficient Fine-Tuning for Large Models: A Comprehensive Survey

**一句话**：把 PEFT 从零散方法收成一张体系图：按“加性 / 选择性 / 重参数化 / 混合”四类分类，并把参数高效训练、高效推理、多模态与系统实现一并纳入。

## 元信息
- 作者：Zeyu Han, Chao Gao, Jinyang Liu et al.
- 发表：arXiv preprint，2024
- arXiv：2403.14608　链接：https://arxiv.org/abs/2403.14608


## 研究问题
2020–2024 年 PEFT 方法爆发，术语、分类与评测口径混乱，新研究者难以判断方法之间的真实差异与适用边界。

## 方法要点
以“改什么”为主线建立四类分类轴：additive（Adapter、Prefix/Prompt/P-Tuning v2、IA³、SSF、IPA）、selective（BitFit、Diff Pruning 等）、reparameterized（以 LoRA 为代表，含 AdaLoRA、DoRA、VeRA、LoRA+ 等）、hybrid（UniPELT、S4、MAM Adapter、NOAH/AUTOPEFT、LLM-Adapters）；再按训练、推理、显存、多模态与部署维度展开。

## 证据与结果
系统对比各类方法在 NLP、CV、多模态与扩散模型上的表现，总结参数占比、性能差距、显存与吞吐的权衡，并给出选型建议。

## 局限与风险
综述以转述为主，缺少统一的再实验；部分新方法（2025–2026）未覆盖；分类轴之间仍有交叉，边界不完全 MECE。

## 在 PEFT 脉络中的位置
本库的“地图级”文献：适合作为入门与选型的第一读物，也为本报告的路线划分提供了分类骨架。
