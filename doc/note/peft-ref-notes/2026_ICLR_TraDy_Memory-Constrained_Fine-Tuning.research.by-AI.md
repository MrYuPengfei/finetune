# Study of Training Dynamics for Memory-Constrained Fine-Tuning

**一句话**：内存受限微调不靠猜：层重要性可由架构先验确定，配合跨 epoch 的动态通道重采样，在严格显存约束下做到 SOTA，激活稀疏 99%。

## 元信息
- 作者：Aël Quélennec, Nour Hezbri, Pavlo Mozharovskyi et al.
- 发表：International Conference on Learning Representations (ICLR)，2026
- arXiv：2510.19675　链接：https://arxiv.org/abs/2510.19675


## 研究问题
大模型训练受显存限制；静态通道选择或固定层更新无法兼顾梯度近似质量与内存。

## 方法要点
预先按架构确定哪些层需要更新，在这些层内做跨 epoch 的随机通道重采样（动态选择），以随机梯度近似替代全通道更新。

## 证据与结果
多种下游任务与架构上达到 SOTA，同时维持严格内存约束：最高 99% 激活稀疏、95% 权重导数稀疏、权重导数计算 FLOPs 降低 97%。

## 局限与风险
随机通道选择带来方差，需足够 epoch 才能收敛；层重要性先验依赖架构族；对生成式大模型的端到端验证有限。

## 在 PEFT 脉络中的位置
把“训练动力学 + 内存约束”做成 PEFT 的另一种入口：不改权重结构，只改哪些通道参与更新；与梯度稀疏、GaLore 类方法互补。
