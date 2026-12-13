# PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models

**一句话**：用原权重的主奇异值/奇异向量初始化 LoRA 的 A、B，把“噪声+零”的起点换成“主成分”，收敛更快、效果更好，且架构与 LoRA 完全兼容。

## 元信息
- 作者：Fanxu Meng, Zhaohui Wang, Muhan Zhang
- 发表：Advances in Neural Information Processing Systems 37 (NeurIPS)，2024
- arXiv：2404.02948　链接：https://arxiv.org/abs/2404.02948


## 研究问题
LoRA 的 A 用高斯噪声、B 置零初始化，起点远离目标更新方向，导致收敛慢、性能受限。

## 方法要点
对 W 做 SVD，取前 r 个主成分初始化 A、B，剩余成分放入冻结的残差矩阵 W_res；训练时只更新主成分对应的低秩部分。

## 证据与结果
184M–70B 共 12 个模型、5 个生成与 8 个理解任务上稳定优于 LoRA；Mistral-7B 在 GSM8K 上 72.86% 对 LoRA 67.7%；QPiSSA 在 LLaMA-3-70B 上 86.05% 对 QLoRA 81.73%；SVD 初始化只需数秒。

## 局限与风险
主成分初始化把“最重要的方向”先占满，可能限制后续任务特化；SVD 对超大模型仍需工程优化；与量化结合时要注意残差精度。

## 在 PEFT 脉络中的位置
把 LoRA 的初始化从“随机”推进到“谱初始化”，是 2024 年最实用的 LoRA 改进之一；它与 DoRA、LoFT 共同回答“如何让低秩更新更像全量更新”。
