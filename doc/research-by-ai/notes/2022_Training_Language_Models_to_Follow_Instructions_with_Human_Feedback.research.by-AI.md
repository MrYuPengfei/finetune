# Training language models to follow instructions with human feedback

**一句话**：用人类反馈三阶段训练（SFT → 奖励模型 → PPO）把 GPT-3 调成会听指令的模型；1.3B 版本的人类偏好已胜过 175B GPT-3。

## 元信息
- 作者：Long Ouyang, Jeff Wu, Xu Jiang et al.
- 发表：Advances in Neural Information Processing Systems 35 (NeurIPS)，2022
- arXiv：2203.02155　链接：https://arxiv.org/abs/2203.02155


## 研究问题
模型越大并不自动越符合人类意图，输出可能不真实、有毒或无用；需要把“对齐”作为独立训练目标。

## 方法要点
第一阶段监督微调示范数据；第二阶段用成对比较训练奖励模型；第三阶段用 PPO 以奖励模型为目标优化策略，并加 KL 约束防止漂移。

## 证据与结果
人工评测中 InstructGPT 1.3B 优于 GPT-3 175B；在 12 项任务上更符合指令；RLHF 模型在 TruthfulQA 上更真实、毒性更低。

## 局限与风险
RLHF 流程复杂、成本高且不稳定；奖励模型会被过度优化；标注偏好存在偏差。

## 在 PEFT 脉络中的位置
把“对齐微调”变成独立阶段，直接催生 DPO 等更轻的偏好优化方法；它也为 PEFT 提供了最大的应用场景——低成本个性化对齐。
