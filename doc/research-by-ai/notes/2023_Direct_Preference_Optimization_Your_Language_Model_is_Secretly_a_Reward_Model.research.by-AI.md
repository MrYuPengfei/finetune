# Direct Preference Optimization: Your Language Model is Secretly a Reward Model

**一句话**：把 RLHF 的“奖励模型 + PPO”折叠成一个分类损失：直接用偏好对训练语言模型，无奖励模型、无采样、无 RL 循环。

## 元信息
- 作者：Rafael Rafailov, Archit Sharma, Eric Mitchell et al.
- 发表：Advances in Neural Information Processing Systems 36 (NeurIPS)，2023
- arXiv：2305.18290　链接：https://arxiv.org/abs/2305.18290


## 研究问题
RLHF 需要先训奖励模型再用 PPO 优化，流程复杂、不稳定、调参困难，且奖励模型与策略分离带来额外误差。

## 方法要点
从 KL 约束下的最优策略推导出奖励的闭式表达，将其代入 Bradley-Terry 偏好模型，得到只含策略的 DPO 损失；训练就是对的分类。

## 证据与结果
在情感控制、摘要、对话等任务上匹配或超过 PPO 版 RLHF，训练更稳定、更简单、成本更低。

## 局限与风险
仍是离线偏好学习，依赖偏好数据质量；对在线探索与大分布偏移的适应性弱；理论推导依赖 KL 正则形式。

## 在 PEFT 脉络中的位置
把偏好优化从 RL 工程变成监督学习，是 2023 年后对齐微调的主流；它与 LoRA/QLoRA 组合，构成“低成本个性化”的标准配方。
