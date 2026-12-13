# P-Tuning v2: Prompt Tuning Can Be Comparable to Fine-tuning Universally Across Scales and Tasks

**一句话**：把 soft prompt 从输入层铺到每一层，做成“深层 prompt tuning”，让 prompt 方法第一次在 NLU 上全面追平全量微调，参数只占 0.1%–3%。

## 元信息
- 作者：Xiao Liu, Kaixuan Ji, Yicheng Fu et al.
- 发表：Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL)，2022
- arXiv：2110.07602　链接：https://arxiv.org/abs/2110.07602


## 研究问题
第一代 prompt tuning 只在输入嵌入前加软提示，小模型上明显落后全量微调，序列标注等任务尤其吃亏，被认为只是大模型专属技巧。

## 方法要点
在每层 Transformer 前插入可训练的连续 prompt（深层 prompt），并去掉传统 prompt 中的重参数化与 verbalizer，改用任务头；配合优化后的初始化与学习率策略。

## 证据与结果
在 330M–10B 多个规模、NLU 与序列标注任务上，P-Tuning v2 与全量微调可比，显著优于第一代 prompt tuning；小模型上同样有效。

## 局限与风险
prompt 会占用上下文长度，推理时增加 KV 计算；对生成式任务的稳定性仍不如 LoRA；不同任务需要重新调 prompt 长度与初始化。

## 在 PEFT 脉络中的位置
与 Prefix-Tuning 一起把“输入侧软提示”推到可用水平，证明 prompt 不是大模型专属；但它对上下文资源的占用，成为 LoRA 路线胜出的关键反面教材。
