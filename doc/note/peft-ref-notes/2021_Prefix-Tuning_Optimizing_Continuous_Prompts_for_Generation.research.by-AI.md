# Prefix-Tuning: Optimizing Continuous Prompts for Generation

**一句话**：不改模型任何权重，只在每层 attention 的 K/V 前拼一段可训练前缀，0.1% 参数在低资源生成任务上反超全量微调。

## 元信息
- 作者：Xiang Lisa Li, Percy Liang
- 发表：Proceedings of ACL-IJCNLP 2021，2021
- arXiv：2101.00190　链接：https://arxiv.org/abs/2101.00190


## 研究问题
生成任务的全量微调要为每个任务存一份模型；prompt 工程依赖离散模板，效果不稳定，且无法端到端优化。

## 方法要点
把一段连续向量作为“虚拟 token”前缀，分别加到每层 attention 的 key 与 value 上；冻结 LM，只优化前缀参数；用重参数化 MLP 稳定训练。

## 证据与结果
GPT-2 的 table-to-text 与 BART 的摘要任务：仅 0.1% 参数，低资源设置下优于全量微调，全量数据下与全量微调相当。

## 局限与风险
前缀占用上下文长度，长输入时挤压有效 token；对生成任务的稳定性依赖初始化与重参数化；不同任务需重新训练前缀。

## 在 PEFT 脉络中的位置
与 P-Tuning 系列共同开创输入侧软提示路线；其“占上下文”的代价，正是 LoRA 后来以零推理开销胜出的对照系。
