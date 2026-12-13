# Finetuned Language Models Are Zero-Shot Learners

**一句话**：把 60 多个 NLP 数据集改写成自然语言指令做多任务微调，137B 的 FLAN 在未见任务上零样本反超 175B GPT-3。

## 元信息
- 作者：Jason Wei, Maarten Bosma, Vincent Y. Zhao et al.
- 发表：International Conference on Learning Representations (ICLR)，2021
- arXiv：2109.01652　链接：https://arxiv.org/abs/2109.01652


## 研究问题
大模型零样本能力弱，GPT-3 靠 few-shot 示例，推理时要重复喂样本，成本高且不稳定。

## 方法要点
将 60+ 数据集用指令模板verbalize，混合后对 137B 预训练模型做指令微调；评测全部在未见过任务类型上零样本进行。

## 证据与结果
在 25 个评测数据集中的 20 个上超过零样本 175B GPT-3；指令微调显著提升未见任务表现。

## 局限与风险
指令模板设计依赖人工；任务覆盖有限，跨语言/跨模态泛化未验证；全量微调成本高。

## 在 PEFT 脉络中的位置
确立“指令微调”范式，使“基座 + 轻量适配”成为后续主流；它也是 PEFT 在指令跟随场景爆发的任务背景。
