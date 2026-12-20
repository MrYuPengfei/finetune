# BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding

**一句话**：用双向 Transformer + 掩码语言模型做预训练，再只加一个输出层微调，就在 11 项 NLP 任务上刷新 SOTA——PEFT 讨论的“预训练基座”由此定型。

## 元信息
- 作者：Jacob Devlin, Ming-Wei Chang, Kenton Lee et al.
- 发表：Proceedings of NAACL-HLT 2019，2018
- arXiv：1810.04805　链接：https://arxiv.org/abs/1810.04805


## 研究问题
此前的预训练表示要么单向（GPT），要么只做特征抽取（ELMo），下游仍要重造任务结构，迁移效率低。

## 方法要点
Masked LM + Next Sentence Prediction 联合预训练深层双向 Transformer；下游只需在 [CLS] 上接一个轻量分类头，全参数微调。

## 证据与结果
Base 110M、Large 340M；GLUE 7.7 分绝对提升，11 项任务 SOTA；SQuAD v1.1 F1 93.2、v2.0 F1 83.1。

## 局限与风险
全量微调仍是每个任务一份模型，参数效率问题留给了后来的 adapter/LoRA；NSP 后来被证明作用有限。

## 在 PEFT 脉络中的位置
提供 PEFT 的“冻结对象”：没有 BERT 这类预训练基座与统一微调接口，就没有“只调少量参数”的问题意识；本库把它列为背景文献而非 PEFT 方法。
