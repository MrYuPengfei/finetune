# Skill-Aware Data Selection and Fine-Tuning for Data-Efficient Reasoning Distillation

**一句话**：不盲目蒸馏全部数据：先诊断学生模型的弱技能，再从 100K 教师语料里选 1,000 条针对性样本，配合技能分解式 SFT，数学推理稳定超过随机采样。

## 元信息
- 作者：Lechen Zhang, Yunxiang Zhang, Wei Hu et al.
- 发表：Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL), Volume 2: Short Papers，2026
- arXiv：2601.10109　链接：https://arxiv.org/abs/2601.10109


## 研究问题
推理蒸馏通常依赖大规模 SFT 数据，成本高且大量样本对学生已掌握的技能是重复训练。

## 方法要点
两部分：技能化数据选择（按学生弱技能挑题）；技能感知微调（训练时显式分解解题步骤与技能标签）。

## 证据与结果
仅 1,000 条样本，在 5 个数学推理基准上比随机 SFT 高 1.6%（Qwen3-4B）与 1.4%（Qwen3-8B）；增益集中在被训练的技能上。

## 局限与风险
技能标签与诊断依赖额外模型或人工定义；只在数学推理上验证；教师语料分布偏移时选择策略可能失效。

## 在 PEFT 脉络中的位置
代表“数据高效蒸馏”路线：PEFT 的效率问题被重新表述为“每条样本的信息量”；与 DUCL 一起构成数据侧效率前沿。
