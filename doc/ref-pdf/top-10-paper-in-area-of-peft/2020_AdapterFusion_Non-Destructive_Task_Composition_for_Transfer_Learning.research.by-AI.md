# AdapterFusion: Non-Destructive Task Composition for Transfer Learning

**一句话**：把多任务 adapter 拆成“先各自学、再学习融合”两阶段，用注意力在层间组合多个 adapter，避免多任务训练中的灾难性遗忘与数据配比难题。

## 元信息
- 作者：Jonas Pfeiffer, Aishwarya Kamath, Andreas Rücklé et al.
- 发表：Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics (EACL)，2020
- arXiv：2005.00247　链接：https://arxiv.org/abs/2005.00247


## 研究问题
顺序微调会遗忘，多任务联合训练又难平衡数据；已有 adapter 各自封装任务知识，但没有办法在不破坏它们的前提下组合使用。

## 方法要点
第一阶段为每个任务独立训练 adapter（知识抽取）；第二阶段冻结所有 adapter，只训练每层的融合模块，用 query 对多个 adapter 的 key/value 做注意力加权（知识组合）。

## 证据与结果
在 16 个 NLU 任务上，AdapterFusion 稳定优于全量微调、多任务学习与单任务 adapter；单任务 adapter 融合在 11/16 个任务上超过多任务 adapter。

## 局限与风险
两阶段流程增加了训练与调度的工程复杂度；融合层引入额外参数与推理开销；任务数量很大时，融合模块的选择与路由仍是问题。

## 在 PEFT 脉络中的位置
把 adapter 从“单任务插件”推进到“可组合的知识模块”，是后来 LoRA 多适配器热插拔、模型路由与模块化服务化的思想前身。
