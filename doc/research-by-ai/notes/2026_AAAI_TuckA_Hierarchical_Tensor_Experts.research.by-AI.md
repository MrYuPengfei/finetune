# TuckA: Hierarchical Compact Tensor Experts for Efficient Fine-Tuning

**一句话**：用一个 Tucker 分解出的 3D 张量装多个“小专家”，每个切片是一个专家，分层组织 + 批级路由，用紧凑结构打败单个大 adapter。

## 元信息
- 作者：Qifeng Lei, Zhiyong Yang, Qianqian Xu et al.
- 发表：Proceedings of the 40th AAAI Conference on Artificial Intelligence (AAAI-26)，2026
- arXiv：2511.06859　链接：https://arxiv.org/abs/2511.06859


## 研究问题
单一低秩 adapter 难以覆盖复杂任务的数据多样性；朴素 MoE 式多专家又会把参数量与路由开销推高。

## 方法要点
Tucker 分解生成紧凑 3D 张量，切片即专家；分层分组捕捉局部/全局模式；批级路由把 router 参数降为逐层路由的 1/L；数据感知初始化实现无损负载均衡。

## 证据与结果
NLU、图像分类、数学推理多类基准上有效，参数随专家数增长可控，路由开销显著低于逐层 MoE。

## 局限与风险
张量分解与分层路由实现复杂；专家收益依赖任务多样性；在超大规模 LLM 上的验证有限。

## 在 PEFT 脉络中的位置
把 MoE 的“多专家”思想压进 PEFT 的张量结构，是 2026 年“结构化扩容”的代表；它回答“低秩容量不够时，如何加容量而不爆参数”。
