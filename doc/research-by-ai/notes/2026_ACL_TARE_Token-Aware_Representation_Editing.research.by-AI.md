# TARE: Lightweight Token-Aware Representation Editing for Fine-tuning Transformer-like Models

**一句话**：在每个 FFN 后放一个轻量选择器，按 token 选 top-k 个“表示编辑器”，只调 0.0392% 参数，就在知识/数学推理与 GLUE 上超过 LoRA、DoRA、LoReFT。

## 元信息
- 作者：Yulong Wang, Siyu Zhao
- 发表：Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL), Volume 1: Long Papers，2026
- arXiv：—　链接：—


## 研究问题
低秩权重更新成本高；全局表示编辑又对 token 级上下文欠拟合，PEFT 需要更细粒度且更便宜的编辑方式。

## 方法要点
FFN 后接一个轻量 selector，对一小组对角缩放/偏置编辑器打分，每个 token 只激活 top-k 并混合其更新；配负载均衡损失；不替换 FFN、也非 MoE adapter。

## 证据与结果
LLaMA-3-8B 上知识推理 86.7%、数学推理 76.7%，RoBERTa GLUE 88.3%；仅 0.0392% 参数、训练峰值约 20GiB，优于 LoRA/DoRA/MiLoRA/LoReFT/RED。

## 局限与风险
top-k 路由与负载均衡引入额外超参；编辑器池容量有限；对多模态与长上下文的验证尚未展开。

## 在 PEFT 脉络中的位置
2026 年 token-aware 表示编辑的代表，把 ReFT 的“编辑表示”与 MoE 的“稀疏路由”结合；它的 Pareto 前沿说明“少参数 + 细粒度”可以同时成立。
