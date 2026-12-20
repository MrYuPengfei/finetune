# Parameter-Efficient Transfer Learning for NLP

**一句话**：把 adapter 模块插进 BERT 每层，冻结主干、只训 3.6% 参数，在 GLUE 上只差全量微调 0.4 个百分点——PEFT 真正的起点。

## 元信息
- 作者：Neil Houlsby, Andrei Giurgiu, Stanislaw Jastrzebski et al.
- 发表：Proceedings of the 36th International Conference on Machine Learning (ICML), PMLR 97，2019
- arXiv：1902.00751　链接：https://arxiv.org/abs/1902.00751


## 研究问题
全量微调要为每个下游任务保存一份完整模型副本，任务一多，存储与部署成本线性膨胀，且任务间无法共享参数。

## 方法要点
在 Transformer 每层的 self-attention 与 FFN 之后各插入一个瓶颈式 adapter（先降维、非线性、再升维），并用残差连接保证初始近似恒等；原模型参数全部冻结，每个任务只训练 adapter 与 LayerNorm。

## 证据与结果
BERT 上覆盖 26 个文本分类任务与 SQuAD：GLUE 上 3.6% 新增参数达到全量微调 0.4% 以内的性能；17 个额外分类任务平均每个任务仅 1.14% 新参数。

## 局限与风险
adapter 串在主干里，推理时多出额外层，吞吐低于无适配的基座；adapter 之间彼此独立，跨任务知识不共享。

## 在 PEFT 脉络中的位置
奠定了“冻结主干 + 注入小模块”的加性/结构式路线，直接催生 AdapterFusion、Compacter、UniPELT 等变体；其后 LoRA 走的是另一条“重参数化”路线，以可合并特性消除了 Adapter 的推理开销，并成为 PEFT 工程部署的主流基座。
