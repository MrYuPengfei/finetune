# Compacter: Efficient Low-Rank Hypercomplex Adapter Layers

**一句话**：用 Kronecker 积与超复数乘法把 adapter 的参数量再压两个数量级：只训 0.047% 参数，GLUE 追平全量微调，SuperGLUE 与低资源场景反超。

## 元信息
- 作者：Rabeeh Karimi Mahabadi, James Henderson, Sebastian Ruder
- 发表：Advances in Neural Information Processing Systems 34 (NeurIPS)，2021
- arXiv：2106.04647　链接：https://arxiv.org/abs/2106.04647


## 研究问题
普通 adapter 仍有可观参数；低秩、prompt 类方法要么参数还是偏多，要么在低资源下不稳定、性能落后。

## 方法要点
把每个 adapter 权重写成共享“慢”权重与任务专属 rank-one “快”矩阵的 Kronecker 和，并用 PHM（参数化超复数乘法）进一步共享；参数复杂度从 O(kd) 降到 O(k+d)。

## 证据与结果
T5-Base 上 GLUE 与全量微调相当，SuperGLUE 与低资源任务上优于全量微调；0.047% 的可训练参数即可完成适配。

## 局限与风险
结构实现依赖自定义层，工程落地不如 LoRA 轻便；超复数/张量分解带来额外超参；在生成任务上的验证有限。

## 在 PEFT 脉络中的位置
代表 adapter 路线的“极致压缩”分支，说明结构式方法可以通过权重共享把参数压到万分之一量级，但推理仍需额外计算，最终未能撼动 LoRA 的工程地位。
