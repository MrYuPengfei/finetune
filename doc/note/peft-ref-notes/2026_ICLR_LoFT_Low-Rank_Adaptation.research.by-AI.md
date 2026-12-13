# LoFT: Low-Rank Adaptation That Behaves Like Full Fine-Tuning

**一句话**：不只把权重更新投影到低秩子空间，连 Adam 的一阶/二阶动量也一起投影，让低秩训练的动态学对齐全量微调，并省掉 α 调参。

## 元信息
- 作者：Nurbek Tastan, Stefanos Laskaridis, Martin Takac et al.
- 发表：International Conference on Learning Representations (ICLR)，2026
- arXiv：2505.21289　链接：https://arxiv.org/abs/2505.21289


## 研究问题
LoRA 与全量微调之间存在精度与收敛速度差距；已有改进多改结构或初始化，没有对齐优化器内部状态。

## 方法要点
把梯度、动量与方差都投影到同一低秩子空间，使低秩更新等价于全量更新在该子空间上的投影；由此缩放因子 α 可解析确定，无需网格搜索。

## 证据与结果
在多个下游任务上稳定优于 LoRA 及其变体，缩小与全量微调的差距，且推理零额外成本。

## 局限与风险
需要访问优化器状态并做投影，训练实现比 LoRA 复杂；子空间估计依赖任务梯度；对非 Adam 优化器的推广未验证。

## 在 PEFT 脉络中的位置
2026 年“LoRA 正统化”方向的代表：从“改结构”转向“对齐优化动力学”，说明低秩瓶颈可能不在表达能力，而在训练过程。
