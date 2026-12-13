# AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning

**一句话**：不再给所有层平均分配 rank，而是用重要性打分动态分配参数预算，在低预算区间把 LoRA 的效果明显往上抬。

## 元信息
- 作者：Qingru Zhang, Minshuo Chen, Alexander Bukharin et al.
- 发表：International Conference on Learning Representations (ICLR)，2023
- arXiv：2303.10512　链接：https://arxiv.org/abs/2303.10512


## 研究问题
LoRA 类方法通常对所有权重矩阵均匀分配 rank，忽略不同层、不同矩阵的重要性差异；预算紧张时这种平均主义尤其低效。

## 方法要点
用 SVD 形式参数化增量更新（P·Λ·Q），以敏感度/重要性分数评估每个奇异值三元组，按分数剪枝并重分配预算，配一个预算调度器控制总量。

## 证据与结果
NLP、问答、生成多类任务上优于 LoRA/Adapter 等基线，低预算设置下提升最明显；总参数预算可精确控制。

## 局限与风险
SVD 参数化与重要性估计带来额外计算与实现复杂度；重要性分数是局部近似，层间交互难以刻画；超参（初始 rank、调度曲线）仍需调。

## 在 PEFT 脉络中的位置
把“参数预算怎么花”变成显式优化问题，是 LoRA 从固定 rank 走向自适应分配的代表；其重要性打分思想后来被 DoRA、LoRA 剪枝与秩搜索工作反复借用。
