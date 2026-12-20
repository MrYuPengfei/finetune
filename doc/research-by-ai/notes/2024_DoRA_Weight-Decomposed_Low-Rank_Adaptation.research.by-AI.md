# DoRA: Weight-Decomposed Low-Rank Adaptation

**一句话**：把权重拆成“幅度”和“方向”两部分：方向用 LoRA 学、幅度单独学，缩小 LoRA 与全量微调之间的精度差距，且不增加推理开销。

## 元信息
- 作者：Shih-Yang Liu, Chien-Yi Wang, Hongxu Yin et al.
- 发表：Proceedings of the 41st International Conference on Machine Learning (ICML)，2024
- arXiv：2402.09353　链接：https://arxiv.org/abs/2402.09353


## 研究问题
LoRA 在不少任务上仍落后全量微调，已有解释多停留在秩不足，缺少对“学习能力差异”的结构性分析。

## 方法要点
对预训练权重做幅度-方向分解，方向更新用低秩 BA 表示，幅度用可训练向量；训练完同样可合并，推理无额外层。

## 证据与结果
在 LLaMA、LLaVA、VL-BART 的常识推理、视觉指令微调、图文/视频理解任务上稳定优于 LoRA；对 rank 变化更鲁棒，低 rank 下优势更明显。

## 局限与风险
多了一组幅度参数与分解计算，训练显存略增；幅度与方向的耦合方式仍是启发式；极大规模下收益边际递减。

## 在 PEFT 脉络中的位置
代表 LoRA 的“结构化改进”方向：不再只调秩，而是改变更新的几何形式；它与 LoRA+、PiSSA、LoFT 一起构成 2023–2026 年“把 LoRA 做得更像全量微调”的主线。
