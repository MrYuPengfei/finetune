# LoRA+: Efficient Low Rank Adaptation of Large Models

**一句话**：指出 LoRA 的 A、B 两个矩阵用同一学习率在大宽度模型上并不最优，给它们设不同学习率（约 16:1）即可更快收敛、效果更好。

## 元信息
- 作者：Soufiane Hayou, Nikhil Ghosh, Bin Yu
- 发表：Proceedings of the 41st International Conference on Machine Learning (ICML)，2024
- arXiv：2402.12354　链接：https://arxiv.org/abs/2402.12354


## 研究问题
LoRA 默认对 A、B 使用相同学习率与相同优化器设置；在 embedding 维度很大的模型上，这种对称更新被认为限制了特征学习效率。

## 方法要点
用大宽度网络的尺度分析推导出 A、B 的有效学习率应不同，提出 η_B/η_A 取固定比例（常用 16），其余结构与 LoRA 完全一致。

## 证据与结果
多任务实验上带来 1–2% 的性能提升与最高约 2 倍的收敛加速，计算成本与 LoRA 相同。

## 局限与风险
最优比例依赖模型宽度与任务，缺少自适应规则；理论假设较强（线性化、无限宽度）；在极小模型或非 Transformer 结构上收益不稳。

## 在 PEFT 脉络中的位置
几乎零成本的“调参型”改进，说明 LoRA 的优化动力学本身仍有红利；这类工作降低了 PEFT 的使用门槛，也提醒社区“结构不是唯一变量”。
