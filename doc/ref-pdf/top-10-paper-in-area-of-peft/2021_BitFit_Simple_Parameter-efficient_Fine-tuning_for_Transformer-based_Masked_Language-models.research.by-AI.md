# BitFit: Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models

**一句话**：只调 bias 项（约 0.08% 参数）就能在中小数据上追平全量微调；它更像一个“微调到底学了什么”的探针。

## 元信息
- 作者：Elad Ben-Zaken, Shauli Ravfogel, Yoav Goldberg
- 发表：Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL)，2022
- arXiv：2106.10199　链接：https://arxiv.org/abs/2106.10199


## 研究问题
全量微调昂贵且每个任务一份模型；已有稀疏方法要么实现复杂，要么在中小数据上不稳定。

## 方法要点
冻结所有权重与 LayerNorm，只训练每个线性层与 LayerNorm 的 bias 项（可只调子集）；无额外模块、无推理开销。

## 证据与结果
BERT Base/Large 在 GLUE 等中小数据任务上与全量微调相当甚至更好；大数据上弱于全量微调，但与其他稀疏方法可比。

## 局限与风险
容量极小，复杂任务与大数据上明显触顶；bias 之间的作用机制缺少理论解释；对生成式大模型的效果有限。

## 在 PEFT 脉络中的位置
用最小可训练集证明了“微调主要在唤醒预训练知识，而非学习全新语言能力”；这一解释后来被 PEFT 社区广泛引用，也界定了稀疏路线的能力上限。
