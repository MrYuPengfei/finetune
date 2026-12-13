# Preserve and Sculpt: Manifold-Aligned Fine-tuning of Vision-Language Models for Few-Shot Learning

**一句话**：把特征分布看成语义流形：微调时对齐前后 Gram 矩阵以保住宏观/微观拓扑，再用图-文成对相似度“雕刻”类间可分性。

## 元信息
- 作者：Dexia Chen, Qianjie Zhu, Weibing Li et al.
- 发表：International Conference on Learning Representations (ICLR)，2026
- arXiv：2508.12877　链接：https://arxiv.org/abs/2508.12877


## 研究问题
CLIP 等 VLM 的 few-shot 适配常用参数高效微调或实例级一致性约束，但忽略数据分布的几何结构，容易把整体语义表示拉歪。

## 方法要点
以 Gram 矩阵对齐约束微调前后特征的宏观与微观拓扑，理论上近似 Gromov-Wasserstein 距离的上界；再配对图像/文本特征、优化成对相似度增强类可分性。

## 证据与结果
多个 few-shot 分类基准上显著提升精度，同时更好保留语义流形结构。

## 局限与风险
Gram 矩阵计算随 batch 增大而变贵；流形假设在强域偏移下可能不成立；主要验证在视觉-语言分类。

## 在 PEFT 脉络中的位置
把 PEFT 与几何正则结合，代表“保结构微调”方向；它补上了纯参数效率视角缺失的“表示不塌缩”问题。
