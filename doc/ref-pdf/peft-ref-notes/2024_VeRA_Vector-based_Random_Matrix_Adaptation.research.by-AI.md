# VeRA: Vector-based Random Matrix Adaptation

**一句话**：所有层共享一对冻结的随机低秩矩阵，只学每层的缩放向量，把可训练参数比 LoRA 再降一个数量级而性能不降。

## 元信息
- 作者：Dawid J. Kopiczko, Tijmen Blankevoort, Yuki M. Asano
- 发表：International Conference on Learning Representations (ICLR)，2024
- arXiv：2310.11454　链接：https://arxiv.org/abs/2310.11454


## 研究问题
LoRA 在多用户、多任务部署时，每个适配器仍要存一份低秩矩阵，存储随适配器数量线性增长。

## 方法要点
固定一对随机初始化的低秩矩阵 A、B 全层共享，为每层学习两个小缩放向量 d、b，实际更新为 B·diag(b)·diag(d)·A。

## 证据与结果
GLUE、E2E、图像分类与 7B/13B 指令微调上达到 LoRA 同级性能，可训练参数约为 LoRA 的 1/10。

## 局限与风险
共享随机矩阵限制了表达能力，极复杂任务上可能触顶；随机基座的种子与尺度需要调；对多模态大模型的验证较少。

## 在 PEFT 脉络中的位置
把 PEFT 的存储开销压到“每任务只存向量”的极限，是边缘部署、多租户服务的理想形态；也说明低秩矩阵本身可以不复用任务信息。
