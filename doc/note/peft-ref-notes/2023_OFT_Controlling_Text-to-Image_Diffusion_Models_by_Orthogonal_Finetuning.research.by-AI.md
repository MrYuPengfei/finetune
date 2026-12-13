# Controlling Text-to-Image Diffusion by Orthogonal Finetuning

**一句话**：用正交变换而非低秩加法来微调扩散模型：可证明保持神经元间的超球能量，生成语义不漂移，收敛更快。

## 元信息
- 作者：Zeju Qiu, Weiyang Liu, Haiwen Feng et al.
- 发表：Advances in Neural Information Processing Systems 36 (NeurIPS)，2023
- arXiv：2306.07280　链接：https://arxiv.org/abs/2306.07280


## 研究问题
文本到图像扩散模型的全量微调容易破坏预训练生成能力；LoRA 式低秩更新缺少保持语义结构的理论保证。

## 方法要点
把权重更新约束为正交矩阵（Cayley 参数化），对神经元做保角旋转，理论上保持 pairwise 超球能量；进一步提出带半径约束的 COFT 提升稳定性。

## 证据与结果
在 subject-driven 生成与 controllable 生成两类任务上，OFT/COFT 的生成质量与收敛速度优于全量微调、LoRA 等基线，且显著减少可训练参数。

## 局限与风险
正交参数化的计算与实现成本高于 LoRA；在 LLM 文本任务上的验证较少；半径约束需调。

## 在 PEFT 脉络中的位置
把 PEFT 从“低秩”扩展到“几何约束”，是扩散模型适配的主流方案之一；它提示参数效率之外，“更新保持什么不变量”同样关键。
