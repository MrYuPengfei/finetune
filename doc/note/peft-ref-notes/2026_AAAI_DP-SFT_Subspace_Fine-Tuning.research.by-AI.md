# Differentially Private Subspace Fine-Tuning for Large Language Models

**一句话**：把差分隐私噪声只加在“任务相关的低维子空间”里，而不是铺满整个高维参数空间：隐私预算不变，噪声范数大降，微调精度与稳定性回升。

## 元信息
- 作者：Lele Zheng, Xiang Wang, Tao Zhang et al.
- 发表：Proceedings of the 40th AAAI Conference on Artificial Intelligence (AAAI-26)，2026
- arXiv：2601.11113　链接：https://arxiv.org/abs/2601.11113


## 研究问题
LLM 下游微调常接触敏感数据；标准 DP-SGD 在高维参数上注入的噪声范数过大，严重损伤性能并让训练不稳定。

## 方法要点
两阶段：先用主梯度方向识别任务特定的低维子空间；再把完整梯度投影进去、加 DP 噪声、投影回原空间更新；其余方向不动。

## 证据与结果
多数据集上在同等严格 DP 约束下优于 DP 微调基线，精度与稳定性提升、收敛更快。

## 局限与风险
子空间估计本身消耗隐私预算与计算；主梯度方向依赖任务数据分布；极低 ε 下仍有性能上限。

## 在 PEFT 脉络中的位置
把“隐私”接入 PEFT 的参数效率叙事：既然有效更新本就低秩，隐私噪声也该只落在这个子空间；是隐私计算与 PEFT 交叉的代表工作。
