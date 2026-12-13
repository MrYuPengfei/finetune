# GateRA: Token-Aware Modulation for Parameter-Efficient Fine-Tuning

**一句话**：给 PEFT 分支加一个 token 级门控：简单 token 少更新、难 token 多更新，并用熵正则把门控压成近二值，prefill 阶段自动少改、decoding 阶段多改。

## 元信息
- 作者：Jie Ou, Shuaihong Jiang, Yingjun Du et al.
- 发表：Proceedings of the 40th AAAI Conference on Artificial Intelligence (AAAI-26)，2026
- arXiv：2511.17582　链接：https://arxiv.org/abs/2511.17582


## 研究问题
LoRA/DoRA 等对所有 token 施加相同强度的更新，忽略 token 重要性差异，容易在简单内容上过拟合、在关键位置欠适配。

## 方法要点
在标准 PEFT 分支上引入可学习门控，按 token 动态缩放更新强度；用熵正则鼓励接近 0/1 的稀疏决策；理论分析表明它等价于对 PEFT 路径做软梯度掩码。

## 证据与结果
在自回归语言建模与下游任务上优于 LoRA、DoRA、HiRA 等静态基线；可视化显示 prefill 冗余 token 的更新被抑制、decoding 阶段更新增强。

## 局限与风险
门控网络增加少量参数与计算；熵正则权重敏感；对长上下文与多模态的泛化尚待验证。

## 在 PEFT 脉络中的位置
把 PEFT 从“参数选择”推进到“token 选择”，与 TARE 的 token-aware 表示编辑同一潮流；也回应了“为什么同样 rank，生成任务效果差异大”的问题。
