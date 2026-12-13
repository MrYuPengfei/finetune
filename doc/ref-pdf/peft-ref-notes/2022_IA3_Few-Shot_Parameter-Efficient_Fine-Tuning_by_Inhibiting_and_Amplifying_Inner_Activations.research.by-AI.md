# Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning

**一句话**：只学三组向量去缩放 attention 的 K、V 与 FFN 中间激活，0.01% 参数即可在 few-shot 上优于 in-context learning，且更便宜。

## 元信息
- 作者：Haokun Liu, Derek Tam, Mohammed Muqeeth et al.
- 发表：Advances in Neural Information Processing Systems 35 (NeurIPS)，2022
- arXiv：2205.05638　链接：https://arxiv.org/abs/2205.05638


## 研究问题
few-shot ICL 每次预测都要把示例放进上下文，计算、显存与存储开销大；PEFT 能否在 few-shot 上稳定胜过 ICL，缺少严格对比。

## 方法要点
对每层 attention 的 key、value 以及 FFN 的第二层激活乘以可训练缩放向量（IA3），冻结全部原权重；不加新层、不占上下文。

## 证据与结果
T0-3B 等模型上，few-shot IA3 优于 ICL，且训练/推理成本更低；在 SuperGLUE 等任务上接近或超过全量微调；可训练参数约 0.01%。

## 局限与风险
缩放向量表达力有限，复杂任务需更多参数；对初始化与学习率敏感；在长上下文生成任务上的验证不足。

## 在 PEFT 脉络中的位置
把 PEFT 的“参数效率”推到万分之一量级，并首次系统论证“PEFT 比 ICL 更划算”；其重缩放思路后来被 TARE 等 token-aware 方法继承。
