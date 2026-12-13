# ReFT: Representation Finetuning for Language Models

**一句话**：不改权重、改表示：在冻结模型的隐藏层上学习低秩线性干预（LoReFT），参数比 LoRA 少 15–65 倍，却在多数任务上更强。

## 元信息
- 作者：Zhengxuan Wu, Aryaman Arora, Zheng Wang et al.
- 发表：Proceedings of the 41st International Conference on Machine Learning (ICML)，2024
- arXiv：2404.03592　链接：https://arxiv.org/abs/2404.03592


## 研究问题
PEFT 一直默认“改权重”；可解释性研究显示表征携带丰富语义，直接编辑表征可能是更高效的适配方式。

## 方法要点
在冻结基座的隐藏表示上施加任务特定的低秩线性变换（LoReFT），只训练干预矩阵；提供效率更高的消融版本，均可直接替换现有 PEFT。

## 证据与结果
8 个常识推理、4 个算术推理、指令微调与 GLUE 上，ReFT 取得最佳效率-性能平衡，几乎总是超过 SOTA PEFT，参数效率比 LoRA 高 15–65 倍。

## 局限与风险
干预位置与层选择敏感；实现需 hook 模型内部表示，工程接入成本高于 LoRA；超长上下文与多模态的验证有限。

## 在 PEFT 脉络中的位置
开辟“表示侧 PEFT”路线，与 TARE、GateRA 的 token 级编辑汇流；它挑战了“权重低秩”这一默认假设，是 2024 年后最值得关注的范式分支。
