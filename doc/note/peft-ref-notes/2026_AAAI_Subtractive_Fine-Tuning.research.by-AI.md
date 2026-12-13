# Less Is More: Rethinking Parameter-Efficient Fine-Tuning from a Subtractive Perspective

**一句话**：反其道而行：不往模型里加模块，而是把冗余运算“减”成一个可微的 filter block，用伪逆继承原模块知识，只调 filter，参数还少了 12%。

## 元信息
- 作者：Tianqi Jiang, Liu Yang, Xi-Le Zhao et al.
- 发表：Proceedings of the 40th AAAI Conference on Artificial Intelligence (AAAI-26)，2026
- arXiv：—　链接：—


## 研究问题
主流 PEFT 都是加法式（adapter、LoRA、prompt），忽略预训练模型内部的冗余与任务冲突，还引入推理延迟。

## 方法要点
把原模块中多个冗余操作等价替换为一个紧凑 filter block，用伪逆矩阵构造初值以继承被替换模块的知识；冻结其余参数，只微调 filter。

## 证据与结果
VTAB 上 74.04% 对全量微调 65.57%（+8.47%），整体参数减少 12%，推理更快；多类下游任务优于现有 PEFT。

## 局限与风险
模块替换需针对架构手工设计；伪逆构造有数值稳定性要求；减法可能误删任务所需知识，域差距大时风险更高。

## 在 PEFT 脉络中的位置
提出“减法式 PEFT”这一新轴：参数效率不只来自少加参数，也来自删冗余；它挑战了 additive 范式的默认假设。
