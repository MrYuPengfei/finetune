# UniPELT: A Unified Framework for Parameter-Efficient Language Model Tuning

**一句话**：用一个可学习的门控把 LoRA、Prefix-Tuning、Adapter 三种 PEFT 模块组合起来，按任务自动加权，统一框架下超过任一单方法。

## 元信息
- 作者：Yuning Mao, Lambert Mathias, Rui Hou et al.
- 发表：Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL)，2022
- arXiv：2110.07577　链接：https://arxiv.org/abs/2110.07577


## 研究问题
四类 PEFT 方法各有适用边界，但此前缺少一个能自动选择、组合它们的统一框架；人工选型成本高且依赖经验。

## 方法要点
在每层同时挂 LoRA、prefix、adapter 三种模块，引入一个可训练门控网络对三者输出加权求和，冻结主干，只训练模块与门控。

## 证据与结果
在 GLUE 与多种 NLU 任务上，UniPELT 优于单方法基线，部分设置接近或超过全量微调；门控权重显示不同层偏好不同模块。

## 局限与风险
三套模块同时挂载，参数量与显存开销高于单方法；门控本身需要额外训练；复杂度换来的增益在不同任务上并不稳定。

## 在 PEFT 脉络中的位置
代表“组合式 PEFT”思路，说明方法之间可以互补；但工程上更重的结构，最终被“一个 LoRA 打天下 + 按需换 rank”的简洁方案盖过。
