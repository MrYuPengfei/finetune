# The Power of Scale for Parameter-Efficient Prompt Tuning

**一句话**：把 soft prompt 做到极致简单：只在输入前加一段可训练向量，11B 规模上追平全量微调，任务参数少三个数量级。

## 元信息
- 作者：Brian Lester, Rami Al-Rfou, Noah Constant
- 发表：Proceedings of EMNLP 2021，2021
- arXiv：2104.08691　链接：https://arxiv.org/abs/2104.08691


## 研究问题
GPT-3 式的离散 prompt 依赖手工设计，few-shot 性能不稳；软提示能否随模型规模扩展而追平全量微调，尚无定论。

## 方法要点
冻结 T5，只在输入嵌入前拼接一段可训练 soft prompt，端到端反向传播；系统比较 prompt 长度、初始化与模型规模的影响。

## 证据与结果
T5 从 Base 到 XXL（11B）：模型越大，prompt tuning 越接近全量微调，11B 时基本追平；在 SuperGLUE 上大幅优于 GPT-3 few-shot。

## 局限与风险
小模型上仍明显落后全量微调，方法高度依赖规模；prompt 占用输入长度；对任务类型（生成 vs 分类）敏感。

## 在 PEFT 脉络中的位置
确立了“soft prompt 随规模生效”的经验规律，是 prompt 路线的标志性工作；但也把小模型的短板暴露得很清楚。
