# LLaMA-Adapter: Efficient Fine-tuning of Language Models with Zero-init Attention

**一句话**：给 LLaMA 加一层零初始化的可学习 adapter 注意力，仅 1.2M 参数、52K 指令数据就把 7B 模型调成指令跟随模型，训练不到一小时。

## 元信息
- 作者：Renrui Zhang, Jiaming Han, Chris Liu et al.
- 发表：International Conference on Learning Representations (ICLR)，2024
- arXiv：2303.16199　链接：https://arxiv.org/abs/2303.16199


## 研究问题
全量指令微调 LLaMA 成本高；已有 PEFT 方法在生成式指令跟随任务上的效果与稳定性尚未验证。

## 方法要点
在每层插入一组可学习的 adapter prompt，通过零初始化门控注意力逐步注入信息，保证训练初期不破坏原模型；只训练 adapter 与少量门控参数。

## 证据与结果
LLaMA-7B 上仅用 52K 自建指令数据、1.2M 可训练参数，指令跟随表现接近 Alpaca 等全量微调方案，训练约 1 小时（8 卡）。

## 局限与风险
指令数据规模小、评测以 GPT-4 打分为主，结论强度有限；adapter prompt 占用序列长度；多轮对话与长上下文表现未充分验证。

## 在 PEFT 脉络中的位置
把 adapter/prompt 思路带进开源 LLM 指令微调，是 2023 年“低成本对齐”浪潮的代表作之一，也暴露了软提示占用上下文的结构性缺陷。
