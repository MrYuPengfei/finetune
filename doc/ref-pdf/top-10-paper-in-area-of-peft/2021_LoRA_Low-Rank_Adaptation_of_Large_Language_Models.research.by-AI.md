# LoRA: Low-Rank Adaptation of Large Language Models

**一句话**：把权重更新假设成低秩：冻结原权重 W，只训练 ΔW=BA 两个小矩阵，训练完可合并回 W，推理零额外开销——PEFT 至今的默认答案。

## 元信息
- 作者：Edward J. Hu, Yelong Shen, Phillip Wallis et al.
- 发表：International Conference on Learning Representations (ICLR)，2022
- arXiv：2106.09685　链接：https://arxiv.org/abs/2106.09685


## 研究问题
全量微调 GPT-3 175B 要为每个任务存一份 175B 副本，训练与部署都不可承受；adapter 虽省参数，却串在主干里增加推理延迟。

## 方法要点
对每层权重做低秩分解 ΔW = B·A（r 常取 4–64），A 高斯初始化、B 零初始化，冻结 W；前向为 Wx + BAx，训练完把 BA 加回 W 即可无损合并。

## 证据与结果
GPT-3 175B 上可训练参数减少 10,000 倍、显存减少 3 倍；在 RoBERTa、DeBERTa、GPT-2、GPT-3 上质量不输全量微调，训练吞吐更高且无额外推理延迟。

## 局限与风险
低秩假设并非对所有任务成立，rank 与目标模块的选择强依赖经验；多任务合并时 adapter 之间会相互干扰；全量微调在数据充足时仍有上限优势。

## 在 PEFT 脉络中的位置
以“重参数化 + 可合并”解决了 adapter 的推理开销问题，直接定义此后 PEFT 的工程标准（HuggingFace PEFT、vLLM 多 LoRA 均以其为基座），也是 QLoRA、DoRA、PiSSA 等一整条改进链的起点。
