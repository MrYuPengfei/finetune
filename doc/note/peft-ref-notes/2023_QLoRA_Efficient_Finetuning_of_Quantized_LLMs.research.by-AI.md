# QLoRA: Efficient Finetuning of Quantized LLMs

**一句话**：把基座压到 4-bit 再挂 LoRA，让 65B 模型在单张 48GB 显卡上完成微调，并保持 16-bit 全量微调的任务性能。

## 元信息
- 作者：Tim Dettmers, Artidoro Pagnoni, Ari Holtzman et al.
- 发表：Advances in Neural Information Processing Systems 36 (NeurIPS)，2023
- arXiv：2305.14314　链接：https://arxiv.org/abs/2305.14314


## 研究问题
LLM 微调的瓶颈是显存：权重、梯度、优化器状态三份开销叠加；单纯量化又会损失精度，尤其在低比特下。

## 方法要点
三项关键设计：4-bit NormalFloat（NF4）分位量化、双重量化（对量化常数再量化）、分页优化器（显存峰值时换出）；梯度回传到冻结的 4-bit 基座上的 LoRA。

## 证据与结果
65B 模型单卡 48GB 可训，性能与 16-bit 全量微调相当；Guanaco 在 Vicuna 榜达到 ChatGPT 的 99.3%，单卡训练约 24 小时。

## 局限与风险
4-bit 推理依赖专用 kernel，吞吐与生态兼容性受限；NF4 假设权重近似正态；对超长上下文与多模态基座的支持有限。

## 在 PEFT 脉络中的位置
把“量化 + PEFT”合成消费级硬件可用的标准配方，是 PEFT 从实验室走向个人开发者与私有化部署的关键一步；Guanaco 也确立了“小数据高质量”的微调范式。
