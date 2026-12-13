# MiniCPM5-1B 数学解题实验：PEFT 四类效率统一报告

> 本报告由 `experiments/task_1/scripts/report_peft_efficiency.py` 从既有指标 JSON 生成。
> 脚本只读 `experiments/task_1/**/summary/*.json`，不修改 `data/`、模型权重或任何 run 产物。

## 1. 方法分类

分类口径来自 [PEFT 研究综述](../research-by-ai/peft.research.by-AI.md) 的四条技术路线。

| 方法 | 路线 | 结构变化 | 可合并性 | 推理开销 | 上下文成本 |
|---|---|---|---|---|---|
| 原始基座 | 无适配 | 不改变参数或结构 | 不适用 | 无额外分支 | 无 |
| 全参数微调 | 全量参数更新 | 不改变结构，全部参数更新 | 权重本身即最终模型 | 无额外分支 | 无 |
| LoRA pilot | 低秩重参数化 | 线性层旁路 ΔW=BA | 是 | 合并后为零；未合并时有旁路矩阵 | 无 |
| QLoRA pilot | 量化低秩重参数化 | 4-bit NF4 基座 + LoRA 旁路 | 本实验未合并；需 4-bit 基座 + adapter | 未合并时有 LoRA 旁路，基座为 4-bit | 无 |
| 原生 Houlsby Adapter | 瓶颈结构插入 | 每层 attention 与 FFN 后插入串行模块 | 否 | 串行模块，存在额外计算与内核调用 | 无 |
| Prompt Tuning | 输入侧软提示 | 输入嵌入前拼接虚拟 token | 否 | 不增层，但增加 KV 计算 | 占用上下文长度 |
| LoRA 合并部署 | 低秩重参数化 + 合并 | 已合并回线性权重 | 已完成 | 零额外分支 | 无 |

## 2. 四类效率口径

| 效率维度 | 本报告对应字段 | 不应混同的结论 |
|---|---|---|
| 参数效率 | 总参数、可训练参数、可训练占比 | 参数少不等于训练快或推理快 |
| 训练效率 | 训练耗时、samples/s、峰值显存、优化器状态 | 显存低不等于吞吐高；QLoRA 即典型例子 |
| 数据效率 | 训练/验证样本、监督 token、长度分位数 | 固定子集上的结果不代表全量数据结论 |
| 推理效率 | 生成 token、评测耗时、峰值显存、是否可合并 | 未实测端到端延迟时不能断言吞吐优势 |

## 3. 参数与训练效率（受控 pilot，256 steps）

| 方法 | 路线 | 基座参数 | 总参数 | 可训练参数 | 可训练占比 | 训练 s | 样本/s | 峰值 allocated | 峰值 reserved | 优化器状态 | artifact |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 全参数微调 | 全量参数更新 | 1,080,632,832 | 1,080,632,832 | 1,080,632,832 | 100.0000% | 440.3 | 4.651 | 7.04 GiB | 7.21 GiB | 4.0 MiB | 2070.6 MiB |
| LoRA pilot | 低秩重参数化 | 1,080,632,832 | 1,091,839,488 | 11,206,656 | 1.0264% | 505.6 | 4.051 | 2.45 GiB | 2.51 GiB | 2.7 MiB | 21.4 MiB |
| QLoRA pilot | 量化低秩重参数化 | 1,080,632,832 | 1,091,839,488 | 11,206,656 | 1.0264% | 959.8 | 2.134 | 1.52 GiB | 2.63 GiB | 2.7 MiB | 21.4 MiB |
| 原生 Houlsby Adapter | 瓶颈结构插入 | 1,080,632,832 | 1,094,866,944 | 14,309,376 | 1.3070% | 410.5 | 4.988 | 2.51 GiB | 3.60 GiB | 1.2 MiB | 27.3 MiB |

QLoRA 的 4-bit 权重在 `parameters` 中按 `quant_state.shape` 计为逻辑参数；
packed storage 计数保留在各自 `train_metrics.json` 的 `quantization` 字段。

## 4. 数据效率

| 方法 | 训练样本上限 | 验证样本上限 | 最大长度 | epochs | 有效 batch | 入选训练 | 入选验证 | 监督 token | token P50 | token P95 | 超长剔除 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 全参数微调 | 2,048 | 256 | 384 | 1.0 | 8 | 2,048 | 256 | 250,525 | 171 | 342 | 218 |
| LoRA pilot | 2,048 | 256 | 384 | 1.0 | 8 | 2,048 | 256 | 250,525 | 171 | 342 | 218 |
| QLoRA pilot | 2,048 | 256 | 384 | 1.0 | 8 | 2,048 | 256 | 250,525 | 171 | 342 | 218 |
| 原生 Houlsby Adapter | 2,048 | 256 | 384 | 1.0 | 8 | 2,048 | 256 | 250,525 | 171 | 342 | 218 |

四种方法共用同一份 2,048/256 受控子集。数据效率字段来自各 run 的 `tokenization_report.json`，
而非重新统计原始数据。

## 5. 推理与评测效率（GSM8K test 前 200 题）

| 方法 | 正确题数 | 准确率 | 解析失败 | 截断 | 格式命中 | 平均生成 token | 评测 s | 评测峰值 allocated | 推理结构 |
|---|---|---|---|---|---|---|---|---|---|
| 原始基座 | 78 | 39.00% | 7 | 164 | 74 | 487.36 | 2142.4 | 2.07 GiB | 无额外分支 |
| 全参数微调 | 108 | 54.00% | 2 | 2 | 191 | 116.30 | 499.3 | 2.07 GiB | 无额外分支 |
| LoRA pilot | 110 | 55.00% | 0 | 5 | 195 | 115.58 | 955.7 | 2.11 GiB | 合并后为零；未合并时有旁路矩阵 |
| LoRA 合并部署 | 111 | 55.50% | 0 | 4 | 194 | 113.55 | 438.5 | 2.07 GiB | 零额外分支 |
| 原生 Houlsby Adapter | 113 | 56.50% | 0 | 1 | 199 | 109.08 | 764.1 | 2.10 GiB | 串行模块，存在额外计算与内核调用 |
| QLoRA pilot | 97 | 48.50% | 2 | 7 | 193 | 120.56 | 1651.5 | 1.15 GiB | 未合并时有 LoRA 旁路，基座为 4-bit |

基础、FFT、LoRA 与 merged 指标来自 `math-pilot-eval-v1`；Adapter 与 QLoRA 来自各自独立评测 run。
生成 token 与准确率可以横向比较，但评测耗时还受基座精度、adapter 加载方式和硬件状态影响。

## 6. 阅读限制

1. 四种效率不能压缩成单一排名；参数效率最高的方案不一定训练或推理最快。
2. 所有方法均为固定种子 42 的单次 pilot，配对差异不能替代多种子显著性检验。
3. Adapter 有串行模块，但未实测端到端 decode 延迟；不能仅凭参数量判断其吞吐。
4. LoRA 已合并并通过 llama.cpp 验证；Adapter GGUF 仅为主干，QLoRA 未合并，三者部署产物不等价。
5. 本报告是既有指标的重新组织，不包含任何新的训练或评测结果。

## 7. 数据来源

- `experiments/task_1/Adapter/summary/math-adapter-bf16-pilot-v1`
- `experiments/task_1/FFT/summary/math-fft-bf16-pilot-v1`
- `experiments/task_1/LoRA/summary/math-lora-bf16-pilot-v1`
- `experiments/task_1/QLoRA/summary/math-qlora-bf16-pilot-v1`
- `experiments/task_1/Evaluation/summary/math-adapter-houlsby-eval-v1/adapter_metrics.json`
- `experiments/task_1/Evaluation/summary/math-pilot-eval-v1/base_metrics.json`
- `experiments/task_1/Evaluation/summary/math-pilot-eval-v1/fft_metrics.json`
- `experiments/task_1/Evaluation/summary/math-pilot-eval-v1/lora_metrics.json`
- `experiments/task_1/Evaluation/summary/math-pilot-eval-v1/merged_metrics.json`
- `experiments/task_1/Evaluation/summary/math-qlora-eval-v1/qlora_metrics.json`
