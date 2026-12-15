# MiniCPM5-1B 数学解题实验：PEFT 四类效率统一报告

> 本报告由 `experiments/task_1/scripts/report_peft_efficiency.py` 从既有指标 JSON 生成。
> 脚本只读 `experiments/task_1` 下既有指标与配置 JSON，不修改 `data/`、模型权重或任何 run 产物。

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

## 3. 参数与训练效率（pilot 与 full 分列口径）

| 方法 | 运行口径 | 路线 | 基座参数 | 总参数 | 可训练参数 | 可训练占比 | 训练 s | 样本/s | 峰值 allocated / 单一记录 | 峰值 reserved | 优化器状态 | artifact |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 全参数微调 | pilot, 256 steps | 全量参数更新 | 1,080,632,832 | 1,080,632,832 | 1,080,632,832 | 100.0000% | 440.3 | 4.651 | 7.04 GiB | 7.21 GiB | 4.0 MiB | 2070.6 MiB |
| LoRA pilot | pilot, 256 steps | 低秩重参数化 | 1,080,632,832 | 1,091,839,488 | 11,206,656 | 1.0264% | 505.6 | 4.051 | 2.45 GiB | 2.51 GiB | 2.7 MiB | 21.4 MiB |
| QLoRA pilot | pilot, 256 steps | 量化低秩重参数化 | 1,080,632,832 | 1,091,839,488 | 11,206,656 | 1.0264% | 1184.3 | 1.729 | 1.53 GiB | 2.65 GiB | 22.4 MiB | 21.4 MiB |
| 原生 Houlsby Adapter | pilot, 256 steps | 瓶颈结构插入 | 1,080,632,832 | 1,094,866,944 | 14,309,376 | 1.3070% | 410.5 | 4.988 | 2.51 GiB | 3.60 GiB | 1.2 MiB | 27.3 MiB |
| Prompt Tuning | full, 3 epochs | 输入侧软提示 | 1,080,632,832 | 1,080,663,552 | 30,720 | 0.0028% | 18379.3 | 4.566 | 4.13 GiB * | — | — | 0.1 MiB |

前四种方法为 256-step 受控 pilot；Prompt Tuning 为全量 3 epoch 正式 run，
训练样本、长度预算与评测范围均不同，不能直接把耗时或 samples/s 当作同条件排名。
本报表 QLoRA 采用论文三项机制（NF4、double quant、`paged_adamw_8bit`）；旧 Adafactor 版保留为历史对照，不进入本表。
QLoRA 的 4-bit 权重在 `parameters` 中按 `quant_state.shape` 计为逻辑参数；
packed storage 计数保留在各自 `train_metrics.json` 的 `quantization` 字段。
QLoRA 优化器状态含 uint8/float32 混合分页状态，不能与旧 Adafactor 的状态字节数直接比较。
`*` Prompt Tuning 仅记录单一 `peak_gpu_memory_bytes`，不区分 allocated/reserved；优化器状态未记录。

## 4. 数据口径与数据效率

| 方法 | 运行口径 | 训练样本上限 | 验证样本上限 | 最大长度 | epochs | 有效 batch | 入选训练 | 入选验证 | 监督 token | token P50 | token P95 | 超长剔除 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 全参数微调 | pilot, 256 steps | 2,048 | 256 | 384 | 1.0 | 8 | 2,048 | 256 | 250,525 | 171 | 342 | 218 |
| LoRA pilot | pilot, 256 steps | 2,048 | 256 | 384 | 1.0 | 8 | 2,048 | 256 | 250,525 | 171 | 342 | 218 |
| QLoRA pilot | pilot, 256 steps | 2,048 | 256 | 384 | 1.0 | 8 | 2,048 | 256 | 250,525 | 171 | 342 | 218 |
| 原生 Houlsby Adapter | pilot, 256 steps | 2,048 | 256 | 384 | 1.0 | 8 | 2,048 | 256 | 250,525 | 171 | 342 | 218 |
| Prompt Tuning | full, 3 epochs | 41,984 | 4,665 | 2,028 (+20) | 3.0 | 32 | 41,957 | 3,422 | — | 182 | 485 | 27 |

四种 pilot 共用同一份 2,048/256 受控子集；Prompt Tuning 使用过滤后的全量样本，
长度列为文本 2,028 token 加 20 个虚拟 token（总长 2,048）。
Prompt Tuning 验证集先移除 1,239 条与训练集共享 Prompt 的样本，再剔除 4 条超长样本，
因此入选验证为 3,422 条。字段来自各 run 的 `tokenization_report.json` 与配置，而非重新统计原始数据。

## 5. 推理与评测结果（评测范围分列）

| 方法 | 评测口径 | 正确题数 | 准确率 | 解析失败 | 截断 | 格式命中 | 平均生成 token | 评测 s | 评测峰值 allocated | 推理结构 |
|---|---|---|---|---|---|---|---|---|---|---|
| 原始基座 | subset, 200 | 78 | 39.00% | 7 | 164 | 74 | 487.36 | 2142.4 | 2.07 GiB | 无额外分支 |
| 全参数微调 | subset, 200 | 108 | 54.00% | 2 | 2 | 191 | 116.30 | 499.3 | 2.07 GiB | 无额外分支 |
| LoRA pilot | subset, 200 | 110 | 55.00% | 0 | 5 | 195 | 115.58 | 955.7 | 2.11 GiB | 合并后为零；未合并时有旁路矩阵 |
| LoRA 合并部署 | subset, 200 | 111 | 55.50% | 0 | 4 | 194 | 113.55 | 438.5 | 2.07 GiB | 零额外分支 |
| 原生 Houlsby Adapter（另一权重谱系） | subset, 200 | 113 | 56.50% | 0 | 1 | 199 | 109.08 | 764.1 | 2.10 GiB | 串行模块，存在额外计算与内核调用 |
| QLoRA pilot | subset, 200 | 96 | 48.00% | 1 | 3 | 197 | 109.06 | 1241.6 | 1.15 GiB | 未合并时有 LoRA 旁路，基座为 4-bit |
| Prompt Tuning | full, 1,319 | 769 | 58.30% | 15 | 587 | 803 | — | — | — | 不增层，但增加 KV 计算 |

基础、FFT、LoRA 与 merged 指标来自 `math-pilot-eval-v1`；Adapter 与 QLoRA 来自各自独立评测 run；
Adapter 的训练行来自现存 `math-adapter-bf16-pilot-v1`（权重哈希 `5f5ae934…`），评测行却引用已不存在的 `math-adapter-houlsby-bf16-pilot-v1`（`11da7673…`）。二者配置与参数量相同，但没有同一权重或转换关系的证据；56.50% 不属于现存训练 Run，不能据此形成端到端效率结论。
QLoRA 指标来自分页优化器重训版 `math-qlora-paged-eval-v1`，旧 Adafactor 版不计入本表。
Prompt Tuning 为全量 1,319 题正式评测，其基座预测复用既有 LoRA 正式评测产物，避免重复生成。
Prompt Tuning 指标文件未记录 `runtime_seconds`、`mean_generated_tokens` 或评测峰值显存，
表中以 `—` 表示，不从日志反推。不同评测范围的准确率不能直接并列排名。

## 6. 阅读限制

1. 四种效率不能压缩成单一排名；参数效率最高的方案不一定训练或推理最快。
2. pilot 与全量正式 run 的样本数、长度预算和评测范围不同，表中差异包含口径差异。
3. 所有训练均为固定种子 42 的单次运行，配对差异不能替代多种子显著性检验。
4. Adapter 有串行模块，Prompt Tuning 不增层但占用上下文；均未实测端到端 decode 延迟。
5. LoRA 已合并并通过 llama.cpp 验证；Adapter GGUF 仅为主干，QLoRA 与 Prompt Tuning 未合并，部署产物不等价。
6. QLoRA 的分页优化器在该 1B pilot 上未体现可辨识的准确率或显存优势；不能据此推断更大规模模型的结论。
7. Prompt Tuning 全量评测仍有 44.50% 输出达到生成上限；数值答案匹配不能审计逐步推理。
8. 本报告是既有指标的重新组织，不包含任何新的训练或评测结果。

## 7. 数据来源

- `experiments/task_1/Adapter/summary/math-adapter-bf16-pilot-v1`
- `experiments/task_1/FFT/summary/math-fft-bf16-pilot-v1`
- `experiments/task_1/LoRA/summary/math-lora-bf16-pilot-v1`
- `experiments/task_1/Prompt_Tuning/summary/math-prompt-bf16-v2`
- `experiments/task_1/QLoRA/summary/math-qlora-paged-v1`
- `experiments/task_1/Evaluation/summary/math-adapter-houlsby-eval-v1/adapter_metrics.json`
- `experiments/task_1/Evaluation/summary/math-pilot-eval-v1/base_metrics.json`
- `experiments/task_1/Evaluation/summary/math-pilot-eval-v1/fft_metrics.json`
- `experiments/task_1/Evaluation/summary/math-pilot-eval-v1/lora_metrics.json`
- `experiments/task_1/Evaluation/summary/math-pilot-eval-v1/merged_metrics.json`
- `experiments/task_1/Evaluation/summary/math-qlora-paged-eval-v1/qlora_metrics.json`
- `experiments/task_1/Prompt_Tuning/test/math-prompt-bf16-v2/prompt_metrics.json`
