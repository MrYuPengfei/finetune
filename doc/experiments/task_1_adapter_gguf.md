# MiniCPM5-1B 瓶颈 Adapter 的 GGUF 导出验证

## 1. 结论先行

本次生成的是 **Adapter checkpoint 的主干 GGUF**：

`experiments/task_1/Adapter/gguf/math-adapter-bf16-pilot-v1/math-adapter-bf16-pilot-v1-backbone-F16.gguf`

它可以在 llama.cpp 中加载，并通过分词、特殊 token、元数据和贪心生成一致性测试。但它**不包含完整 Adapter 的计算效果**：

- 训练后的 RMSNorm 权重保留在主干中；
- 192 个瓶颈 Adapter 投影张量被省略；
- GGUF/llama.cpp 的标准 `llama` 计算图没有非线性 forward hook，也没有 `adapter_attn` / `adapter_mlp` 算子；
- 因此该 GGUF 不应被当作 GSM8K 56.50% 历史评测结果的等效部署产物；该历史评测引用的 `11da7673…` 权重也与当前 `5f5ae934…` 训练权重不同，谱系限制见 [Adapter 实验文档](task_1_adapter_math.md) 第 7.1 节。

完整 Adapter 仍需通过 [bottleneck_adapter.py](../../experiments/task_1/scripts/bottleneck_adapter.py) 在 Transformers 中加载。若线上必须使用标准 GGUF，应改用可合并的 LoRA 路线，或为 llama.cpp 实现并验证自定义 Adapter 算子。

## 2. 为什么不能直接转换完整 Adapter

Houlsby 单个模块为：

\[
a(h)=h+W_{\mathrm{up}}\sigma(W_{\mathrm{down}}h+b_{\mathrm{down}})+b_{\mathrm{up}}
\]

它依赖每个 token 的隐藏状态和非线性激活，不能被折叠成某个线性层的权重增量。LoRA 的 \(\Delta W=(\alpha/r)BA\) 可以直接加到原矩阵上，因此有标准的合并 → GGUF 流程；瓶颈 Adapter 没有等价的权重合并公式。

`convert_to_gguf.py` 的 `gguf_name()` 只接受标准 Llama 张量名，遇到如下张量会明确报错：

- `model.layers.<i>.adapter_attn.down_proj.weight`
- `model.layers.<i>.adapter_attn.up_proj.weight`
- `model.layers.<i>.adapter_mlp.down_proj.weight`
- `model.layers.<i>.adapter_mlp.up_proj.weight`

即使把这些张量强行写入 GGUF，标准 llama.cpp 也不会执行对应 hook。因此本实验选择显式导出“主干模型”，并在文件名和报告中保留 `backbone` 标记。

## 3. 产物与格式

| 文件 | 说明 |
|---|---|
| `experiments/task_1/Adapter/checkpoint/math-adapter-bf16-pilot-v1/checkpoint-256/` | Trainer checkpoint，含完整主干 + 192 个 Adapter 张量 |
| `experiments/task_1/Adapter/merged/math-adapter-bf16-pilot-v1-backbone/` | 导出的标准 HF 主干模型，219 个张量 |
| `experiments/task_1/Adapter/gguf/math-adapter-bf16-pilot-v1/math-adapter-bf16-pilot-v1-backbone-F16.gguf` | 未量化 F16 GGUF |
| `experiments/task_1/Adapter/summary/math-adapter-bf16-pilot-v1/backbone_export_report.json` | 主干导出报告 |
| `experiments/task_1/Adapter/summary/math-adapter-bf16-pilot-v1/gguf_backbone_report.json` | GGUF 转换与回读报告 |
| `experiments/task_1/Adapter/summary/math-adapter-bf16-pilot-v1/llamacpp_verify_backbone.json` | llama.cpp 实测报告 |

GGUF 参数：

- 大小：2,166,551,680 字节
- SHA-256：`4a611e198c48f5554760beafa834947930e6307a0867049d00f692710e9d0499`
- 类型：未量化，F16 权重；1D norm 权重保持 F32
- 张量数：219
- 架构：`llama`
- 上下文长度：131,072
- hidden / intermediate：1,536 / 4,608
- 层数：24
- 注意力头 / KV 头：16 / 2
- key/value length：128
- RoPE base：5,000,000
- 词表：130,560

## 4. 导出过程

新增脚本 [export_adapter_backbone.py](../../experiments/task_1/scripts/export_adapter_backbone.py) 执行以下操作：

1. 从 `checkpoint-256` 加载标准主干；Transformers 会将 192 个 `adapter_*` 键报告为 `UNEXPECTED` 并忽略；
2. 确认导出模型中没有残留 `adapter_` 参数；
3. 将 `use_cache` 设为 `true` 并保存为 219 张量的 HF 模型；
4. 从**原始基座**而非 checkpoint 读取 tokenizer，避免把训练用的 generation-marker 模板写入推理模型；
5. 与基座逐张量比较并记录差异。

导出统计：

- checkpoint 张量：411
- 省略的 Adapter 张量：192
- 导出主干张量：219
- 导出模型中的 Adapter 张量：0
- 相对基座发生 BF16 可表示变化的张量：19
- 最大绝对变化：0.001708984375
- 变化张量全部是 RMSNorm 权重

理论上 49 个 RMSNorm 权重都参与训练；其中 19 个在 BF16 落盘后与初始值存在差异，其余变化小于 BF16 分辨率而未体现在权重文件中。

## 5. Transformers GGUF reader 回读

`convert_to_gguf.py` 使用 `transformers.GgufConfig(dequantize=True)` 回读 GGUF：

- 219/219 张量名一致
- 49 个张量逐位相等
- 最大绝对误差：`2.9802322387695312e-08`，出现在 `lm_head.weight`
- 130,560 个 token、129,794 条 merge 全部写入
- 6 组 tokenizer 样本与 Transformers 分词完全一致

源主干权重为 BF16；该最大误差来自极小 BF16 数值写入 F16 次正规区间或下溢，再由 GGUF reader 解量化后的表示差异。最大绝对误差远小于 BF16 在常用量级上的分辨率，但仅由回读误差不能推出“无结构性错误”；结构与实际加载还需结合张量映射和 llama.cpp 实测判断。

## 6. llama.cpp 实测

运行环境：

- `llama-cpp-python 0.3.38`
- CPU 后端：SSE3 / SSSE3 / AVX / AVX2 / F16C / FMA / OpenMP
- `n_gpu_layers=0`、`n_threads=8`、`n_ctx=2048`

结果：

| 检查项 | 结果 |
|---|---|
| GGUF 加载 | 成功，0.26 s |
| 架构元数据 | `llama`，24 层，16/2 头，head_dim 128 |
| 6 组普通文本分词 | 全部一致 |
| 40 个 added/special token | 全部映射为单个正确 token |
| arithmetic 贪心生成前缀 | 71/128 token 相同 |
| GSM8K 贪心生成前缀 | 75/128 token 相同 |
| 128 token 全文一致 | 否 |

提示词 token 数也完全一致（18/18 与 113/113）。生成在约 70–75 token 后出现分歧，属于 llama.cpp CPU 后端与 Transformers 在 BF16→F16、算子顺序和采样实现上的数值差异。本次测试只验证加载与一致性，**没有在 GGUF 上重新跑 GSM8K 准确率**。

## 7. 使用建议

1. 需要完整 Adapter 的数学能力：在 Transformers 中加载基座与 `adapter_model.safetensors`。
2. 需要标准 GGUF/llama.cpp：使用已合并的 LoRA 产物；当前 Adapter 主干 GGUF 仅保留主干和 RMSNorm 变化。
3. 需要把 Adapter 部署到 llama.cpp：必须先扩展计算图以支持自定义瓶颈模块，并重新验证算子语义、KV cache 与量化。
4. 不要混用 checkpoint 中的训练模板；GGUF 已嵌入原始基座 chat template。

## 8. 复现命令

```powershell
# 1) 从 checkpoint 导出标准主干模型
python experiments/task_1/scripts/export_adapter_backbone.py `
  --run-id math-adapter-bf16-pilot-v1 `
  --checkpoint experiments/task_1/Adapter/checkpoint/math-adapter-bf16-pilot-v1/checkpoint-256

# 2) 转换为未量化 F16 GGUF
python experiments/task_1/scripts/convert_to_gguf.py `
  --run-id math-adapter-bf16-pilot-v1-backbone `
  --model experiments/task_1/Adapter/merged/math-adapter-bf16-pilot-v1-backbone `
  --output experiments/task_1/Adapter/gguf/math-adapter-bf16-pilot-v1/math-adapter-bf16-pilot-v1-backbone-F16.gguf `
  --summary experiments/task_1/Adapter/summary/math-adapter-bf16-pilot-v1/gguf_backbone_report.json `
  --outtype f16

# 3) llama.cpp 实测（需要 llama-cpp-python）
python experiments/task_1/scripts/verify_gguf_llamacpp.py `
  --run-id math-adapter-bf16-pilot-v1-backbone `
  --gguf experiments/task_1/Adapter/gguf/math-adapter-bf16-pilot-v1/math-adapter-bf16-pilot-v1-backbone-F16.gguf `
  --model experiments/task_1/Adapter/merged/math-adapter-bf16-pilot-v1-backbone `
  --summary experiments/task_1/Adapter/summary/math-adapter-bf16-pilot-v1/llamacpp_verify_backbone.json `
  --max-new-tokens 128 --threads 8
```

脚本默认拒绝覆盖已有 GGUF、模型和报告；重跑请使用新 run id 或新输出路径。
