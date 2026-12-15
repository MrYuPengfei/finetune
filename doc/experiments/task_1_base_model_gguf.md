# data/model 两个原始模型的 GGUF 打包

## 1. 结论先行

`data/model/` 下的两个 MiniCPM5-1B 模型都已转为未量化 F16 GGUF：

| 源模型 | GGUF | SHA-256 | 大小 |
|---|---|---|---:|
| `data/model/MiniCPM5-1B`（官方未量化 BF16 基座） | `data/model/gguf/MiniCPM5-1B-F16.gguf` | `11bcb3a44ea1fafe798eb14d75e83f201198ccbd9c4313f47855d1445244d292` | 2,166,551,648 B |
| `data/model/MiniCPM5-1B-Q8_0-dequantized`（Q8_0 GGUF 反量化得到的 BF16 权重） | `data/model/gguf/MiniCPM5-1B-Q8_0-dequantized-F16.gguf` | `c30178ac58093af1d4e6b87dc7c7424abc556992c03cf08465d4792c4b1fb974` | 2,166,551,680 B |

两者均为 219 张量、`llama` 架构、F16 权重（49 个 1D norm 保持 F32），可由 `llama-cpp-python 0.3.38` 加载；分词、特殊 token 与架构元数据校验全部通过。转换与验证报告保存在 `data/model/gguf/`（该目录按 `.gitignore` 规则不入库）。

## 2. 两个源模型的区别

- `MiniCPM5-1B`：官方 post-trained 原始 BF16 权重，SHA-256 与 Hugging Face 官方 LFS 元数据一致，见 `data/model/MiniCPM5-1B/origin_verification.json`。
- `MiniCPM5-1B-Q8_0-dequantized`：由 `MiniCPM5-1B-Q8_0.gguf` 经 `experiments/task_1/scripts/convert_gguf.py` 全量反量化得到，目录内 `gguf_conversion.json` 记录了源 GGUF 与哈希。

两者不是同一组权重：逐张量比较 219 个张量中有 **170 个不同**，最大绝对差 **0.01355**（`model.layers.22.mlp.up_proj.weight`），即 Q8_0 量化引入的误差。反量化不能恢复原始 BF16 权重。

## 3. 转换器改动

[convert_to_gguf.py](../../experiments/task_1/scripts/convert_to_gguf.py) 原本无条件拒绝含 `gguf_conversion.json` 的目录。本次新增显式开关 `--allow-gguf-derived`：

- 不带该开关时行为不变，仍报 `Refusing to convert a GGUF-derived model`；
- 带该开关时允许转换，并把 `gguf_conversion.json` 原文写入报告的 `gguf_derived_source` 字段，同时追加“原始量化误差不可逆、该输出不是原量化 GGUF”的说明。

这样既避免了改名/移动元数据来绕过保护，又让第二次转换在报告里可审计。

## 4. 转换与回读

两条命令均使用同一个转换器，元数据与张量映射与 [task_1_lora_merge_gguf.md](task_1_lora_merge_gguf.md) 第 5 节一致：q/k 投影做 llama.cpp RoPE 置换（48 个张量），显式写入 `key/value_length=128`，内嵌 130,560 token、129,794 条 merge 与 chat template。

| 指标 | MiniCPM5-1B | MiniCPM5-1B-Q8_0-dequantized |
|---|---:|---:|
| 张量数 / 元素数 | 219 / 1,080,632,832 | 219 / 1,080,632,832 |
| F16 / F32 张量 | 170 / 49 | 170 / 49 |
| 源权重最大绝对值 | 6.65625 | 6.65625 |
| 转为 inf | 0 | 0 |
| 下溢为 0 | 1,578,609（0.146%） | 0 |
| 数值发生变化 | 1,805,276（0.167%） | 0 |
| 转换耗时 | 22.46 s | 23.34 s |

QLoRA / FFT / LoRA 的源权重是 BF16，因此会有约 0.167% 的极小值落入 F16 次正规区间或下溢。Q8_0 反量化后的权重恰好全部可被 F16 精确表示，所以第二个文件的 219 个张量在转换前后**逐位不变**。

transformers GGUF 读取端回读：

| 检查 | MiniCPM5-1B | Q8_0-dequantized |
|---|---:|---:|
| 张量名一致 | 219/219 | 219/219 |
| 逐位相等张量 | 49 | 219 |
| 最大绝对偏差 | 2.98e-08（`lm_head.weight`） | 0 |
| 6 组分词样例 | 完全一致 | 完全一致 |

## 5. llama.cpp 实测

环境：`llama-cpp-python 0.3.38`，CPU 后端，`n_gpu_layers=0`、`n_threads=8`、`n_ctx=2048`、`--max-new-tokens 128`。

| 检查 | MiniCPM5-1B | Q8_0-dequantized |
|---|---:|---:|
| 加载 | 成功，0.382 s | 成功，0.404 s |
| 架构元数据 | 24 层、16/2 头、key_length=128、rope base 5e6 | 同左 |
| 6 组分词 | 全部一致 | 全部一致 |
| 40 个 added/special token | 全部识别为单 token | 同左 |
| 算术题贪心生成（128 token） | 共同前缀 71，全文不一致 | 共同前缀 76，全文不一致 |
| GSM8K 样题贪心生成（128 token） | 共同前缀 75，全文不一致 | **共同前缀 128，全文一致** |

基座模型没有经过“按格式简短作答”的微调，128 token 内都会打满预算，并因 F16/CPU 与 BF16/GPU 的数值路径差异在约 70–76 token 后分叉；这与 [task_1_adapter_gguf.md](task_1_adapter_gguf.md) 第 6 节观察到的现象一致。加载、分词和短前缀一致性才是本次验证的有效结论，不能据此宣称两个后端在长生成上完全等价。

## 6. 复现命令

合并/转换使用装有 `gguf` 的 `python`，llama.cpp 验证使用装有 `llama-cpp-python` 的虚拟环境。

```powershell
# 1) 官方 BF16 基座 → F16 GGUF
python -u experiments/task_1/scripts/convert_to_gguf.py `
  --run-id MiniCPM5-1B `
  --model data/model/MiniCPM5-1B `
  --output data/model/gguf/MiniCPM5-1B-F16.gguf `
  --summary data/model/gguf/MiniCPM5-1B-gguf_report.json `
  --outtype f16

# 2) Q8_0 反量化模型 → F16 GGUF（必须显式允许 GGUF 衍生源）
python -u experiments/task_1/scripts/convert_to_gguf.py `
  --run-id MiniCPM5-1B-Q8_0-dequantized `
  --model data/model/MiniCPM5-1B-Q8_0-dequantized `
  --output data/model/gguf/MiniCPM5-1B-Q8_0-dequantized-F16.gguf `
  --summary data/model/gguf/MiniCPM5-1B-Q8_0-dequantized-gguf_report.json `
  --outtype f16 --allow-gguf-derived

# 3) llama.cpp 验证（只读）
D:/VMwareShareFolder/venv-pytorch/Scripts/python.exe -u experiments/task_1/scripts/verify_gguf_llamacpp.py `
  --run-id MiniCPM5-1B `
  --gguf data/model/gguf/MiniCPM5-1B-F16.gguf `
  --model data/model/MiniCPM5-1B `
  --summary data/model/gguf/MiniCPM5-1B-llamacpp_verify.json `
  --max-new-tokens 128 --threads 8

D:/VMwareShareFolder/venv-pytorch/Scripts/python.exe -u experiments/task_1/scripts/verify_gguf_llamacpp.py `
  --run-id MiniCPM5-1B-Q8_0-dequantized `
  --gguf data/model/gguf/MiniCPM5-1B-Q8_0-dequantized-F16.gguf `
  --model data/model/MiniCPM5-1B-Q8_0-dequantized `
  --summary data/model/gguf/MiniCPM5-1B-Q8_0-dequantized-llamacpp_verify.json `
  --max-new-tokens 128 --threads 8
```

`convert_to_gguf.py` 默认拒绝覆盖已有 GGUF 与报告，重跑需显式加 `--force`。

## 7. 局限

1. 两个产物都是**未量化 F16**，不是 Q8_0 / Q4_K_M；本机没有 `llama-quantize`，需要量化版本须另行生成。
2. 第二个 GGUF 源自已反量化的 Q8_0 权重，**不等于原来的 `MiniCPM5-1B-Q8_0.gguf`**（原文件已不在本机，且其量化格式不是本转换器输出目标）。
3. 两个基座均未重跑 GSM8K 准确率；本文只验证加载、分词与生成一致性。
4. llama.cpp 为 CPU-only 构建，未验证 GPU offload、`llama-cli`、Ollama 或 LM Studio。
5. 转换器改动只影响显式带 `--allow-gguf-derived` 的调用，既有 LoRA / QLoRA / FFT / Adapter 的打包流程与产物不受影响。
