# QLoRA 与 FFT 的 GGUF 打包验证（pilot v1）

> **QLoRA 产物仅对应旧 Run `math-qlora-bf16-pilot-v1`（Adafactor，48.50%）。** 它不是当前分页优化器 Run `math-qlora-paged-v1`（48.00%）的部署产物；未使用新 adapter 重新合并、转换或评测 GGUF。

## 1. 结论先行

本次为旧 QLoRA pilot 与 FFT pilot 补上了未量化 GGUF 产物：

| 路线 | GGUF | SHA-256 | 大小 |
|---|---|---|---:|
| QLoRA（旧 Run，Adafactor） | `experiments/task_1/QLoRA/gguf/math-qlora-bf16-pilot-v1/math-qlora-bf16-pilot-v1-F16.gguf` | `854e9006ac9e5bf0f0a4023c6d0868fe0a8ea8ed73bf02287b87a4d81bf6b209` | 2,166,551,680 B |
| FFT | `experiments/task_1/FFT/gguf/math-fft-bf16-pilot-v1/math-fft-bf16-pilot-v1-F16.gguf` | `91055f2da5f6f26a219ec617b31e35d349aae4a7b289670d0b796cf85cf75699` | 2,166,551,680 B |

两者均为**未量化 F16**（2D 权重 F16、49 个 1D norm 权重 F32，`general.file_type=1`），219 个张量、`llama` 架构，可由 `llama-cpp-python 0.3.38` 直接加载，并通过分词、特殊 token、架构元数据与贪心生成对照。

整个过程只新增 `merged/`、`gguf/` 与 `summary/` 下的文件，没有改动基座、adapter、FFT 权重或既有评测结果；脚本默认拒绝覆盖已有产物。

## 2. 两条路线的处理方式

### 2.1 QLoRA：先合并，再转换

QLoRA 训练时基座是 bitsandbytes NF4 4-bit 权重，该量化格式不能直接写成未量化 GGUF。因此复用 [merge_lora.py](../../experiments/task_1/scripts/merge_lora.py)，把 `QLoRA/tuning/math-qlora-bf16-pilot-v1` 中的 LoRA adapter 合并到**原始未量化 BF16 基座** `data/model/MiniCPM5-1B`，得到独立全权重模型，再按与 LoRA 完全相同的流程转换。

需要特别注意：GGUF 表达的是「BF16 基座 + QLoRA adapter 的低秩增量」，**不包含 NF4 量化后的基座权重**。因此 [task_1_qlora_math.md](task_1_qlora_math.md) 中基于 4-bit 基座测得的 48.50% 不能自动视为该 GGUF 的准确率；本实验未在 GGUF 上重跑 GSM8K。

### 2.2 FFT：直接转换

FFT 的 `FFT/tuning/math-fft-bf16-pilot-v1` 本身就是完整 BF16 权重（219 个张量、`config.json` 无 `quantization_config`），因此直接交给 [convert_to_gguf.py](../../experiments/task_1/scripts/convert_to_gguf.py)，无需合并步骤。

## 3. 产物与报告

| 步骤 | 报告（本地生成） | 说明 |
|---|---|---|
| QLoRA 合并 | `experiments/task_1/QLoRA/summary/math-qlora-bf16-pilot-v1/merge_report.json` | 合并数值校验与产物哈希 |
| QLoRA GGUF | `experiments/task_1/QLoRA/summary/math-qlora-bf16-pilot-v1/gguf_report.json` | 转换统计、transformers 回读校验 |
| QLoRA llama.cpp | `experiments/task_1/QLoRA/summary/math-qlora-bf16-pilot-v1/llamacpp_verify.json` | 实际加载与生成对照 |
| FFT GGUF | `experiments/task_1/FFT/summary/math-fft-bf16-pilot-v1/gguf_report.json` | 同上 |
| FFT llama.cpp | `experiments/task_1/FFT/summary/math-fft-bf16-pilot-v1/llamacpp_verify.json` | 同上 |

按当前 `.gitignore`，`experiments/**/gguf/`、`experiments/**/merged/` 与 `experiments/**/*.json` 均被忽略；这些产物与报告保存在本地，可由第 7 节命令重新生成。

## 4. QLoRA 合并结果

- adapter 配置：`peft_type=LORA`、`r=16`、`lora_alpha=32`（缩放系数 \(\alpha/r=2.0\)）、dropout 0.05、目标模块 168 个（24 层 × 7 类投影）；`adapter_model.safetensors` 含 336 个张量、22,458,008 B。
- 合并：BF16 载入 CPU，`merge_and_unload()`，耗时 9.71 s；输出 6 个文件共 2,171,195,943 B，其中 `model.safetensors` 为 2,161,290,944 B（SHA-256 前 16 位 `1b1030d3621b2a5d`）。
- 数值校验：6 个抽样模块独立重算 \(W_{base} + (\alpha/r)BA\)（float32），最大偏差 **7.92e-04**；落盘权重与基座相比 **168/219 个张量发生变化**，最大绝对变化 1.862e-03。
- 168 个变化张量正好等于 LoRA 目标模块数，embedding、norm 与 `lm_head` 未变化，符合预期；重算偏差来自 BF16 合并舍入。

合并目录中的 `config.json` 由 Transformers 5.22 重新写出（`rope_theta` → `rope_parameters.rope_theta`、`torch_dtype` → `dtype`），与基座字段名不同，但 GGUF 只读取转换脚本解析出的元数据，不受影响。

## 5. GGUF 转换与回读

两条路线共用同一个转换器，元数据与张量映射与 [task_1_lora_merge_gguf.md](task_1_lora_merge_gguf.md) 第 5 节完全一致：显式写入 `attention.key_length/value_length=128`，q/k 投影做 llama.cpp RoPE 置换（48 个张量），1D 张量保持 F32，内嵌 130,560 token、129,794 条 merge 与 chat template。

| 指标 | QLoRA | FFT |
|---|---:|---:|
| 张量数 / 元素数 | 219 / 1,080,632,832 | 219 / 1,080,632,832 |
| F16 / F32 张量 | 170 / 49 | 170 / 49 |
| 源权重最大绝对值 | 6.65625 | 6.65625 |
| 转为 inf | 0 | 0 |
| 下溢为 0 | 1,578,596（0.146%） | 1,578,582（0.146%） |
| 数值发生变化 | 1,805,751（0.167%） | 1,806,314（0.167%） |
| 输出大小 | 2,166,551,680 B | 2,166,551,680 B |
| 转换耗时 | 20.97 s | 22.91 s |

transformers GGUF 读取端回读：

- 219/219 张量名一致，其中 49 个（F32 norm）逐位相等；
- 最大绝对偏差均为 **2.98e-08**（`lm_head.weight`），来自 F16 下溢，属预期；
- 6 组分词样例 token id 完全一致，`add_bos_token=true` 的行为与原分词器一致。

## 6. llama.cpp 实测

环境：`llama-cpp-python 0.3.38`，本机源码编译的 CPU 后端（SSE3 / SSSE3 / AVX / AVX2 / F16C / FMA / LLAMAFILE / OPENMP / REPACK），`n_gpu_layers=0`、`n_threads=8`、`n_ctx=2048`、`--max-new-tokens 128`。

| 检查 | QLoRA | FFT |
|---|---:|---:|
| 加载耗时 | 0.395 s | 0.504 s |
| 架构元数据 | 24 层、16/2 头、key_length=128、rope base 5e6 | 同左 |
| 6 组分词 | 全部一致 | 全部一致 |
| 40 个 added/special token | 全部识别为单 token，id 一致 | 同左 |
| 算术题贪心生成 | 文本一致（`2`） | 文本一致（`2`） |
| GSM8K 样题贪心生成 | prompt token 一致；前 62/63 token 一致；**文本完全一致**，答案 \(\boxed{72}\) | prompt token 一致；前 95/96 token 一致；**文本完全一致**，答案 \(\boxed{72}\) |

前后端的生成长度相差 1 个 token（llama.cpp 少 1 个，通常是末尾标点或 EOS 处理差异），但解码后的文本一致。FFT 样题保留了训练后的问句式 CoT 风格，QLoRA 样题则是普通分步风格，均与各自 Transformers 输出一致。

## 7. 复现命令

在项目根目录运行。合并与转换使用已安装 `gguf` 的 `python`；llama.cpp 验证需使用装有 `llama-cpp-python` 的虚拟环境。

```powershell
# 1) QLoRA adapter → 独立 BF16 全权重模型
python -u experiments/task_1/scripts/merge_lora.py `
  --run-id math-qlora-bf16-pilot-v1 `
  --adapter experiments/task_1/QLoRA/tuning/math-qlora-bf16-pilot-v1 `
  --output experiments/task_1/QLoRA/merged/math-qlora-bf16-pilot-v1 `
  --summary experiments/task_1/QLoRA/summary/math-qlora-bf16-pilot-v1/merge_report.json

# 2) QLoRA 合并模型 → 未量化 F16 GGUF
python -u experiments/task_1/scripts/convert_to_gguf.py `
  --run-id math-qlora-bf16-pilot-v1 `
  --model experiments/task_1/QLoRA/merged/math-qlora-bf16-pilot-v1 `
  --output experiments/task_1/QLoRA/gguf/math-qlora-bf16-pilot-v1/math-qlora-bf16-pilot-v1-F16.gguf `
  --summary experiments/task_1/QLoRA/summary/math-qlora-bf16-pilot-v1/gguf_report.json `
  --outtype f16

# 3) FFT 全权重 → 未量化 F16 GGUF
python -u experiments/task_1/scripts/convert_to_gguf.py `
  --run-id math-fft-bf16-pilot-v1 `
  --model experiments/task_1/FFT/tuning/math-fft-bf16-pilot-v1 `
  --output experiments/task_1/FFT/gguf/math-fft-bf16-pilot-v1/math-fft-bf16-pilot-v1-F16.gguf `
  --summary experiments/task_1/FFT/summary/math-fft-bf16-pilot-v1/gguf_report.json `
  --outtype f16

# 4) llama.cpp 验证（两个 GGUF，只读）
D:/VMwareShareFolder/venv-pytorch/Scripts/python.exe -u experiments/task_1/scripts/verify_gguf_llamacpp.py `
  --run-id math-qlora-bf16-pilot-v1 `
  --gguf experiments/task_1/QLoRA/gguf/math-qlora-bf16-pilot-v1/math-qlora-bf16-pilot-v1-F16.gguf `
  --model experiments/task_1/QLoRA/merged/math-qlora-bf16-pilot-v1 `
  --summary experiments/task_1/QLoRA/summary/math-qlora-bf16-pilot-v1/llamacpp_verify.json `
  --max-new-tokens 128 --threads 8

D:/VMwareShareFolder/venv-pytorch/Scripts/python.exe -u experiments/task_1/scripts/verify_gguf_llamacpp.py `
  --run-id math-fft-bf16-pilot-v1 `
  --gguf experiments/task_1/FFT/gguf/math-fft-bf16-pilot-v1/math-fft-bf16-pilot-v1-F16.gguf `
  --model experiments/task_1/FFT/tuning/math-fft-bf16-pilot-v1 `
  --summary experiments/task_1/FFT/summary/math-fft-bf16-pilot-v1/llamacpp_verify.json `
  --max-new-tokens 128 --threads 8
```

依赖：`gguf 0.19.0`、`llama-cpp-python 0.3.38`（本机源码编译，官方预编译 CPU wheel 在该 CPU 上非法指令，详见 [task_1_lora_merge_gguf.md](task_1_lora_merge_gguf.md) 6.2 节），其余为既有环境。`convert_to_gguf.py` 默认拒绝覆盖，重跑需显式加 `--force`。

## 8. 局限

1. QLoRA GGUF 是由 BF16 基座 + adapter 合并得到，**与训练/评测时的 NF4 4-bit 基座不等价**；48.50% 的既有结果不能直接套用到该文件。
2. 两个 GGUF 都未在 GSM8K 前 200 题上重跑准确率，本文只验证加载、分词与短生成一致性。
3. 128 token 内的贪心生成与 Transformers 一致；更长文本仍可能因 F16/CPU 与 BF16/GPU 的数值路径不同而分叉。
4. 本机 llama.cpp 为 CPU-only 构建，未验证 GPU offload、`llama-cli`、Ollama 或 LM Studio。
5. 未做量化；需要 Q8_0 / Q4_K_M 时应另用 llama.cpp 的 `llama-quantize`，本仓库不提供。

## 9. 与既有实验的关系

- [task_1_qlora_math.md](task_1_qlora_math.md) 与 [task_1_fft_math.md](task_1_fft_math.md) 的训练、评测结论不变；adapter、基座、FFT 权重与评测文件均未被修改。
- 打包流程与 [task_1_lora_merge_gguf.md](task_1_lora_merge_gguf.md)、[task_1_adapter_gguf.md](task_1_adapter_gguf.md) 使用同一组脚本，只是输入输出路径不同。
- `data/model/` 下两个未微调的原始模型也已打包，见 [task_1_base_model_gguf.md](task_1_base_model_gguf.md)。
