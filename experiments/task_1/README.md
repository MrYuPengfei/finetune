# task_1 实验目录：MiniCPM5-1B 数学解题微调

本目录保存「同一基座、同一数据、同一评测口径」下不同参数更新方式的对照实验。
目录布局区分可版本化源文件与本地实验产物；实际 Git 边界以第 2 节为准。当前 `experiments/**/*.json` 同时忽略配置和 summary，因此完整复现还依赖本地配置文件。

## 1. 目录布局

```text
experiments/task_1/
├── README.md                     # 本文件（入库）
├── configs/                      # 训练配置（本地 JSON，当前被忽略）
│   ├── fft_math_pilot.json
│   ├── lora_math_pilot.json
│   ├── adapter_math_pilot.json
│   └── qlora_math_pilot.json
├── scripts/                      # 训练与评测脚本（入库）
│   ├── train_sft.py              # FFT / LoRA 统一训练入口
│   ├── train_adapter_sft.py      # 原生瓶颈 Adapter 训练入口
│   ├── bottleneck_adapter.py     # PyTorch/Transformers 原生 Adapter 实现
│   ├── train_qlora.py            # bitsandbytes 4-bit QLoRA 训练入口
│   ├── evaluate_gsm8k.py         # base / FFT / LoRA / QLoRA / merged / adapter 统一 GSM8K 评测
│   ├── report_peft_efficiency.py # 只读汇总四类 PEFT 效率，生成统一报告
│   ├── merge_lora.py             # LoRA adapter 合并为独立全权重模型
│   ├── convert_to_gguf.py        # HF 模型 → 未量化（F16/F32）GGUF；GGUF 衍生源需 --allow-gguf-derived
│   ├── verify_gguf_llamacpp.py   # 用 llama.cpp 加载 GGUF 并与 transformers 对照
│   ├── train_lora.py             # 早期 LoRA 正式实验脚本（3 epoch 全量）
│   ├── train_prompt_tuning.py    # 早期 Prompt Tuning 实验脚本
│   ├── evaluate_math.py          # 早期评测脚本（仅 base / LoRA / Prompt）
│   ├── simple_train_lora.py      # 早期简化版 LoRA 脚本
│   └── convert_gguf.py           # 早期 GGUF → BF16 反量化脚本（已停用）
├── FFT/
│   ├── summary/<run-id>/*.json   # 配置、数据清单、训练指标（本地生成，默认忽略）
│   ├── checkpoint/<run-id>/      # 训练中间 checkpoint（忽略）
│   ├── tuning/<run-id>/          # 全参数微调权重（忽略）
│   ├── gguf/<run-id>/*.gguf      # 未量化 GGUF（忽略）
│   ├── log/<run-id>/             # 训练日志（忽略）
│   └── test/<run-id>/            # 预留（忽略）
├── LoRA/                         # 结构同 FFT，另有 merged/ 与 gguf/
│   ├── merged/<run-id>/          # adapter 合并后的全权重模型（忽略）
│   └── gguf/<run-id>/*.gguf      # 未量化 GGUF（忽略）
├── Prompt_Tuning/                # 结构同 FFT
├── Adapter/                      # 结构同 FFT；tuning/<run-id>/ 保存瓶颈模块权重
├── QLoRA/                        # 结构同 FFT；另有 merged/ 与 gguf/
│   ├── tuning/<run-id>/          # PEFT adapter（忽略）
│   ├── merged/<run-id>/          # adapter 合并后的全权重模型（忽略）
│   └── gguf/<run-id>/*.gguf      # 未量化 GGUF（忽略）
└── Evaluation/
    ├── summary/<run-id>/*.json   # 评测指标与配对比较（本地生成，默认忽略）
    └── test/<run-id>/            # 逐题预测与评测日志（忽略）
```

## 2. Git 边界

`.gitignore` 第 11、12 节控制本目录：

| 类别 | 是否入库 | 规则 |
|---|---|---|
| `scripts/*.py`、`README.md` | 是 | 无忽略规则 |
| `configs/*.json` | 否（当前规则） | 同样匹配 `experiments/**/*.json`；配置仅保存在本地 |
| `<Method>/summary/<run-id>/*.json`、`Evaluation/summary/<run-id>/*.json` | 否（默认） | `experiments/**/*.json`；如需版本化，须另行调整规则或显式管理 |
| `checkpoint/`、`tuning/`、`merged/`、`gguf/`、`log/`、`test/` 下全部文件 | 否 | `experiments/**/checkpoint/` 等目录级忽略 |
| `*.log`、`*.jsonl` | 否 | `experiments/**/*.log`、`experiments/**/*.jsonl` |
| `*.safetensors`、`*.pt`、`*.bin`、`*.pth`、`*.gguf` | 否 | 全局权重规则 |

结论：默认入库的是脚本和文档；`configs/*.json` 与实验 summary JSON 虽是小体积文本，但当前都被 `experiments/**/*.json` 忽略，仅保留在本地。权重、检查点、原始日志与逐题预测可由相应流程重新生成，不入库。不要把“本地已生成”表述为“已提交到 Git”。

## 3. 统一训练入口

`scripts/train_sft.py` 通过 `--config` 读取 JSON 配置，并支持重复 `--override KEY=JSON_VALUE`：

```powershell
# 正式 pilot
python experiments/task_1/scripts/train_sft.py --config experiments/task_1/configs/fft_math_pilot.json
python experiments/task_1/scripts/train_sft.py --config experiments/task_1/configs/lora_math_pilot.json
python experiments/task_1/scripts/train_adapter_sft.py --config experiments/task_1/configs/adapter_math_pilot.json
python experiments/task_1/scripts/train_qlora.py --config experiments/task_1/configs/qlora_math_pilot.json

# 冒烟（2 个 optimizer step，验证显存、保存与重载）
python experiments/task_1/scripts/train_sft.py --config experiments/task_1/configs/fft_math_pilot.json `
  --override run_id=smoke-fft-bf16-v1 --override train_samples=16 --override valid_samples=8 --override max_steps=2
```

上述三个统一训练入口固定以下行为：

- 用 `Path(__file__).resolve().parents[3]` 定位项目根，所有路径均为项目相对路径；
- 拒绝已存在内容的 run 目录，避免覆盖历史产物；
- 训练模板为带 `{% generation %}` 标记的 MiniCPM5 训练模板，仅计算 assistant 段 loss，**不写回分词器**，推理仍使用原始模板；
- 运行结束写 `summary/<run-id>/{status,data_manifest,tokenization_report,train_metrics}.json`，失败时 `status.json` 记录 `state=failed` 与异常信息。

### 3.1 中间 checkpoint（可选）

默认 `save_strategy="no"`，只保存最终模型到 `tuning/<run-id>/`。需要中途 checkpoint 时用 `--override` 打开：

```powershell
# 每 32 步保存一次，最多保留 3 个
python experiments/task_1/scripts/train_sft.py --config experiments/task_1/configs/lora_math_pilot.json `
  --override save_strategy=steps --override save_steps=32 --override save_total_limit=3
```

| 配置键 | 取值 | 说明 |
|---|---|---|
| `save_strategy` | `no`（默认）/ `steps` / `epoch` | `steps` 时必须同时给正数 `save_steps` |
| `save_steps` | 正整数 | 仅在 `steps` 策略下生效 |
| `save_total_limit` | 正整数或 `null` | 保留的 checkpoint 数量上限，`null` 表示不限制 |

checkpoint 写入 `checkpoint/<run-id>/checkpoint-<step>/`（该目录已被 Git 忽略）。体积参考：LoRA 每个约 22 MB，FFT 每个约 2.2 GB（完整权重 + 优化器状态），因此 FFT 建议配合 `save_total_limit` 控制磁盘占用。


## 4. 统一评测入口

`scripts/evaluate_gsm8k.py` 支持 `--method base|fft|lora|qlora|merged|adapter`，Prompt、贪心解码、生成预算与答案抽取规则与早期 `evaluate_math.py` 完全一致，因此结果可与既有全量 LoRA 实验对比。

```powershell
python experiments/task_1/scripts/evaluate_gsm8k.py --run-id <eval-run-id> --method base
python experiments/task_1/scripts/evaluate_gsm8k.py --run-id <eval-run-id> --method fft `
  --tuned-model experiments/task_1/FFT/tuning/<run-id>
python experiments/task_1/scripts/evaluate_gsm8k.py --run-id <eval-run-id> --method lora `
  --adapter experiments/task_1/LoRA/tuning/<run-id>
python experiments/task_1/scripts/evaluate_gsm8k.py --run-id <eval-run-id> --method qlora `
  --adapter experiments/task_1/QLoRA/tuning/<run-id>
python experiments/task_1/scripts/evaluate_gsm8k.py --run-id <eval-run-id> --method merged `
  --tuned-model experiments/task_1/LoRA/merged/<run-id>
python experiments/task_1/scripts/evaluate_gsm8k.py --run-id <eval-run-id> --method adapter `
  --adapter experiments/task_1/Adapter/tuning/<run-id>
```

- 逐题预测与日志写入 `Evaluation/test/<run-id>/`（忽略）；同一 label 的预测已存在时默认拒绝覆盖，只有显式传入 `--overwrite` 才会替换；复现时仍建议使用全新评测 run ID；
- 指标写入 `Evaluation/summary/<run-id>/<label>_metrics.json`；
- 当同一 `<run-id>` 下同时存在 base 与任一微调预测时，额外生成 `comparison.json`（按 `sample_id` 配对，校验题干一致）；
- `fft` 与 `merged` 评测会抽检若干张量与基座逐张量比较，证明权重确实发生变化；`lora` / `qlora` 评测会校验 `peft_type`、秩、张量有限性与非零值（QLoRA 额外记录 4-bit NF4、double quant、BF16 compute 重载信息）；`adapter` 评测会校验原生 `bottleneck-adapter-pytorch-v1` 配置、241 个张量的有限性、上投影非零，并真实注入模块后检查参数统计与 KV cache 生成。

跨方法汇总请运行 `scripts/report_peft_efficiency.py`。它只读既有 `summary/*.json`，按参数效率、训练效率、数据效率、推理效率四类口径生成 [PEFT 四类效率统一报告](../../doc/experiments/task_1_peft_efficiency.md)，不重新训练、不重新评测、不修改任何 run 产物。

```powershell
python experiments/task_1/scripts/report_peft_efficiency.py
```

## 5. LoRA / QLoRA 合并与 FFT 的 GGUF 打包

脚本默认**只写入新目录**、拒绝覆盖已有产物，因此不会改动任何训练结果（`convert_to_gguf.py` 需显式 `--force` 才会覆盖）。

```powershell
# 1) adapter → 独立全权重模型
python experiments/task_1/scripts/merge_lora.py --run-id math-lora-bf16-pilot-v1

# 2) 合并模型 → 未量化 GGUF（默认 F16）
python experiments/task_1/scripts/convert_to_gguf.py --run-id math-lora-bf16-pilot-v1 --outtype f16

# 3) 用 llama.cpp 加载该 GGUF 并与 transformers 对照（只读）
python experiments/task_1/scripts/verify_gguf_llamacpp.py --run-id math-lora-bf16-pilot-v1 --threads 8
```

| 脚本 | 输出 | 报告 |
|---|---|---|
| `merge_lora.py` | `LoRA/merged/<run-id>/` | `LoRA/summary/<run-id>/merge_report.json` |
| `convert_to_gguf.py` | `LoRA/gguf/<run-id>/<run-id>-F16.gguf` | `LoRA/summary/<run-id>/gguf_report.json` |
| `verify_gguf_llamacpp.py` | 无（只读） | `LoRA/summary/<run-id>/llamacpp_verify.json` |

- `merge_lora.py` 会在 CPU 上以 BF16 合并，并独立重算 \(W_{base} + (\alpha/r)\,BA\) 校验合并结果，再把落盘权重与基座逐张量比较；
- `convert_to_gguf.py` 写入 llama.cpp 张量名、对 q/k 投影做 RoPE 置换、显式写入 `attention.key_length` / `value_length`、1D 张量保持 F32、内嵌分词器与 chat template，**不做任何量化**（`--outtype f16|f32`），最后用 transformers 的 GGUF 读取端回读校验权重与分词器；
- `verify_gguf_llamacpp.py` 用 `llama-cpp-python` 实际加载 GGUF，比对架构元数据、分词结果、added token 与贪心生成，并对照 transformers 的输出。依赖 `llama-cpp-python`（本机为源码编译，官方预编译 CPU wheel 在该 CPU 上非法指令，详见实验文档 6.2 节）。

QLoRA 与 FFT 使用同一组脚本，只需显式指定输入输出路径：QLoRA 先把 `QLoRA/tuning/<run-id>` 合并到 BF16 基座，再转换；FFT 直接转换 `FFT/tuning/<run-id>`。

```powershell
# QLoRA：adapter → 合并模型 → GGUF
python experiments/task_1/scripts/merge_lora.py --run-id math-qlora-bf16-pilot-v1 `
  --adapter experiments/task_1/QLoRA/tuning/math-qlora-bf16-pilot-v1 `
  --output experiments/task_1/QLoRA/merged/math-qlora-bf16-pilot-v1 `
  --summary experiments/task_1/QLoRA/summary/math-qlora-bf16-pilot-v1/merge_report.json
python experiments/task_1/scripts/convert_to_gguf.py --run-id math-qlora-bf16-pilot-v1 `
  --model experiments/task_1/QLoRA/merged/math-qlora-bf16-pilot-v1 `
  --output experiments/task_1/QLoRA/gguf/math-qlora-bf16-pilot-v1/math-qlora-bf16-pilot-v1-F16.gguf `
  --summary experiments/task_1/QLoRA/summary/math-qlora-bf16-pilot-v1/gguf_report.json

# FFT：全权重 → GGUF
python experiments/task_1/scripts/convert_to_gguf.py --run-id math-fft-bf16-pilot-v1 `
  --model experiments/task_1/FFT/tuning/math-fft-bf16-pilot-v1 `
  --output experiments/task_1/FFT/gguf/math-fft-bf16-pilot-v1/math-fft-bf16-pilot-v1-F16.gguf `
  --summary experiments/task_1/FFT/summary/math-fft-bf16-pilot-v1/gguf_report.json
```

llama.cpp 验证同样需传入 `--gguf` / `--model` / `--summary` 显式路径（完整命令见 [QLoRA 与 FFT 的 GGUF 打包验证](../../doc/experiments/task_1_qlora_fft_gguf.md)）。

`data/model/` 下两个原始模型也已打包到 `data/model/gguf/`，其中 Q8_0 反量化模型必须显式加 `--allow-gguf-derived`；详见 [data/model 两个原始模型的 GGUF 打包](../../doc/experiments/task_1_base_model_gguf.md)。

## 6. 命名约定

- 训练 run：`math-<method>-bf16-<tag>-v<N>`，例如 `math-fft-bf16-pilot-v1`；
- 冒烟 run：`smoke-<method>-bf16-v<N>`；
- 评测 run：与被评测的训练 run 同名，或使用 `math-<tag>-eval-v<N>`；
- 训练与统一评测入口的 `run_id` 只允许字母、数字、点、下划线与连字符（`[A-Za-z0-9._-]+`）；后处理脚本仍应沿用这一命名约束。

## 7. 实验文档

- FFT：[doc/experiments/task_1_fft_math.md](../../doc/experiments/task_1_fft_math.md)
- LoRA：[doc/experiments/task_1_lora_math.md](../../doc/experiments/task_1_lora_math.md)
- QLoRA：[doc/experiments/task_1_qlora_math.md](../../doc/experiments/task_1_qlora_math.md)
- 瓶颈 Adapter：[doc/experiments/task_1_adapter_math.md](../../doc/experiments/task_1_adapter_math.md)
- 瓶颈 Adapter GGUF 导出：[doc/experiments/task_1_adapter_gguf.md](../../doc/experiments/task_1_adapter_gguf.md)
- LoRA 合并与 GGUF：[doc/experiments/task_1_lora_merge_gguf.md](../../doc/experiments/task_1_lora_merge_gguf.md)
- QLoRA 与 FFT 的 GGUF 打包：[doc/experiments/task_1_qlora_fft_gguf.md](../../doc/experiments/task_1_qlora_fft_gguf.md)
- data/model 两个原始模型的 GGUF 打包：[doc/experiments/task_1_base_model_gguf.md](../../doc/experiments/task_1_base_model_gguf.md)
- Prompt Tuning：[doc/experiments/task_1_prompt_math.md](../../doc/experiments/task_1_prompt_math.md)
- PEFT 四类效率统一报告：[doc/experiments/task_1_peft_efficiency.md](../../doc/experiments/task_1_peft_efficiency.md)
