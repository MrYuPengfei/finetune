# LoRA 合并与未量化 GGUF 打包（math-lora-bf16-pilot-v1）

## 1. 目标与范围

本文记录两步后处理：

1. 把 pilot LoRA adapter `math-lora-bf16-pilot-v1` 合并为**独立全权重模型**并保留；
2. 把该合并模型打包为**未量化（F16）GGUF**。

约束：脚本默认只写入新目录、拒绝覆盖已有产物（`convert_to_gguf.py` 需显式 `--force` 才会覆盖），**不改动任何既有训练产物**（adapter、基座权重、FFT 权重、既有评测结果均未被触碰）。本文只覆盖 pilot adapter；全量 adapter `math-lora-bf16-v1` 可用完全相同的命令处理。

## 2. 产物与脚本

| 步骤 | 脚本 | 输出（不入库） | 本地报告（默认忽略） |
|---|---|---|---|
| 合并 | [merge_lora.py](../../experiments/task_1/scripts/merge_lora.py) | `experiments/task_1/LoRA/merged/math-lora-bf16-pilot-v1/` | [merge_report.json](../../experiments/task_1/LoRA/summary/math-lora-bf16-pilot-v1/merge_report.json) |
| GGUF | [convert_to_gguf.py](../../experiments/task_1/scripts/convert_to_gguf.py) | `experiments/task_1/LoRA/gguf/math-lora-bf16-pilot-v1/math-lora-bf16-pilot-v1-F16.gguf` | [gguf_report.json](../../experiments/task_1/LoRA/summary/math-lora-bf16-pilot-v1/gguf_report.json) |
| llama.cpp 验证 | [verify_gguf_llamacpp.py](../../experiments/task_1/scripts/verify_gguf_llamacpp.py) | 无（只读） | [llamacpp_verify.json](../../experiments/task_1/LoRA/summary/math-lora-bf16-pilot-v1/llamacpp_verify.json) |
| 合并后评测 | [evaluate_gsm8k.py](../../experiments/task_1/scripts/evaluate_gsm8k.py) `--method merged` | `experiments/task_1/Evaluation/test/math-pilot-eval-v1/merged_predictions.jsonl` | [Evaluation/summary/math-pilot-eval-v1](../../experiments/task_1/Evaluation/summary/math-pilot-eval-v1) |

## 3. 合并

### 3.1 方法

- 基座 `data/model/MiniCPM5-1B`（原始未量化 BF16）以 BF16 载入 **CPU**，`PeftModel.merge_and_unload()` 就地合并；
- adapter 参数：r=16、alpha=32、缩放系数 \(\alpha/r = 2.0\)，目标模块 168 个（24 层 × 7）；
- 合并后保存完整权重 + 原始分词器 + chat template；
- 合并耗时 8.13 秒，产物 6 个文件共 2,171,195,943 字节。

### 3.2 数值校验

| 检查 | 结果 |
|---|---|
| 独立重算 \(W_{base} + (\alpha/r)\,BA\)（float32）对比合并权重 | 6 个抽样模块，最大偏差 **6.10e-04** |
| 落盘权重 vs 基座逐张量比较 | **168 / 219 个张量发生变化**，51 个未变 |
| 相对基座的最大绝对变化 | **1.953e-03** |
| 参数总量 / dtype | 1,080,632,832，全部 `torch.bfloat16`，全部有限 |

- 168 个变化张量恰好等于 LoRA 目标模块数（24 层 × 7）；未变化的 51 个是 embedding、各层 norm 与 `lm_head`，符合 adapter 只作用于 7 类投影层的预期。
- 6.10e-04 的重算偏差来自 BF16 合并舍入（BF16 在该量级的相对精度约 0.4%），不是合并错误。

### 3.3 产物

`merged/math-lora-bf16-pilot-v1/`：

| 文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `model.safetensors` | 2,161,290,944 | `7ac68103591f8b7a` |
| `tokenizer.json` | 9,894,271 | `3e065a558a034185` |
| `chat_template.jinja` | 9,241 | `d8db3ff45c4c68a0` |
| `config.json` | 784 | `882f6fd766000509` |
| `tokenizer_config.json` | 476 | `72800edb53d48e43` |
| `generation_config.json` | 227 | `d757a0c2ba3ddda8` |

需要注意：合并目录中的 `config.json` 由 Transformers 5.22 重新写出，字段名与基座不同（`rope_theta` → `rope_parameters.rope_theta`，`torch_dtype` → `dtype`）。这对 llama.cpp 无影响（它只读 GGUF 元数据），但用旧版工具直接读取该目录时需留意。

## 4. 合并后的推理实测

### 4.1 口径

与 [task_1_fft_math.md](task_1_fft_math.md) 第 8 节完全一致：GSM8K 前 200 题、相同 Prompt、贪心解码、`max_new_tokens=512`、相同答案抽取规则，run id 同为 `math-pilot-eval-v1`，因此四路结果可直接配对比较。

### 4.2 结果

| 指标 | 基座 | LoRA（未合并） | **合并后** | FFT |
|---|---:|---:|---:|---:|
| 正确题数 | 78 | 110 | **111** | 108 |
| 准确率 | 39.00% | 55.00% | **55.50%** | 54.00% |
| 无法解析 | 7 | 0 | **0** | 2 |
| 生成截断 | 164 | 5 | **4** | 2 |
| 答案标记命中 | 74 | 195 | **194** | 191 |
| 平均生成 token | 487.36 | 115.58 | **113.55** | 116.30 |
| 评测耗时 | 2,142.36 s | 955.69 s | **438.49 s** | 499.29 s |
| 每题耗时 | 10.71 s | 4.78 s | **2.19 s** | 2.50 s |

**合并确实消除了 adapter 的推理开销**：在平均生成 token 几乎相同（113.55 vs 115.58）的前提下，合并后每题 2.19 秒，未合并 adapter 为 4.78 秒，约 **2.2 倍**差距；合并后的速度与全参数权重（2.50 秒/题）处于同一水平。

### 4.3 合并 vs 未合并 adapter 的配对

| 类别 | 题数 |
|---|---:|
| 两者都正确 | 104 |
| 仅合并后正确 | 7 |
| 仅未合并正确 | 6 |
| 两者都错误 | 83 |

- 净差 1 题（111 vs 110），13 个不一致样本中 7 : 6，无法区分优劣。
- 200 题中有 **93 条回答文本不同、107 条完全相同**。评测使用贪心解码，不涉及随机逐 token 采样；BF16 合并舍入产生的数值扰动会改变后续 token 的 logit 排序，从而使贪心路径分叉。93 条差异包含句末标点、空格等文本变化，不能仅据此判断质量变化方向。
- 相对基座的配对变化：基座错→合并后对 46 题，基座对→合并后错 13 题，净增 33 题（+16.50 pp）。

因此，本次实测支持“合并消除了 adapter 的额外推理开销，且未观察到稳定的准确率差异”，但不证明两条路径**严格推理等价**：93/200 条原始回答不同，准确率仅相差 1 题，精确 McNemar 双侧检验 \(p=1.0\)。合并后每题耗时约为未合并路径的 1/2.2，代价是必须保存一份 2.17 GB 的完整权重。

## 5. GGUF 打包

### 5.1 为什么使用自写转换器

- 本机没有 llama.cpp 的可执行文件（`llama-cli` / `llama-quantize` 均不存在）；
- GitHub 不可达（`raw.githubusercontent.com` TLS 握手失败），无法获取官方 `convert_hf_to_gguf.py`；
- PyPI 镜像可用，因此安装了 `gguf 0.19.0`，用其 `GGUFWriter` 按 llama.cpp 规范自行写出文件；
- 校验手段是 transformers 的 GGUF 读取端（`GgufConfig(dequantize=True)` 与 `integrations/gguf` 分词器重建）；
- 事后已用真实的 llama.cpp（`llama-cpp-python 0.3.38`）加载并推理该文件，见 5.6 节。自写转换器在 llama.cpp 实测中暴露并修复了两处问题（见 5.5 节）。

### 5.2 写入内容

架构元数据：

| GGUF 键 | 值 |
|---|---|
| `general.architecture` | `llama` |
| `llama.context_length` | 131,072 |
| `llama.embedding_length` | 1,536 |
| `llama.block_count` | 24 |
| `llama.feed_forward_length` | 4,608 |
| `llama.attention.head_count` | 16 |
| `llama.attention.head_count_kv` | 2 |
| `llama.attention.key_length` | 128 |
| `llama.attention.value_length` | 128 |
| `llama.attention.layer_norm_rms_epsilon` | 1e-6 |
| `llama.rope.dimension_count` | 128 |
| `llama.rope.freq_base` | 5,000,000 |
| `llama.vocab_size` | 130,560 |
| `general.file_type` | `MOSTLY_F16`（未量化） |

张量命名映射（HF → GGUF）：

| HF | GGUF |
|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` |
| `model.layers.N.input_layernorm.weight` | `blk.N.attn_norm.weight` |
| `model.layers.N.self_attn.{q,k,v,o}_proj.weight` | `blk.N.attn_{q,k,v,output}.weight` |
| `model.layers.N.post_attention_layernorm.weight` | `blk.N.ffn_norm.weight` |
| `model.layers.N.mlp.{gate,up,down}_proj.weight` | `blk.N.ffn_{gate,up,down}.weight` |
| `model.norm.weight` | `output_norm.weight` |
| `lm_head.weight` | `output.weight` |

- **q/k 投影做了 llama.cpp 的 RoPE 置换**（共 48 个张量，24 层 × 2）。这一步不能省略：transformers 的 GGUF 读取端在加载时会做反向置换，llama.cpp 推理也依赖该布局。
- **张量精度遵循 llama.cpp 的 `MOSTLY_F16` 约定**：2D 张量写 F16，1D 张量（各层 `attn_norm` / `ffn_norm` 与 `output_norm`，共 49 个）保持 F32。若把 norm 权重也写成 F16，llama.cpp CPU 后端会在 `ggml_mul` 处报 `unsupported types: dst: f32, src0: f32, src1: f16`。
- **`attention.key_length` / `value_length` 必须显式写出**（本模型为 128）。该模型 `head_dim=128` 而 `embedding_length / head_count = 96`，llama.cpp 默认按后者推导 key_length，并强制要求 `rope.dimension_count == attention.key_length`，缺写会报 `invalid n_rot: 128, expected 96`。
- 词表与分词器：`tokenizer.ggml.model=gpt2`、`tokenizer.ggml.pre=llama3`、130,560 个 token、129,794 条 merge、30 个 CONTROL token、480 个 USER_DEFINED token，并内嵌 `chat_template`。
- 特殊 token id：`bos=0`、`eos=1`、`eot=130073`（`<|im_end|>`）、`pad=1`；`add_bos_token=true`、`add_eos_token=false`、`add_space_prefix=false`（与原分词器实测行为一致）。

### 5.3 转换统计（F16，未量化）

| 指标 | 值 |
|---|---:|
| 张量数 / 元素数 | 219 / 1,080,632,832 |
| F16 张量 / F32 张量 | 170 / 49 |
| 源权重最大绝对值 | 6.65625 |
| 转换为 inf 的值 | 0 |
| 下溢为 0 的值 | 1,578,622（0.146%） |
| 数值发生变化的值 | 1,805,545（0.167%） |
| 输出文件大小 | 2,166,551,680 字节 |
| SHA-256 | `1a24540e634321c1912b7dfb6f9f43df62a0d183031736f399bdbabdd32305e6` |
| 转换耗时 | 14.6 秒 |

BF16 → F16 在 F16 的正常范围内是**无损**的（BF16 的 7 位尾数可被 F16 的 10 位尾数完整表示），因此只有 0.167% 的值发生变化，且全部是极小幅值（落入 F16 次正规区间或下溢为 0）。

### 5.4 回读校验

| 检查 | 结果 |
|---|---|
| 权重回读（transformers GGUF 读取端） | 219 个张量全部对齐，**最大偏差 2.98e-08**（`lm_head.weight`），49 个张量逐位相等 |
| 分词器回读 | 6 组样例（英文数学题、中文、数字、代码、标点）**token id 完全一致** |
| BOS 行为 | 回读分词器与原分词器一致（`add_special_tokens=True` 时首 token 为 `<s>`） |

2.98e-08 的偏差来自 5.3 中下溢为 0 的极小值，属预期范围。逐位相等的 49 个张量正是保持 F32 的 1D norm 权重。

### 5.5 llama.cpp 实测中发现并修复的两处问题

自写转换器最初产出的文件能通过 transformers 回读，但 llama.cpp 无法使用。实测定位并修复：

| 症状（llama.cpp 报错） | 根因 | 修复 |
|---|---|---|
| `error loading model hyperparameters: invalid n_rot: 128, expected 96` | 模型 `head_dim=128`，而 llama.cpp 默认按 `embedding_length / head_count = 96` 推导 key length，并强制 `rope.dimension_count == attention.key_length` | 显式写入 `llama.attention.key_length = value_length = 128` |
| `ggml-cpu/binary-ops.cpp: binary_op: unsupported types: dst: f32, src0: f32, src1: f16` | 全部张量都写成 F16，norm 权重参与 `ggml_mul` 时类型不匹配 | 1D 张量保持 F32（llama.cpp 的 `MOSTLY_F16` 约定） |

两处修复后文件由 2,166,401,056 字节变为 2,166,551,680 字节（多出 2 个 KV 与 49 个张量的 F16→F32 差值）。这说明**仅靠 transformers 回读不足以证明 GGUF 可用**，必须用 llama.cpp 实测。

### 5.6 llama.cpp 实测结果

环境：`llama-cpp-python 0.3.38`，本地源码编译（官方预编译 CPU wheel 在本机触发 `0xc000001d` 非法指令，见 6.2 节），后端 `CPU : SSE3 | SSSE3 | AVX | AVX2 | F16C | FMA | LLAMAFILE | OPENMP | REPACK`，`n_gpu_layers=0`、`n_threads=8`、`n_ctx=2048`。脚本 [verify_gguf_llamacpp.py](../../experiments/task_1/scripts/verify_gguf_llamacpp.py)，报告 [llamacpp_verify.json](../../experiments/task_1/LoRA/summary/math-lora-bf16-pilot-v1/llamacpp_verify.json)。

| 检查 | 结果 |
|---|---|
| 模型加载 | 成功，mmap 载入 **0.26 秒**；`n_vocab=130560`、`n_embd=1536` |
| 架构元数据 | llama.cpp 读到的 20 项与 5.2 表一致（含 `key_length=128`） |
| 分词一致性（6 组样例） | llama.cpp 与 transformers 的 token id **完全一致** |
| chat prompt 一致性 | 两道题目的 chat 渲染结果 token id **完全一致** |
| special / added token | 40 个（30 个 special + 10 个普通）**全部被 llama.cpp 识别为单 token**，id 一致 |
| 贪心生成对照（`1+1=?`） | 文本完全一致（`2`） |
| 贪心生成对照（GSM8K 题） | 前 **82** 个 token 一致，其后分叉；llama.cpp 94 token、transformers 96 token，**两者最终答案同为 \(\boxed{72}\)**，差异仅在答案行前的空行 |

该样题的实测耗时：llama.cpp（CPU，8 线程）3.292 秒 / 94 token，约 28.6 token/s；同题 transformers（RTX 4060，BF16）1.936 秒 / 96 token。这是单样题记录，不是稳定吞吐基准。

### 5.7 局限（必须说明）

1. **生成长文本时 llama.cpp 与 transformers 会在中途分叉**（本例为第 83 个 token）。原因是两边的数值路径不同（F16 权重 + CPU 累加顺序 vs BF16 + GPU），属于正常现象；本例答案一致，但不能保证逐题一致。
2. `tokenizer.ggml.pre` 选用了 `llama3`。MiniCPM5 的预分词器是「先按 `\p{N}{1,3}` 切分，再按 GPT-4 风格正则切分」，与 llama3 正则等价；6 组样例与 40 个 added token 实测一致，但未覆盖全部边界情况。
3. 未在 Ollama / LM Studio 中实测，也未用 `llama-cli` 命令行实测（只通过 `llama-cpp-python` 绑定验证）。
4. 本机为 CPU-only 构建（`supports_gpu_offload=False`），`-ngl` / `n_gpu_layers` 的 GPU offload 路径未验证。
5. 未生成量化版本（按要求只做未量化）；需要 Q8_0 / Q4_K_M 时应使用 llama.cpp 的 `llama-quantize`，本仓库不提供。

## 6. 在 llama.cpp 中使用

### 6.1 Python 绑定（本机已实测）

```python
from llama_cpp import Llama

llm = Llama(
    model_path="experiments/task_1/LoRA/gguf/math-lora-bf16-pilot-v1/math-lora-bf16-pilot-v1-F16.gguf",
    n_ctx=2048,
    n_threads=8,
    n_gpu_layers=0,   # 本机为 CPU 构建；GPU 构建可设为 -1 或 99
)
print(llm.create_chat_completion(
    messages=[{"role": "user", "content": "1+1=? 只回答数字。"}],
    max_tokens=32, temperature=0.0,
)["choices"][0]["message"]["content"])
```

### 6.2 安装说明（本机踩坑记录）

- 官方预编译包 `llama_cpp_python-0.3.38-py3-none-win_amd64.whl`（`abetlen.github.io/llama-cpp-python/whl/cpu`）在本机 i9-13900HX 上调用 `llama_backend_init()` 即抛 `0xc000001d`（STATUS_ILLEGAL_INSTRUCTION，疑似含 AVX-512 指令），**不可用**。
- 可行路径：从 PyPI 镜像取 sdist，用本机 MSVC + CMake 编译。构建时需指定 `CMAKE_GENERATOR="Visual Studio 18 2026"`（VS 18 需 CMake ≥ 4.0，scikit-build-core 默认的 CMake 3.27 只支持到 VS 17）。
- 编译参数：`-DGGML_NATIVE=ON -DGGML_AVX512=OFF -DLLAMA_CURL=OFF -DGGML_BUILD_TESTS=OFF -DLLAMA_BUILD_TESTS=OFF`。

### 6.3 命令行（未在本机实测）

官方部署文档（本地参考仓库 `ref-git/MiniCPM/docs/deployment/llama_cpp.md`，该目录不入库）给出的 MiniCPM5-1B 推荐参数为 `--temp 0.9 --top-p 0.95 --min-p 0.0`，并提示 llama.cpp 默认 `min_p=0.05` 容易造成重复输出。以下命令未在本机实测（本机未编译 `llama-cli`）：

```bash
llama-cli -m experiments/task_1/LoRA/gguf/math-lora-bf16-pilot-v1/math-lora-bf16-pilot-v1-F16.gguf \
  -n 2048 --temp 0.9 --top-p 0.95 --min-p 0.0 -ngl 99
```

注意：该 GGUF 来自**数学解题微调**后的模型，评测时使用的是 GSM8K 风格的英文解题 Prompt；直接做通用对话前建议先做一次人工回归。

## 7. 复现命令

```powershell
# 1) 合并（写入 LoRA/merged/<run-id>/，不触碰 adapter 与既有产物）
python experiments/task_1/scripts/merge_lora.py --run-id math-lora-bf16-pilot-v1

# 2) 打包未量化 GGUF（默认 F16；--outtype f32 可得全精度）
python experiments/task_1/scripts/convert_to_gguf.py --run-id math-lora-bf16-pilot-v1 --outtype f16

# 3) 合并后模型评测（与 base / LoRA / FFT 同口径配对）
python experiments/task_1/scripts/evaluate_gsm8k.py --run-id math-pilot-eval-v1 --method merged `
  --tuned-model experiments/task_1/LoRA/merged/math-lora-bf16-pilot-v1 --max-samples 200

# 4) 用 llama.cpp 加载并与 transformers 对照（只读，不写模型目录）
python experiments/task_1/scripts/verify_gguf_llamacpp.py --run-id math-lora-bf16-pilot-v1 --threads 8
```

依赖：`gguf 0.19.0`（PyPI 镜像）、`llama-cpp-python 0.3.38`（本地源码编译，见 6.2 节），其余为既有环境。

说明：`convert_to_gguf.py` 默认拒绝覆盖已有 GGUF 与报告；需要重跑时显式加 `--force`（5.5 节的两处修复即通过 `--force` 重新生成）。

## 8. 与既有实验的关系

- [task_1_lora_math.md](task_1_lora_math.md) 与 [task_1_fft_math.md](task_1_fft_math.md) 的全部结论不受影响：adapter、基座与 FFT 权重均未改动。
- `merged` 是 [evaluate_gsm8k.py](../../experiments/task_1/scripts/evaluate_gsm8k.py) 新增的评测标签，走与 `fft` 相同的全权重加载路径，只是标签不同；既有 `base` / `fft` / `lora` 预测与指标文件未被修改，`comparison.json` 在新增 `merged` 后重新生成，保留了原有的三路配对结果。
- 目录与 Git 边界见 [experiments/task_1/README.md](../../experiments/task_1/README.md)：`merged/` 与 `gguf/` 目录整体被忽略；`experiments/**/*.json` 也使 `summary/**/*.json` 默认不入库，这些报告仅保存在本地。
