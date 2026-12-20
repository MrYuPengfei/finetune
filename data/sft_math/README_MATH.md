# MiniCPM5-1B SFT 数据集 — 数学/理科解题专家版

> **版本**: `math_expert` | **生成时间**: 2026-12-07 | **构建脚本**: `data/scripts/build_sft_math.py`

---

## 一、设计目标

为 MiniCPM5-1B 打造一个**专精数学与理科解题**的助手，核心能力：
- 逐步推理（Chain-of-Thought）解决数学问题
- 覆盖小学应用题 → 高中竞赛 → 大学预科全难度谱系
- 保留足够的中英文理解与对话能力作为"底座"

**与通用版 (`sft/`) 的核心差异**：
| 维度 | 通用版 | 数学专家版 |
|---|---|---|
| 数学 CoT 占比 | 31% | **71.3%** |
| 数学样本量 | 16,308 | **33,256** |
| MATH 难度 | Level 1-3 | **Level 1-5 全难度** |
| MetaMathQA | 8,000 | **20,000** |
| 非数学任务 | 36,251 | 13,393 |

---

## 二、数据构成

### 2.1 数学 CoT 样本（33,256 条，71.3%）

| 来源 | 条数 | 特点 |
|---|---|---|
| **MetaMathQA** | 20,000 | 基于 GSM8K/MATH 的 395k 改写，含完整 CoT |
| **GSM8K Socratic** | 7,000 | 苏格拉底式提问引导，适合教学场景 |
| **MATH (Algebra)** | 1,000 | 代数，含 Level 1-5 |
| **MATH (Prealgebra)** | 1,000 | 预代数，基础概念 |
| **MATH (Geometry)** | 870 | 几何，含证明题 |
| **MATH (Number Theory)** | 869 | 数论 |
| **MATH (Counting & Prob)** | 771 | 计数与概率 |
| **MATH (Interm. Algebra)** | 1,000 | 中级代数 |
| **MATH (Precalculus)** | 746 | 微积分预备 |

MATH_competition 合计 6,256 条；原始 subset 不足 1,000 条时按实际可用样本纳入。表中为过滤后的最终入库数。

### 2.2 支撑能力样本（13,393 条，28.7%）

| 来源 | 最终入库条数 | 内容 |
|---|---:|---|
| **Belle 0.5M** | 2,947 | 中文理解、常识问答 |
| **COIG-CQIA** | 2,546 | 中文考试题、逻辑题、知乎与 COIG-PC 子集 |
| **OPUS-100** | 1,941 | 通用中英互译，未做数学术语筛选 |
| **Dolly-15k** | 1,966 | 概念解释、头脑风暴等类别 |
| **Alpaca-GPT4** | 1,998 | 通用指令跟随 |
| **OASST1** | 1,995 | 从对话树抽取的单轮问答 |

COIG-CQIA 最终入库构成为：知乎 750、考试 750、逻辑题 421、COIG-PC 625。上表为实际入库数，不是各来源的抽样目标数。

---

## 三、关键设计决策

### 3.1 为什么数学占比 71.3%？

本版本的设计目标是提高数学 CoT 在训练数据中的占比，同时保留一定比例的中英文问答、翻译和对话样本。71.3% 是当前构建结果，不是经消融实验确定的最优比例；60% 或 80% 等阈值没有在本仓库中得到验证。

### 3.2 为什么 MATH 纳入 Level 4-5？

本版本在通用版 Level 1-3 的基础上加入 Level 4-5，以扩大难度覆盖范围。更高难度样本是否能提升低难度题目的泛化，需要单独实验验证，不能仅由数据构成推断。

### 3.3 为什么 GSM8K 用 Socratic 版？

| 版本 | 特点 | 适用场景 |
|---|---|---|
| `main` | 直接给答案 | 考试评分 |
| `socratic` | 苏格拉底式提问引导 | **教学辅导** |

Socratic 版的回答格式：
```
How many sq ft are his bedroom and bathroom? ** His bedroom is 309 sq ft...
How many sq ft will the new room be? ** He wants the new room to be twice as large...
```

Socratic 版通过子问题组织推理，但仍保留计算步骤和最终答案；它更偏向分步讲解，并不意味着“不直接给答案”。

---

## 四、数据样例

以下为格式化后的节选示例，非完整记录原文；完整内容以 `train.jsonl` / `valid.jsonl` 为准。

### 4.1 MetaMathQA（代数）

**User**: Determine the largest prime factor of 99.

**Assistant**:
```
We can start by factoring 99.
Since 99 is odd, we know that it is not divisible by 2.
To check if it is divisible by 3, we can find the sum of its digits: $9+9=18$.
Since 18 is divisible by 3, we know that 99 is divisible by 3.
Dividing 99 by 3, we get $99/3=33$.
Now, we can check if 33 is divisible by any prime numbers.
Therefore, the largest prime factor of 99 is $\boxed{11}$.
The answer is: 11
```

### 4.2 GSM8K Socratic（应用题）

**User**: Holden's current master bedroom is 309 sq ft and his master bath is 150 sq ft...

**Assistant**:
```
How many sq ft are his bedroom and bathroom? ** His bedroom is 309 sq ft and his bathroom is 150 sq ft so these two rooms are 309+150 = 459 sq ft
How many sq ft will the new room be? ** He wants the new room to be twice as large as his bedroom/bathroom that is 459 sq so the new room is 2*459 = 918 sq ft

最终答案： 918
```

### 4.3 MATH Level 5（原始题目示例）

以下示例来自原始 MATH 数据集，当前未抽入 `sft_math`；仅用于说明难度覆盖范围。

**User**: 求分段函数在连续性条件下参数的和。

**Assistant**:
```
利用分段点处的连续性建立方程，分别求出参数，再将参数相加，最终答案写入 $\boxed{\cdot}$。
```

---

## 五、来源、过滤与使用边界

- Belle 0.5M 的上游卡片标注 GPL-3.0，并声明仅研究用途；Alpaca-GPT4 为 CC BY-NC 4.0，含非商业限制。
- Dolly-15k 为 CC BY-SA 3.0，含 Wikipedia 来源与署名/相同方式共享要求；OPUS-100 许可证为 unknown；COIG-CQIA 为 More Information Needed。
- MetaMathQA 与 GSM8K 上游卡片标注 MIT，OASST1 为 Apache-2.0；MATH_competition 本地无 license 文件，发布前应复核。
- 公共过滤会丢弃过短或总长度超过 8,000 字符的记录；OPUS 仅做长度过滤和交替翻译，未筛选数学术语；OASST1 取单轮问答；COIG 按指定子集采样。
- 三个 SFT 版本按记录随机 9:1 划分，未按 instruction 分组去重；数学版验证集中 1,239 条（26.6%）与训练集共享 instruction，不能称为完全独立留出集。

## 六、训练建议

### 5.1 超参数参考

| 参数 | 建议值 | 说明 |
|---|---|---|
| `learning_rate` | 2e-5 ~ 5e-5 | 小模型用较小学习率 |
| `batch_size` | 4 ~ 8 | 视显存调整 |
| `num_epochs` | 2 ~ 3 | 数学数据多，避免过拟合 |
| `max_length` | 2048 | 覆盖大多数 CoT 推理 |
| `warmup_ratio` | 0.03 | 标准预热 |

### 5.2 评估基准

| 基准 | 指标 | 当前状态 |
|---|---|---|
| GSM8K test | 准确率、截断率、解析失败率 | 可作为独立评测，目标需由实验确定 |
| MATH test | 准确率 | 尚未建立本仓库的独立评测结果 |
| 中文数学 | 人工评估 | 尚无统一评测集和实测结果 |

### 5.3 常见问题

**Q: 模型输出总是重复"最终答案："怎么办？**
A: GSM8K 转换时将 `####` 替换为“最终答案：”；MetaMathQA 使用 `The answer is`，MATH 样本主要使用 `\boxed{}`。不同来源的答案标记需分别处理。

**Q: 模型在 Level 5 题目上完全不会怎么办？**
A: 高难度样本只表示训练覆盖范围，不代表模型已掌握；应使用独立 test split 评估，并同时报告答案正确率、截断和解析失败。

---

## 七、文件清单

```
data/sft_math/
├── train.jsonl      # 41,984 条 messages 格式训练样本（训练时渲染为 ChatML）
├── valid.jsonl      # 4,665 条验证样本
├── stats.json       # 详细统计
└── README_MATH.md   # 本文档
```

---

## 八、与通用版的切换

如需切换回通用版，应修改实际训练入口的数据路径。以 `train_lora.py` 为例：

```powershell
& "D:\VMwareShareFolder\venv-pytorch\Scripts\python.exe" experiments/task_1/scripts/train_lora.py `
  --train-data data/sft_math/train.jsonl `
  --valid-data data/sft_math/valid.jsonl `
  --run-id <new-run-id>
```

通用版可将路径替换为 `data/sft/train.jsonl` 与 `data/sft/valid.jsonl`。`simple_train_lora.py` 使用 `TRAIN_PATH` / `VALID_PATH` 常量；基于 `train_sft.py` 的配置文件则使用 `train_data` / `valid_data` 字段。

或重新运行构建脚本调整配比：
```bash
python data/scripts/build_sft.py        # 通用版
python data/scripts/build_sft_math.py   # 数学专家版
```

## 九、4096 token 续训筛选子集

为 4096 token LoRA 续训新增 `data/sft_math/long_4096/`，不改动原始 `train.jsonl` / `valid.jsonl`。筛选使用与 `train_lora.py` 相同的 MiniCPM5 训练模板计数，保留渲染后不超过 4096 token 且 assistant 掩码非空的样本。

| 文件 | 输入行数 | 保留行数 | 超长剔除 | 保留样本最长 token |
|---|---:|---:|---:|---:|
| `train.jsonl` | 41,984 | 41,980 | 4 | 3,898 |
| `valid.jsonl` | 4,665 | 4,665 | 0 | 3,541 |

筛选前训练集最长 5,085 token，P99 为 875 token；筛选后 P50=182、P95=485、P99=873。验证集筛选前最长 3,541 token。训练脚本仍会在载入时移除与训练集共享 Prompt 的验证样本，因此诊断用验证集实际参与数少于文件行数。

筛选命令：

```powershell
python data/scripts/filter_sft_by_tokens.py `
  --train data/sft_math/train.jsonl `
  --valid data/sft_math/valid.jsonl `
  --output-dir data/sft_math/long_4096 --max-length 4096
```

源数据与输出 SHA-256、逐条超长记录见 `data/sft_math/long_4096/filter_report.json`。独立 GSM8K test 的 1,319 道题在评测模板下最长 262 token，均满足 4096 上限；评测生成预算另行记录，不由该筛选步骤改变。
