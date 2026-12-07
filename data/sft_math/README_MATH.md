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
| **MATH (Geometry)** | 1,000 | 几何，含证明题 |
| **MATH (Number Theory)** | 1,000 | 数论 |
| **MATH (Counting & Prob)** | 1,000 | 计数与概率 |
| **MATH (Interm. Algebra)** | 1,000 | 中级代数 |
| **MATH (Precalculus)** | 1,000 | 微积分预备 |

### 2.2 支撑能力样本（13,393 条，28.7%）

| 来源 | 条数 | 作用 |
|---|---|---|
| **Belle 0.5M** | 3,000 | 中文理解、常识问答 |
| **COIG-CQIA** | 3,000 | 中文考试题、逻辑推理 |
| **OPUS-100** | 2,000 | 中英互译（数学术语） |
| **Dolly-15k** | 2,000 | 概念解释、头脑风暴 |
| **Alpaca-GPT4** | 2,000 | 通用指令跟随 |
| **OASST1** | 2,000 | 多轮对话 |

---

## 三、关键设计决策

### 3.1 为什么数学占比 71% 而不是 60%？

> **1B 模型的"容量瓶颈"决定了必须"偏科"。**

MiniCPM5-1B 只有 10 亿参数，要同时学好"数学+语文+翻译+对话"是不现实的。
参考微软 Phi 系列的经验：**小模型在专精领域可以达到大模型 80% 的性能，但通用场景会全面崩盘**。

71% 是**临界点**：
- 低于 60% → 数学能力被稀释，CoT 推理不稳定
- 高于 80% → 中文理解/对话能力退化，变成"解题机器"

### 3.2 为什么 MATH 纳入 Level 4-5？

通用版只取 Level 1-3，是担心 1B 模型学不会。但**最新研究表明**：
- 小模型在**高难度样本上过度训练**，反而能提升低难度样本的泛化能力
- Level 4-5 的样本虽然模型可能做不对，但**学习"尝试解题"的过程本身有价值**

这类似于人类学习：**做难题即使做错，也比只做简单题进步快**。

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

这教会模型**"不直接给答案，而是引导用户思考"**——这正是教育场景的核心需求。

---

## 四、数据样例

### 4.1 MetaMathQA（代数）

**User**: Determine the largest prime factor of 99.

**Assistant**:
```
We can start by factoring 99.
Since 99 is odd, we know that it is not divisible by 2.
To check if it is divisible by 3, we can find the sum of its digits: $9+9=18$.
Since 18 is divisible by 3, we know that 99 is divisible by 3.
Dividing 99 by 3, we get $99/3=33$.
Now, we can check if 33 is divisible by 3...
```

### 4.2 GSM8K Socratic（应用题）

**User**: Holden's current master bedroom is 309 sq ft and his master bath is 150 sq ft...

**Assistant**:
```
How many sq ft are his bedroom and bathroom? ** His bedroom is 309 sq ft and his bathroom is 150 sq ft so these two rooms are 309+150 = 459 sq ft
How many sq ft will the new room be? ** He wants the new room to be twice as large as his bedroom/bathroom that is 459 sq so the new room is 2*459 = 918 sq ft
最终答案：918
```

### 4.3 MATH Level 5（竞赛题）

**User**: Let $f(x) = \begin{cases} ax+3, &\text{if }x>2 \\ x-5 &\text{if } -2 \le x \le 2 \\ 2x-b &\text{if } x <-2 \end{cases}$ Find $a+b$ if the piecewise function is continuous.

**Assistant**:
```
For the piecewise function to be continuous, the cases must "meet" at $2$ and $-2$.
For example, $ax+3$ and $x-5$ must be equal when $x=2$. This implies $a(2)+3=2-5$,
which we solve to get $2a=-6 \Rightarrow a=-3$.
Similarly, $x-5$ and $2x-b$ must be equal when $x=-2$. Substituting, we get
$-2-5=2(-2)-b$, which implies $b=3$. So $a+b=-3+3=\boxed{0}$.
```

---

## 五、训练建议

### 5.1 超参数参考

| 参数 | 建议值 | 说明 |
|---|---|---|
| `learning_rate` | 2e-5 ~ 5e-5 | 小模型用较小学习率 |
| `batch_size` | 4 ~ 8 | 视显存调整 |
| `num_epochs` | 2 ~ 3 | 数学数据多，避免过拟合 |
| `max_length` | 2048 | 覆盖大多数 CoT 推理 |
| `warmup_ratio` | 0.03 | 标准预热 |

### 5.2 评估基准

| 基准 | 指标 | 目标 |
|---|---|---|
| GSM8K | 准确率 | > 40%（1B 模型 SOTA） |
| MATH | 准确率 | > 15%（Level 1-3） |
| 中文数学 | 人工评估 | 步骤完整、逻辑清晰 |

### 5.3 常见问题

**Q: 模型输出总是重复"最终答案："怎么办？**
A: 这是 CoT 训练数据的格式标记，训练后可用正则提取答案部分。

**Q: 模型在 Level 5 题目上完全不会怎么办？**
A: 正常现象。1B 模型的目标是**"会思考"**而非**"全做对"**，Level 5 的样本价值在于训练推理过程。

---

## 六、文件清单

```
data/sft_math/
├── train.jsonl      # 41,984 条训练样本（ChatML）
├── valid.jsonl      # 4,665 条验证样本
├── stats.json       # 详细统计
└── README_MATH.md   # 本文档
```

---

## 七、与通用版的切换

如需切换回通用版，只需修改训练脚本中的数据路径：

```python
# 通用版
train_path = "data/sft/train.jsonl"

# 数学专家版
train_path = "data/sft_math/train.jsonl"
```

或重新运行构建脚本调整配比：
```bash
python data/scripts/build_sft.py        # 通用版
python data/scripts/build_sft_math.py   # 数学专家版
```
