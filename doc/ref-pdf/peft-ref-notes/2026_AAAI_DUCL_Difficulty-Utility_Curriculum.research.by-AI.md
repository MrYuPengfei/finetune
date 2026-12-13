# Difficulty Is Not Enough: Curriculum Learning for LLMs Fine-tuning Must Consider Utility

**一句话**：课程学习不能只看“难不难”，还要看“对模型有没有用”：用难度-效用联合打分（DUE）加窗口排序，让 LLM 微调收敛更快、终局更好。

## 元信息
- 作者：Zishang Jiang, Jinyi Han, Tingyun Li et al.
- 发表：Proceedings of the 40th AAAI Conference on Artificial Intelligence (AAAI-26)，2026
- arXiv：—　链接：—


## 研究问题
现有课程学习按难度从易到难排样本，忽略样本对当前模型性能的实际贡献，在 LLM 微调中容易把高价值难样本排到过晚或直接浪费。

## 方法要点
提出 DUE 打分，同时估计样本难度与效用；再用 Window Ordering 做软调度，在局部窗口内按综合分数排序，避免硬阈值与全局重排的开销。

## 证据与结果
多类任务上改善收敛与最终性能，额外计算开销可忽略；框架可直接套到现有 SFT 流程。

## 局限与风险
效用估计依赖模型状态，需滚动更新；窗口大小与打分权重需调；对超大规模数据的收益边际递减。

## 在 PEFT 脉络中的位置
代表“数据侧 PEFT”：不改模型结构，只改数据顺序与配比；它与 Skill-Aware 数据选择一起说明 2026 年的效率竞争已从参数转向数据。
