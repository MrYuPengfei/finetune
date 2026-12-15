# 不可获取的数据集说明

以下数据集因 gated、仓库不存在或授权限制，未能从 hf-mirror 直接下载。本文只记录本地下载状态与可核验的使用边界。

## Flores 系列（多语平行语料）

- 数据集：`facebook/flores`、`facebook/flores200`、`facebook/flores101`、`openlanguagedata/flores_plus`
- 原因：需要 HF 账号登录并接受许可协议；本地未成功获取数据文件
- 使用限制：`flores_plus` 的上游卡片明确标注 gated，并规定数据及其衍生物仅限评估用途，不得用于训练机器学习/AI 模型。因此即使获得授权，也不能作为本项目 SFT 训练语料。
- 当前替代：本项目使用 `Helsinki-NLP/opus-100` 的 en-zh 切片作为中英双语平行语料，不声称其覆盖多语平行任务。

## GEC 语法纠错（Wi+Locness / FCE / JFLEG）

- 尝试的仓库：`liweiliang/wi_locness`、`liweiliang/fce`、`snats/wi_locness`、`williamliang/wi_locness`
- 原因：仓库不存在或未公开镜像到 hf-mirror；本地未成功获取这些原始数据。
- 可选来源：BEA-2019 GEC Shared Task 官方数据（需注册）与 JFLEG 项目。使用前仍需分别确认许可、下载状态和用途限制。
- 当前替代：本项目从 Belle 中按关键词筛选编辑/写作指令数据。这些是普通编辑样本，不是带错误位置或纠正对齐标注的语法纠错对，不能直接替代 GEC 基准。

## EFLST（English as a Foreign Language Speech Text）

- 原因：以授权许可形式分发，HF 无公开仓库；本地未获取。
- 可能的其它来源：CommonVoice zh-CN、AISHELL 等语音数据集，或 Belle/CommonGen 文本数据；这些来源的任务、语言、许可和标注形式不同，不能视为 EFLST 的等价替代。
- 当前状态：本项目没有已验证的“错误→纠正”语音或文本对齐训练对。
