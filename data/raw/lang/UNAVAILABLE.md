# 不可获取的数据集说明

以下数据集因为 gated / 仓库不存在 / 授权限制，无法从 hf-mirror 直接下载：

## Flores 系列（多语平行语料）
- `facebook/flores`、`facebook/flores200`、`facebook/flores101`、`openlanguagedata/flores_plus`
- **原因**：均为 gated dataset，需要 HF 账号登录并接受 Meta 的许可协议
- **替代**：本项目已用 `Helsinki-NLP/opus-100` 的 en-zh 切片作为多语平行语料，覆盖中英对译任务
- **手动获取**：登录 https://huggingface.co/datasets/openlanguagedata/flores_plus 接受协议后下载

## GEC 语法纠错（Wi+Locness / FCE / JFLEG）
- `liweiliang/wi_locness`、`liweiliang/fce`、`snats/wi_locness`、`williamliang/wi_locness`
- **原因**：仓库不存在或未公开镜像到 hf-mirror
- **替代**：
  - BEA-2019 GEC Shared Task 官方数据（需注册）
  - JFLEG：https://github.com/keisks/jfleg（公开）
  - 用本项目已下载的 Belle 数据中"批改/纠错"子集构造语法纠错对

## EFLST (English as a Foreign Language Speech Text)
- **原因**：以授权许可形式分发，HF 无公开仓库
- **替代**：
  - 语音侧：CommonVoice zh-CN、AISHELL
  - 文本侧：Belle/CommonGen 即可覆盖"错误→纠正"训练对
