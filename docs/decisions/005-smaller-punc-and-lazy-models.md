# 005 缩小标点模型并按需加载识别模型

- 状态：implemented
- 日期：2026-12-07

## Problem

实测启动加载 4 个模型：约 25s、峰值 RSS 约 4.6GB（VAD + 标点 + ASR 三项）。
其中标点 `ct-punc` 解析到 cn-en large：磁盘 1.1GB、加载 15.8s、峰值一步到 3.0GB。
仅录音模式根本不需要 ASR/标点/声纹，却付出同样的时间和内存。

## Decision

- 标点默认改用 `ct-punc-c`
  （`iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch`，约 293MB）；
  `FUNASR_PUNC_MODEL` 环境变量可切回 `ct-punc`。
- FunASR `AutoModel` 显式传 `device="cpu"`，省掉每次的 CUDA 探测与警告。
- `ModelRuntime.load(needs_recognition)`：仅录音只加载 VAD；切到识别模式或开始识别时
  `ensure_recognition_loaded()` 补齐其余模型，并与正在运行的 loader 串行，避免并发写模型缓存。
- `ModelLoader` 增加 `stages` 参数，按阶段加载。

## Alternatives considered

- 直接去掉标点：转写可读性明显下降，不可取。
- 保留 large 标点：多 800MB 磁盘、约 1.9GB 峰值、约 13s 加载；4 句抽样里小模型中文持平，
  英文/路径/百分号场景反而更稳，没有看到 large 的质量收益。
- 运行时卸载模型：复杂且容易卡 UI，暂不做。

## Consequences

- 同一组模型实测：25.4s / 4614MB → **7.0s / 3038MB**。
- 仅录音模式实测：**1.0s / 509MB**（只加载 VAD）。
- 代价：从仅录音切到识别模式后要等 ASR/标点加载；加载完成前沿用「模型尚未加载完成」的既有提示。
- 旧的大标点模型仍占 1.1GB（`models/models/iic/punc_ct-transformer_cn-en-common-vocab471067-large`），
  确认新模型效果后可删除；`FUNASR_PUNC_MODEL=ct-punc` 可回退。
- 英文标点质量只有 4 句抽样，未做系统评测；发现退化可切回 large。
