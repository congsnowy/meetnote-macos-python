# FunASR 语音识别桌面应用 — 开发笔记

## 核心架构 (v3)

- **模型**: `SeACo-Paraformer-large`（离线大模型，`hotword` 原生热词）+ `fsmn-vad`（流式切段）+ `ct-punc`（标点）+ `CAM++`（声纹）
- **实时识别**: `RecordingThread` → `VadWorker(QThread)` 流式 VAD 切段 → `ThreadPoolExecutor` 段离线识别
- **音频**: 16kHz 直采优先（CoreAudio 系统重采样），回退 `scipy.resample_poly`
- **批量/文件**: `FileTranscribeWorker(QThread)` 统一离线管道，带进度与取消
- **模型预热**: `ModelLoader(QThread)` 启动后台加载全部 4 个模型

## 关键经验

1. **流式模型退役**: v2 用 `paraformer-zh-streaming` 逐 chunk 识别，partial 拼接当最终文本 → 大量口吃重复字（"你你你你你"）。v3 改为 VAD 切段后 `SeACo` 离线整段识别，质量显著提升
2. **SeACo 热词生效**: `hotword="炼钢 小刚"` 空格分隔，实测 "练钢"→"炼钢" 被纠正。拼音纠错降级为兜底
3. **SeACo 输出空格**: funasr 1.3.3 的 seaco 输出每字带空格（"小 刚 小 刚"），需 `clean_asr_text()` 移除汉字间空格。**hotword 与空格问题同时存在**
4. **fsmn-vad 流式**: `generate(input=chunk, cache=cache, is_final=False, chunk_size=600)`，事件格式 `[[beg,-1]]` 开始 / `[[-1,end]]` 结束，绝对毫秒时间戳。与离线 VAD 切段结果一致
5. **modelscope 缺运行时依赖**: pip 安装 modelscope 只带 6 个基础依赖，实际 import 需要 `addict`/`datasets<4`/`pillow`/`simplejson`/`sortedcontainers`。**已全部补到 requirements.txt**
6. **CAM++ 模型下载中断**: `campplus_cn_common.bin`（~27MB）下载中断会留下只有 config 的空目录，modelscope 认为已下载不重试 → 需删除目录重试
7. **GIL 死锁**: `sd.InputStream` 回调模式 + queue，禁止阻塞读
8. **模型加载时机**: `QTimer.singleShot(100, window.load_model)` 在 `app.exec()` 后，否则 Qt Metal 与 PyTorch 冲突
9. **MPS 比 CPU 慢**: paraformer/seaco 小模型 MPS 调度开销 > 计算加速，保持 `PYTORCH_MPS_ENABLE=0`
10. **音量表**: `VadWorker.audio_level` 信号每 tick 发 RMS 电平，驱动 UI 进度条，会议时确认麦克风工作
