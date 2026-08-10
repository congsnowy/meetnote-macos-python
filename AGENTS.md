# FunASR — macOS 桌面语音识别

## 环境

```bash
conda create -n funasr-app python=3.10 -y
conda activate funasr-app
pip install -r requirements.txt
python run.py
```

## 关键设计决策

| 问题 | 结论 |
|------|------|
| MPS vs CPU | `PYTORCH_MPS_ENABLE=0` — paraformer/seaco 模型 MPS 调度开销反超计算加速，保持 CPU |
| ASR 线程模型 | 三种线程并行：`RecordingThread`（音频采集）→ `VadWorker`（VAD 切段）→ `ThreadPoolExecutor`（段离线 ASR+标点+声纹）。主线程只做音频搬运 + UI 更新 |
| VAD | **fsmn-vad 流式切段**（`VAD_CHUNK_MS=600`，cache + is_final），替代 RMS 能量检测 |
| ASR 模型 | **SeACo-Paraformer**（离线大模型），每段完整识别。`hotword` 参数原生注入关键词 |
| 无逐字预览 | 去掉 `paraformer-zh-streaming`（-800MB 内存），说完一句后约 1-2s 出整句 |
| 音频采样率 | `RecordingThread` 优先以 16kHz 直采（CoreAudio 系统重采样），失败回退设备原生率 + `scipy.resample_poly`；淘汰 `np.interp` 线性插值 |
| SeACo 输出清理 | funasr 1.3.3 的 seaco 输出每字带空格 → `transcribe.clean_asr_text()` 移除汉字间空格 |
| GIL 死锁防御 | `sd.InputStream` 用回调模式 + `queue.Queue`，禁止阻塞读 |
| 模型加载时机 | 必须在 `QTimer.singleShot(100, window.load_model)`，在 `app.exec()` 之后，否则 Qt Metal 与 PyTorch 初始化冲突 |
| 模型预热 | 启动后 `ModelLoader(QThread)` 后台逐个加载 fsmn-vad → SeACo → ct-punc → CAM++，主 ASR 就绪即可录音，其余继续后台加载 |
| 关键词 | SeACo `hotword`（原生热词）为主 + `pinyin_utils` 拼音同音纠错兜底，持久化到 `config/config.json` |
| `OMP_NUM_THREADS` | `run.py` 设置 `OMP_NUM_THREADS=4` 限制 CPU 争抢 |

## 架构速览

- `run.py` — 入口，设置 MPS/CPU env vars，初始化 QApplication
- `app/main_window.py` — 主窗口 UI + 事件逻辑（录音/文件识别/结果管理）
- `app/model_loader.py` — `ModelLoader(QThread)` 后台预热 4 个模型，逐个 `model_ready` 信号上报
- `app/stream_worker.py` — `VadWorker(QThread)`，fsmn-vad 流式切段，滚动音频缓冲（70s），段边界补 150ms padding
- `app/transcribe.py` — 统一离线转写管道：`transcribe_audio()`（VAD 切段 + SeACo 逐段）+ `clean_asr_text()` + `apply_punctuation()`
- `app/file_worker.py` — `FileTranscribeWorker(QThread)` 后台转写（文件/录音结束后识别共用），带进度与取消
- `app/speaker_manager.py` — CAM++ 声纹识别（192 维嵌入 + 非线性软更新），按需加载，降级容错
- `app/pinyin_utils.py` — 拼音关键词纠错引擎，滑动窗口匹配同音字并替换
- `app/audio_capture.py` — 设备枚举 + `RecordingThread(QThread)`，回调 + queue 分块，16kHz 直采/重采样
- `app/config.py` — 关键词/设备/模式持久化（`config/config.json`）
- `app/dialogs.py` — 关键词管理 + 说话人命名对话框
- `app/file_handler.py` — `read_audio_file()` 重采样到 16kHz
- `resources/icon.svg` — 窗口图标

## 实时转写数据流（会议场景）

```
麦克风 → RecordingThread(16kHz) → 主线程 buffer → QTimer 200ms → VadWorker.feed()
  → fsmn-vad 流式检测到段结束 → segment_ready(段音频)
  → ThreadPoolExecutor → SeACo.generate(hotword=关键词) → ct-punc → 拼音纠错 → CAM++ 声纹
  → commit_html 信号 → 主线程追加到结果区（时间戳 + 说话人标签）
```

## 命令

```bash
# 启动
python run.py
```

## 环境变量

- `MODELSCOPE_CACHE` → `models/`（`main_window.load_model()` 内部设置）
- `HF_ENDPOINT` → `https://hf-mirror.com`（同上）
- `PYTORCH_MPS_ENABLE=0`（`run.py` 中设置，必要时也可命令行覆盖）

## 重要路径

- `models/` — 模型缓存（`.gitignore`），首次运行自动下载（SeACo ~800MB + punc ~200MB + CAM++ ~27MB + VAD 小）
- `recordings/` — 录音保存（`.gitignore`），识别完成后自动写同名 `.txt`
- `config/config.json` — 关键词/设备/模式持久化
- `memory/MEMORY.md` — 开发笔记

## 风格约定

- 注释用中文，必要时才写
- `PySide6` + Fusion style，QSS 集中在 `app/ui/styles.py`
- 音频一律 16kHz mono float32

## 注意事项

- Python 3.10，不要用 3.13+（conda 环境已隔离）
- `sounddevice` 设备 index 在不同 macOS 版本间不固定，必须动态枚举
- **modelscope 运行时缺依赖**：`requirements.txt` 已补 `addict`/`datasets<4`/`pillow`/`simplejson`/`sortedcontainers`，若遇 `ModuleNotFoundError` 优先检查是否漏装
- CAM++ 首次运行自动下载 `campplus_cn_common.bin`（~27MB，后台线程执行不卡 UI）；下载中断会留下不完整目录，需删除后重试
- SeACo `hotword` 参数用空格分隔关键词（`"炼钢 小刚"`），由 `transcribe.hotword_string()` 从关键词集合生成
