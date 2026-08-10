# meetnote-macos-python — macOS 桌面语音识别

基于 [FunASR](https://github.com/modelscope/FunASR) 的 macOS 桌面语音识别工具，使用 Python + PySide6 构建。

针对会议场景设计，采用「流式 VAD 切段 + 离线 ASR」架构：麦克风采集音频后由 fsmn-vad 实时切分语音段，逐段调用 SeACo-Paraformer 大模型完成整句识别，叠加 ct-punc 标点恢复、CAM++ 声纹说话人区分与拼音同音纠错。纯本地运行，数据不出本机。

## 核心特性

- **实时转写**：说完一句约 1–2s 出整句；同一说话人相邻语句自动合并为一条，保留起始时间戳
- **说话人区分**：CAM++ 声纹识别标注 Speaker0 / Speaker1 …，支持会话内重命名
- **关键词热词**：SeACo 原生热词 + 拼音同音纠错双重保障，同音字自动纠正（如「寅子」纠正「银子」）
- **多种模式**：实时识别 / 仅录音 / 录音结束后识别 / 音频文件转写
- **结果管理**：导出 TXT、复制到剪贴板、录音自动保存同名 `.txt` 转写稿
- **纯本地运行**：模型缓存在 `models/` 目录，无需联网

## 环境要求

- macOS（Apple Silicon / Intel）
- [Miniconda](https://docs.anaconda.com/miniconda/) 或 Anaconda

## 快速开始

```bash
# 1. 创建 conda 环境
conda create -n funasr-app python=3.10 -y

# 2. 激活环境并安装依赖
conda activate funasr-app
pip install -r requirements.txt

# 3. 启动应用
python run.py
```

首次启动会从 ModelScope 自动下载模型（约 1.1GB）到 `models/` 目录，请保持网络通畅。所有模型在后台线程加载，主 ASR 就绪即可录音，其余模型继续后台加载。

## 使用说明

1. **选择输入设备**：从下拉框选择麦克风（自动记忆上次选择）
2. **录音识别**：点击「开始录音」→ 说话 → 点击「停止」；「实时识别」模式下同说话人相邻语句自动合并
3. **文件识别**：点击「选择文件」识别音频文件（后台执行，带进度条），结果带 `[mm:ss] 说话人` 标注
4. **关键词热词**：点击「关键词」添加自定义词汇（人名、专业术语等），ASR 自动纠正同音错误；跨会话保存
5. **声纹识别**：录音与文件识别均会自动区分不同说话人，点击「说话人」可重命名
6. **导出结果**：点击「导出 TXT」保存，或「复制文本」到剪贴板

## 架构

```
麦克风 → RecordingThread(16kHz) → 主线程 buffer → QTimer 200ms → VadWorker.feed()
  → fsmn-vad 流式切段 → segment_ready(段音频)
  → ThreadPoolExecutor → SeACo.generate(hotword=关键词) → ct-punc → 拼音纠错 → CAM++ 声纹
  → commit_html 信号 → 主线程追加到结果区（时间戳 + 说话人标签，同说话人段合并）
```

| 模块 | 职责 |
|------|------|
| `run.py` | 入口（MPS/CPU 环境变量 + QApplication） |
| `app/main_window.py` | 主窗口 + 事件逻辑 + 实时提交管线 |
| `app/model_loader.py` | 后台逐个预热 4 个模型 |
| `app/stream_worker.py` | fsmn-vad 流式切段（滚动缓冲 + 超长段保护） |
| `app/transcribe.py` | 统一离线转写管道（VAD + SeACo + 标点） |
| `app/file_worker.py` | 后台文件/批量转写（带进度与取消） |
| `app/speaker_manager.py` | CAM++ 声纹识别（192 维嵌入 + 软更新） |
| `app/pinyin_utils.py` | 拼音关键词同音纠错 |
| `app/audio_capture.py` | 麦克风采集（16kHz 直采 / 重采样） |
| `app/file_handler.py` | 音频文件加载 |

## 模型

| 模型 | 用途 | 大小 |
|------|------|------|
| fsmn-vad | 语音活动检测（流式切段） | ~10MB |
| SeACo-Paraformer-large | 中文语音识别（离线大模型 + 热词） | ~800MB |
| ct-punc | 标点恢复 | ~200MB |
| CAM++ (speech_campplus) | 声纹识别 | ~27MB |

## 项目结构

```
meetnote-macos-python/
├── run.py                     # 启动入口
├── requirements.txt           # 依赖列表
├── .gitignore
├── models/                    # 模型文件（自动下载，不入库）
├── recordings/                # 录音保存（识别后写同名 .txt，不入库）
├── config/config.json         # 关键词/设备/模式持久化
├── app/
│   ├── __init__.py
│   ├── main_window.py         # 主窗口 + 事件逻辑
│   ├── model_loader.py        # 后台模型预热（QThread）
│   ├── stream_worker.py       # VadWorker：fsmn-vad 流式切段
│   ├── transcribe.py          # 统一离线转写管道（VAD+SeACo+标点）
│   ├── file_worker.py         # 后台文件转写（QThread）
│   ├── speaker_manager.py     # 声纹识别（CAM++）
│   ├── pinyin_utils.py        # 拼音关键词纠错
│   ├── audio_capture.py       # 麦克风采集（QThread，16kHz 直采/重采样）
│   ├── file_handler.py        # 音频文件加载
│   ├── config.py              # 配置持久化
│   ├── dialogs.py             # 关键词/说话人管理对话框
│   ├── logger.py              # 日志（轮转）
│   └── ui/
│       ├── __init__.py
│       └── styles.py          # QSS 样式
```

## License

- 本项目代码：MIT License
- 使用的 FunASR 模型（SeACo-Paraformer / fsmn-vad / ct-punc / CAM++）：Apache License 2.0（见各模型仓库声明）
