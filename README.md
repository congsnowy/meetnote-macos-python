# FunASR 语音识别工具

macOS 桌面语音识别应用，基于 FunASR 实现本地离线语音转文字。

## 功能

- **麦克风录音识别**：选择音频输入设备，实时录音并流式输出识别文字（说话人区分）
- **音频文件识别**：支持 `.wav` / `.mp3` / `.m4a` / `.flac` / `.ogg` / `.aac` 等格式
- **关键词热词**：自定义关键词，通过 SeACo 原生热词提升识别准确率 + 拼音同音纠错兜底
- **声纹识别**：CAM++ 自动区分不同说话人，支持会话内重命名
- **结果导出**：导出为 TXT 文件或直接复制到剪贴板；录音自动保存同名 `.txt` 转写稿
- **纯本地运行**：模型保存在项目 `models/` 目录，无需联网

## 环境要求

- macOS (Apple Silicon / Intel)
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

首次启动会从 ModelScope 自动下载模型（约 1.1GB）到 `models/` 目录，请保持网络通畅。所有模型在后台线程加载，窗口立即可用。

## 使用说明

1. **选择输入设备**：从下拉框选择麦克风（自动记忆上次选择）
2. **录音识别**：点击「开始录音」→ 说话 → 点击「停止」；「实时识别」模式下说完一句约 1-2 秒后出整句
3. **文件识别**：点击「选择文件」，选中音频文件即可识别（后台执行，可查看进度）
4. **关键词热词**：点击「关键词」添加自定义词汇（如人名、专业术语），ASR 自动纠正同音错误。例如添加"寅子"后，"银子"会被自动纠正为"寅子"；关键词跨会话保存
5. **声纹识别**：录音时会自动区分不同说话人（Speaker0 / Speaker1 …），点击「说话人」可重命名
6. **导出结果**：点击「导出 TXT」保存为文本文件，或「复制文本」到剪贴板

## 模型

| 模型 | 用途 | 大小 | 加载时机 |
|------|------|------|----------|
| fsmn-vad | 语音活动检测（流式切段） | ~10MB | 启动时后台 |
| SeACo-Paraformer-large | 中文语音识别（离线大模型 + 热词） | ~800MB | 启动时后台 |
| ct-punc | 标点恢复 | ~200MB | 启动时后台 |
| CAM++ (speech_campplus) | 声纹识别 | ~27MB | 启动时后台（首次自动下载） |

## 项目结构

```
FunASR/
├── run.py                     # 启动入口
├── requirements.txt           # 依赖列表
├── .gitignore
├── models/                    # 模型文件（自动下载）
├── recordings/                # 录音保存（识别后写同名 .txt）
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
│   ├── logger.py              # 日志
│   └── ui/
│       ├── __init__.py
│       └── styles.py          # QSS 样式
```
