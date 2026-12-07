# meetnote-macos-python — macOS 桌面语音识别

基于 [FunASR](https://github.com/modelscope/FunASR) 的 macOS 桌面语音识别工具，使用 Python + PySide6 构建。

针对会议场景设计，采用「流式 VAD 切段 + 离线 ASR」架构：麦克风采集音频后由 fsmn-vad 实时切分语音段，逐段调用 SeACo-Paraformer 大模型完成整句识别，叠加 ct-punc 标点恢复、CAM++ 声纹说话人区分与拼音同音纠错。转写落盘为 JSON + Markdown，可选调用本地或远程模型生成会议纪要。默认纯本地运行，数据不出本机。

## 核心特性

- **实时转写**：说完一句约 1–2s 出整句；同一说话人相邻语句自动合并为一条，时间戳取**音频时间轴**（不是识别完成时刻），识别排队滞后也不会漂移
- **段模型驱动**：结果区、导出、纪要全部由会话的段模型生成；长会议渲染有上限，但导出永远是完整内容
- **增量落盘**：每段识别完就写 `<录音名>.json` + `.md`（原子替换），崩溃最多丢最后一句
- **会议纪要（可选）**：一键调用 OpenAI 兼容接口按「结论 / 讨论要点 / 待办」起草纪要，可手改后再保存；内置**本机 Ollama**、**OpenCode Go**、自定义三个提供商，模型可下拉选择或「获取模型」在线拉取
- **说话人区分**：CAM++ 声纹识别标注 Speaker0 / Speaker1 …，重命名会回填历史行，名字跨会话记住
- **关键词热词**：SeACo 原生热词 + 拼音同音纠错双重保障，同音字自动纠正（如「寅子」纠正「银子」）
- **多种模式**：实时识别 / 仅录音 / 录音结束后识别 / 音频文件转写
- **抗压与可见性**：识别积压会显示待识别段数、上限丢弃最旧段并提示，单段耗时过长会告警，随时可「取消转写」
- **设备韧性**：设备热插拔自动刷新（只在列表真的变化时重建），目标设备打不开时回退系统默认并提示；采集溢出、文件写入失败都会上报
- **结果管理**：导出 Markdown / TXT、复制到剪贴板、录音自动保存同名 `.txt` 转写稿

## 环境要求

- macOS（Apple Silicon / Intel）
- Python 3.10–3.12（3.13+ 暂不推荐：torch/funasr 兼容性未验证）

## 快速开始

用项目内虚拟环境，不依赖 conda：

```bash
# 1. 创建虚拟环境（uv 或标准库皆可）
uv venv .venv --python 3.12          # 或：python3 -m venv .venv

# 2. 安装依赖
uv pip install --python .venv/bin/python -r requirements.txt
# 没有 uv 时：.venv/bin/python -m pip install -r requirements.txt

# 3. 启动应用
.venv/bin/python run.py
```

首次启动会从 ModelScope 自动下载模型（约 1.3GB）到 `models/` 目录，请保持网络通畅。所有模型在后台线程加载，主 ASR 就绪即可录音，其余模型继续后台加载；标点模型还没就绪时会以无标点模式录音并提示。

## 使用说明

1. **选择输入设备**：从下拉框选择麦克风（自动记忆上次选择；设备不在时回退系统默认）
2. **录音识别**：点击「开始录音」→ 说话 → 点击「停止」；「实时识别」模式下同说话人相邻语句自动合并
3. **文件识别**：点击「选择文件」识别音频文件（后台执行，带进度条），结果带 `[mm:ss] 说话人` 标注
4. **关键词热词**：点击「关键词」添加自定义词汇（人名、专业术语等），ASR 自动纠正同音错误；跨会话保存
5. **声纹识别**：录音与文件识别均会自动区分不同说话人，点击「说话人」可重命名（历史行会同步更新）
6. **导出结果**：点击「导出 Markdown」得到带日期、时长、识别引擎、逐段转写的稿件；「导出 TXT」为纯文本；「复制文本」到剪贴板
7. **生成纪要**：点击「生成纪要」→ 选提供商（本机 Ollama / OpenCode Go / 自定义）→ 选或拉取模型 → 生成，结果可直接编辑并保存
   - 本机 Ollama：接口地址 `http://127.0.0.1:11434/v1`，无需 API Key
   - OpenCode Go：接口地址 `https://opencode.ai/zen/go/v1`；API Key 可留空，按「界面填写 → 环境变量 `OPENCODE_API_KEY` → opencode CLI 登录凭据（`~/.local/share/opencode/auth.json`）」的顺序自动找；下拉框内置走 `/chat/completions` 的模型，点「获取模型」拉线上列表（自动剔除只支持 anthropic/responses 协议的模型）。注意模型列表接口是公开的，「获取模型」成功不代表凭据有效，凭据问题会在生成时以 401 提示
8. **取消转写**：录音结束后若还有排队音频，点「取消转写」丢弃未识别的段，已识别内容保留

## 架构

```
麦克风 → RecordingThread(16kHz 直采/重采样，流式写 WAV)
  → 主线程 buffer → QTimer 200ms → VadWorker.feed()
  → fsmn-vad 流式切段 → segment_ready(段音频, 起点秒, 终点秒)
  → AsrQueue（单工作线程，积压上限 + 耗时告警）
      → SeACo.generate(hotword=关键词) → ct-punc → 拼音纠错 → CAM++ 声纹
  → Session.add_segment（按音频时间轴合并同说话人相邻段）
  → 结果区重绘（节流 250ms） / 增量 JSON+Markdown 落盘 / 导出 / 纪要
```

| 模块 | 职责 |
|------|------|
| `run.py` | 入口（MPS/CPU 环境变量 + QApplication） |
| `app/main_window.py` | 主窗口：录音、批量识别、会话渲染、导出与纪要入口 |
| `app/model_loader.py` | 后台逐个预热 4 个模型（ASR 主模型失败时回退 Paraformer-zh） |
| `app/stream_worker.py` | fsmn-vad 流式切段（滚动缓冲、超长段保护、防重叠 padding） |
| `app/asr_queue.py` | 串行识别队列（背压、丢弃最旧、耗时告警、取消） |
| `app/transcribe.py` | 统一离线管道（VAD + SeACo + 标点，模型调用经全局串行锁） |
| `app/transcript.py` | 会话/段模型：合并规则、Markdown 导出、原子落盘 |
| `app/file_worker.py` | 后台文件/批量转写（逐段发信号，带进度与取消） |
| `app/speaker_manager.py` | CAM++ 声纹识别（192 维嵌入 + 软更新，显示名持久化） |
| `app/minutes.py` | 会议纪要生成（OpenAI 兼容 /chat/completions；内置 Ollama / OpenCode Go / 自定义） |
| `app/pinyin_utils.py` | 拼音关键词同音纠错 |
| `app/audio_capture.py` | 麦克风采集（16kHz 直采 / 重采样，流式落盘，状态告警） |
| `app/file_handler.py` | 音频文件加载 |
| `app/config.py` | 配置持久化（原子写 + 字段校验） |

## 模型

| 模型 | 用途 | 大小 |
|------|------|------|
| fsmn-vad | 语音活动检测（流式切段） | ~10MB |
| SeACo-Paraformer-large | 中文语音识别（离线大模型 + 热词） | ~800MB |
| ct-punc-c | 标点恢复（`FUNASR_PUNC_MODEL` 可切回 cn-en large） | ~300MB |
| CAM++ (speech_campplus) | 声纹识别 | ~27MB |

## 测试

回归测试用假模型驱动切段与识别队列，**不需要真模型、真麦克风**：

```bash
.venv/bin/python -m unittest discover -s tests   # 需要 PySide6 / numpy / scipy / sounddevice 等运行依赖
```

覆盖：段合并与导出、按相邻段间隔裁剪的 padding（相邻段音频绝不重叠）、配置校验与原子写、
纪要接口（本地起假 OpenAI 兼容服务）、识别队列背压/取消/在途计数、文件转写逐段信号、
VadWorker 切段与停止冲刷、主窗口「段 → 视图 / 导出 / 落盘」链路。

## 打包成 macOS App

```bash
bash scripts/build_app.sh     # 产物：dist/FunASR.app（onedir，首次构建约 3–8 分钟）
open dist/FunASR.app
```

构建注意：PyInstaller 的分析阶段会把 funasr / modelscope / torch 真导入一遍，**峰值内存 8–12GB**，
跑之前建议关掉浏览器等重进程；脚本默认用 `ulimit -v` 把地址空间限到 8GB（超了就构建失败退出，
不会拖垮系统；要解除设 `FUNASR_BUILD_NO_LIMIT=1`），完整日志在 `build/pyinstaller.log`。

已处理的两个打包坑：① funasr 的 paraformer/seaco 用 `@torch.jit.script`，编译时要读 `.py` 源码，
冻结后模块只在 PYZ 里会报 `Expected a single top-level function` —— spec 里用
`collect_data_files(..., include_py_files=True)` 一并带上源码；② 窗口模式下 `sys.stdout` 是 `None`，
funasr/tqdm 打印会抛异常 —— `packaging/runtime_hook.py` 兜到 devnull。

- **模型不打包**：`models/` 有 2GB+ 权重，首次运行会下载到 `~/Library/Application Support/FunASR/models`。
  已有缓存时可以直接指过去：`FUNASR_MODELS=/path/to/models open dist/FunASR.app`
  （或 `ln -s /path/to/models "$HOME/Library/Application Support/FunASR/models"`）。
- **数据目录**：打包后录音、转写产物、配置、日志都在 `~/Library/Application Support/FunASR/{recordings,config,logs,models}`；
  用 `FUNASR_DATA_DIR` 可以整体换到别的位置。
- **麦克风权限**：应用包的 `Info.plist` 已带 `NSMicrophoneUsageDescription`，首次录音系统会弹权限；
  如果点了拒绝，去「系统设置 → 隐私与安全性 → 麦克风」重新勾上。
- **签名**：构建脚本做 ad-hoc 签名，本机双击可运行；拷到别的机器会被 Gatekeeper 拦
  （右键 →「打开」，或 `xattr -dr com.apple.quarantine dist/FunASR.app`）。正式分发需要 Developer ID 证书 + 公证。
- **环境变量**：从 Finder/Spotlight 启动的 App 不继承终端环境变量，纪要的 `OPENCODE_API_KEY` 需要在对话框里填一次（会随配置记住）。
- 源码运行方式（`python run.py`）与测试完全不受影响。

## 项目结构

```
meetnote-macos-python/
├── run.py                     # 启动入口
├── requirements.txt           # 依赖列表
├── .gitignore
├── models/                    # 模型文件（自动下载，不入库）
├── recordings/                # 录音与转写产物（.wav / .json / .md / .txt，不入库）
├── config/config.json         # 关键词/设备/模式/说话人名/纪要模型（不入库）
├── tests/                     # 回归测试（假模型，无需麦克风）
├── scripts/
│   ├── build_app.sh           # 打包 macOS App
│   └── make_icon.py           # SVG → .icns
├── packaging/runtime_hook.py  # 打包后 stdout/stderr 修正
├── FunASR.spec                # PyInstaller 配置（onedir + Info.plist）
├── app/
│   ├── paths.py               # 运行期路径（源码 / 打包后数据目录）
│   ├── main_window.py         # 主窗口 + 事件逻辑
│   ├── transcript.py          # 会话与段模型 + Markdown + 原子落盘
│   ├── asr_queue.py           # 串行识别队列（背压/耗时/取消）
│   ├── model_loader.py        # 后台模型预热（QThread，可取消）
│   ├── stream_worker.py       # VadWorker：fsmn-vad 流式切段
│   ├── transcribe.py          # 统一离线转写管道（VAD+SeACo+标点）
│   ├── file_worker.py         # 后台文件转写（QThread）
│   ├── speaker_manager.py     # 声纹识别（CAM++）
│   ├── minutes.py             # 会议纪要生成（OpenAI 兼容接口）
│   ├── pinyin_utils.py        # 拼音关键词纠错
│   ├── audio_capture.py       # 麦克风采集（QThread，流式写 WAV）
│   ├── file_handler.py        # 音频文件加载
│   ├── config.py              # 配置持久化（原子写 + 校验）
│   ├── dialogs.py             # 关键词/说话人/纪要对话框
│   ├── logger.py              # 日志（轮转）
│   └── ui/styles.py           # QSS 样式
```

## 数据与隐私

- 录音与转写默认全部在本机：`recordings/` 下保存 `.wav`、`.json`（段模型）、`.md`（可读稿件）与 `.txt`。
- 会议纪要功能只在点击「生成纪要」时把转写文本发给你填写的接口地址；默认指向本机 Ollama。
- OpenCode Go 的模型列表接口是公开的（「获取模型」只拉模型名，不发转写）；生成纪要时才需要凭据：界面填写、`OPENCODE_API_KEY` 环境变量、或 opencode CLI 的登录凭据都可以，填过一次后会随配置记住（也可以不填，让它读环境变量）。

  注意：从 Finder/Spotlight 启动的 GUI 程序不读 `~/.zshrc`，只在终端里启动（`.venv/bin/python run.py`）才继承 shell 的环境变量；否则请在对话框里填一次 Key。
- 关键词、设备、说话人命名、纪要模型配置保存在 `config/config.json`（已加入 `.gitignore`）。

## License

- 本项目代码：MIT License
- 使用的 FunASR 模型（SeACo-Paraformer / fsmn-vad / ct-punc / CAM++）：Apache License 2.0（见各模型仓库声明）
