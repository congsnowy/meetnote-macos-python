# FunASR — macOS 桌面语音识别

## 环境

不用 conda，项目内虚拟环境（`.venv/`，已加入 `.gitignore`）：

```bash
uv venv .venv --python 3.12            # 或 python3 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python run.py
```

Python 3.10–3.12；沙箱里跑 uv 要设 `UV_CACHE_DIR` 到工作区内（`~/.cache/uv` 不可写）。

## 关键设计决策

| 问题 | 结论 |
|------|------|
| MPS vs CPU | `PYTORCH_MPS_ENABLE=0` — paraformer/seaco 模型 MPS 调度开销反超计算加速，保持 CPU |
| ASR 线程模型 | `RecordingThread`（采集 + 流式写 WAV）→ `VadWorker`（VAD 切段）→ `AsrQueue`（**单工作线程**串行做 ASR+标点+声纹，带背压/耗时告警/取消）。主线程只做音频搬运、段模型合并与 UI 渲染 |
| 模型并发 | 所有模型调用都过 `transcribe.MODEL_LOCK`：实时队列、文件线程、声纹线程共享同一批 AutoModel/pipeline，FunASR 与 CAM++ 都不并发安全 |
| 结果真源 | 会话段模型（`transcript.Session` / `Segment`）是渲染/导出/纪要的唯一真源；**不要**把 `QTextBrowser` 的 HTML 当数据源 |
| 时间戳 | 用音频时间轴（VAD 毫秒 → `segment.start`），不是识别完成时刻；合并窗口也按音频间隔算，识别滞后不影响时间戳与合并 |
| 段边界 padding | 每侧最多 150ms，且不超过与相邻段间隔的一半（`transcribe.padded_intervals`）；`VadWorker` 用「上一段实际终点」再兜底一次，保证相邻段切出的音频不重叠（否则同一音节被识别两次） |
| 音频驻留 | 采集线程把音频流式写进 WAV，内存里不留整段录音；「录音结束后识别」从 WAV 读回 |
| 落盘 | 每段识别完就增量写 `<录音名>.json` + `.md`（临时文件 + 原子替换）+ 同名 `.txt`，崩溃最多丢最后一句 |
| 停止竞态 | `RecordingThread`/`VadWorker` 的停止用 `threading.Event`：`start()` 后立刻 stop 也要生效（不要用布尔量，`run()` 里的 `_running = True` 会覆盖） |
| 尾段信号 | 停止 VAD 后先 `QApplication.processEvents()` 再丢线程引用，否则冲刷出的尾段 `segment_ready` 会随 QThread 回收一起丢失 |
| VAD | **fsmn-vad 流式切段**（`VAD_CHUNK_MS=600`，cache + is_final），替代 RMS 能量检测 |
| ASR 模型 | **SeACo-Paraformer**（离线大模型），每段完整识别。`hotword` 参数原生注入关键词 |
| 无逐字预览 | 去掉 `paraformer-zh-streaming`（-800MB 内存），说完一句后约 1-2s 出整句 |
| 音频采样率 | `RecordingThread` 优先以 16kHz 直采（CoreAudio 系统重采样），失败回退设备原生率 + `scipy.resample_poly`；淘汰 `np.interp` 线性插值 |
| SeACo 输出清理 | funasr 1.3.3 的 seaco 输出每字带空格 → `transcribe.clean_asr_text()` 移除汉字间空格 |
| GIL 死锁防御 | `sd.InputStream` 用回调模式 + `queue.Queue`，禁止阻塞读 |
| 模型加载时机 | 必须在 `QTimer.singleShot(100, window.load_model)`，在 `app.exec()` 之后，否则 Qt Metal 与 PyTorch 初始化冲突 |
| 模型预热 | 启动后 `ModelLoader(QThread)` 后台逐个加载 fsmn-vad → SeACo → ct-punc → CAM++，主 ASR 就绪即可录音，其余继续后台加载 |
| 模型按需加载 | 仅录音模式只加载 VAD；切到识别模式或开始识别时 `ModelRuntime.ensure_recognition_loaded()` 补齐 ASR/标点/声纹。标点默认 `ct-punc-c`（~300MB），`FUNASR_PUNC_MODEL` 可切回 `ct-punc` |
| 关键词 | SeACo `hotword`（原生热词）为主 + `pinyin_utils` 拼音同音纠错兜底，持久化到 `config/config.json` |
| 纪要提供商 | `minutes.PROVIDERS`：`ollama`（默认，本机）/ `opencode-go` / `custom`。OpenCode Go = `https://opencode.ai/zen/go/v1`，chat 必须带 `x-opencode-session` 头（缺了网关直接 400 MissingSessionID） |
| 凭据来源 | `minutes.effective_api_key()`：配置 `llm.api_key` → 环境变量 `OPENCODE_API_KEY` / `OPENCODE_GO_API_KEY` → opencode CLI 的 `~/.local/share/opencode/auth.json`（`opencode-go.key`，可用 `OPENCODE_AUTH_FILE` 覆盖路径）。`key_source()` 给界面显示来源 |
| 网关 UA | opencode.ai 前面的 Cloudflare 会拦 python-urllib 默认 UA（403 error code 1010），`minutes` 固定发浏览器 UA + `Accept: application/json` |
| 模型目录 | OpenCode Go 的 `/v1/models` 是全量（含只支持 anthropic-messages / openai-responses 的模型）；`UNSUPPORTED_MODELS` 里剔除这些，`CATALOGS` 存内置推荐（目录内模型排在前面） |
| 打包形态 | `scripts/build_app.sh` → PyInstaller **onedir** `dist/FunASR.app`（onefile 每次启动都要解压 torch，太慢）；模型权重不进包 |
| 打包路径 | `app/paths.py` 统一路径：非 frozen 用项目目录，frozen 时数据落 `~/Library/Application Support/FunASR`、资源取 `sys._MEIPASS/resources`；`FUNASR_DATA_DIR` / `FUNASR_MODELS` 可覆盖 |
| PyInstaller 缓存 | 必须 `export PYINSTALLER_CONFIG_DIR="$PWD/build/pyinstaller-config"`，默认写 `~/Library/Application Support/pyinstaller` 在沙箱里会被拒（PermissionError） |
| 窗口模式 stdout | `console=False` 时 `sys.stdout/stderr` 是 None，funasr/tqdm 打印会抛异常 → `packaging/runtime_hook.py` 兜到 devnull |
| 麦克风权限 | 应用包 `Info.plist` 必须带 `NSMicrophoneUsageDescription`，否则打包后采集被系统直接拒绝 |
| 打包内存 | 分析阶段真导入 funasr/modelscope/torch，峰值 8–12GB；`build_app.sh` 默认 `ulimit -v 8G` 兜底（`FUNASR_BUILD_NO_LIMIT=1` 解除），日志落 `build/pyinstaller.log`。注意 torch 的导入会吃掉大量内存，别在打包时并发跑其他重任务 |
| torch.jit 与冻结 | funasr `paraformer/cif_predictor.py` 用 `@torch.jit.script`，编译要读源文件；冻结后只有 `.pyc` 会报 `Expected a single top-level function` → spec 里 `collect_data_files(..., include_py_files=True)` 把 funasr/modelscope 的 `.py` 一起带上；同时 `packaging/runtime_hook.py` 给 `inspect.getsourcelines` 加了退化兜底（funasr.register 记录源码行号用） |

## 架构速览

- `run.py` — 入口，设置 MPS/CPU env vars，初始化 QApplication
- `app/main_window.py` — 主窗口 UI + 事件逻辑（录音/文件识别/会话渲染/导出/纪要）；状态与线程委托给下面的控制器
- `app/session_store.py` — 会话集合、当前实时会话、自动保存定时器与 JSON/Markdown/TXT 落盘
- `app/recording_controller.py` — 录音生命周期：采集线程 + 流式 VAD 线程 + 音频缓冲
- `app/transcription_controller.py` — 识别运行时：串行队列与文件/批量线程的装配、信号路由与收尾
- `app/lifecycle.py` — 运行中 QThread 的保活（超时脱离父对象，避免 Qt abort）
- `app/rendering.py` — 结果区 HTML 渲染（纯函数）
- `app/transcript.py` — 会话与段模型（合并规则、Markdown/TXT 导出、原子落盘）
- `app/asr_queue.py` — 实时串行识别队列（积压上限 24 段、丢最旧、45s 耗时告警、取消）
- `app/model_runtime.py` — 模型运行时：持有 ASR/VAD/标点/声纹实例，编排后台预热与就绪/失败/缺失上报
- `app/model_loader.py` — `ModelLoader(QThread)` 后台预热 4 个模型（ASR 失败回退 `paraformer-zh`），逐个 `model_ready` 上报，支持 `cancel()`
- `app/stream_worker.py` — `VadWorker(QThread)`，fsmn-vad 流式切段，滚动音频缓冲（70s），`segment_ready(音频, 起点秒, 终点秒)`，防止相邻段重叠
- `app/transcribe.py` — 统一离线转写管道：`transcribe_audio()`（VAD 切段 + SeACo 逐段）+ `clean_asr_text()` + `apply_punctuation()`
- `app/file_worker.py` — `FileTranscribeWorker(QThread)` 后台转写（文件/录音结束后识别共用），逐段发 `segment` 信号 + 进度/取消
- `app/speaker_manager.py` — CAM++ 声纹识别（192 维嵌入 + 非线性软更新），按需加载，降级容错
- `app/pinyin_utils.py` — 拼音关键词纠错引擎，滑动窗口匹配同音字并替换
- `app/audio_capture.py` — 设备枚举 + `RecordingThread(QThread)`，回调 + 有界 queue，16kHz 直采/重采样，流式写 WAV，PortAudio 状态与设备回退上报
- `app/paths.py` — 运行期路径解析（源码 vs 打包、数据目录、`FUNASR_MODELS`/`FUNASR_DATA_DIR` 覆盖）
- `app/config.py` — 关键词/设备/模式/说话人命名/纪要模型持久化（原子写 + 字段校验）
- `app/minutes.py` — 会议纪要生成（OpenAI 兼容 `/chat/completions`；提供商：Ollama / OpenCode Go / 自定义，含模型列表拉取）
- `app/dialogs.py` — 关键词管理 / 说话人命名 / 会议纪要对话框
- `app/file_handler.py` — `read_audio_file()` 重采样到 16kHz
- `app/ui/main_window_ui.py` — MainWindow 的控件树、布局与定时器装配
- `resources/icon.svg` — 窗口图标

## 实时转写数据流（会议场景）

```
麦克风 → RecordingThread(16kHz，流式写 WAV) → 主线程 buffer → QTimer 200ms → VadWorker.feed()
  → fsmn-vad 流式检测到段结束 → segment_ready(段音频, 起点秒, 终点秒)
  → AsrQueue(单线程) → SeACo.generate(hotword=关键词) → ct-punc → 拼音纠错 → CAM++ 声纹
  → Session.add_segment(按音频时间轴合并同说话人相邻段)
  → 结果区重绘(250ms 节流) + 增量 JSON/Markdown 落盘
```

## 命令

```bash
# 启动
.venv/bin/python run.py

# 回归测试（假模型，不需要真模型与麦克风）
.venv/bin/python -m unittest discover -s tests

# 打包 macOS App（产物 dist/FunASR.app；模型不打包）
bash scripts/build_app.sh
```

## 环境变量

- `MODELSCOPE_CACHE` → `models/`（`main_window.load_model()` 内部设置）
- `HF_ENDPOINT` → `https://hf-mirror.com`（同上）
- `PYTORCH_MPS_ENABLE=0`（`run.py` 中设置，必要时也可命令行覆盖）

## 重要路径

- `models/` — 模型缓存（`.gitignore`），首次运行自动下载（SeACo ~950MB + punc ~300MB + CAM++ ~27MB + VAD 小）
- `recordings/` — 录音与转写产物（`.gitignore`）：`.wav`、`.json`（段模型）、`.md`（可读稿件）、同名 `.txt`
- `config/config.json` — 关键词/设备/模式/说话人命名/纪要模型（`llm.provider` + `base_url` + `model` + `api_key`，`.gitignore`）
- `tests/` — 回归测试（`unittest`，假模型驱动）
- `memory/MEMORY.md` — 开发笔记

## 风格约定

- 注释用中文，必要时才写
- `PySide6` + Fusion style，QSS 集中在 `app/ui/styles.py`
- 音频一律 16kHz mono float32

## 注意事项

- Python 3.10–3.12（venv 隔离），不要用 3.13+
- `sounddevice` 设备 index 在不同 macOS 版本间不固定，必须动态枚举
- **modelscope 运行时缺依赖**：`requirements.txt` 已补 `addict`/`datasets<4`/`pillow`/`simplejson`/`sortedcontainers`，若遇 `ModuleNotFoundError` 优先检查是否漏装
- CAM++ 首次运行自动下载 `campplus_cn_common.bin`（~27MB，后台线程执行不卡 UI）；下载中断会留下不完整目录，需删除后重试
- SeACo `hotword` 参数用空格分隔关键词（`"炼钢 小刚"`），由 `transcribe.hotword_string()` 从关键词集合生成
- 渲染上限 `MAX_RENDER_SEGMENTS=2000` 只影响显示，导出/落盘始终是全量（曾因导出读 `QTextBrowser` 文本导致长会议丢前半段）
- 写代码注释不写溯源式叙述（"复现某文件""参考某实现"），只描述接口契约与行为
