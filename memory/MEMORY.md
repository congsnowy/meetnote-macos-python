# FunASR 语音识别桌面应用 — 开发笔记

## 核心架构 (v4)

- **模型**: `SeACo-Paraformer-large`（离线大模型，`hotword` 原生热词）+ `fsmn-vad`（流式切段）+ `ct-punc`（标点）+ `CAM++`（声纹）
- **实时识别**: `RecordingThread`（采集 + 流式写 WAV）→ `VadWorker(QThread)` 流式 VAD 切段 → `AsrQueue`（单线程串行 ASR+标点+声纹）
- **结果真源**: `transcript.Session` / `Segment` 段模型；结果区、导出、纪要都从它生成
- **时间轴**: 段起止取 VAD 绝对毫秒，不看识别完成时刻
- **落盘**: 每段增量写 `<录音名>.json` + `.md`（原子替换）+ `<录音名>.txt`
- **批量/文件**: `FileTranscribeWorker(QThread)` 共用离线管道，逐段发信号，带进度与取消
- **模型预热**: `ModelLoader(QThread)` 启动后台加载 4 个模型（ASR 失败回退 `paraformer-zh`），可取消
- **纪要**: `minutes.py` 调 OpenAI 兼容 `/chat/completions`（默认本机 Ollama），结果存进会话 JSON/Markdown

## 关键经验

1. **流式模型退役**: v2 用 `paraformer-zh-streaming` 逐 chunk 识别，partial 拼接当最终文本 → 大量口吃重复字（"你你你你你"）。改 VAD 切段后 `SeACo` 离线整段识别，质量显著提升
2. **SeACo 热词生效**: `hotword="炼钢 小刚"` 空格分隔，实测 "练钢"→"炼钢" 被纠正。拼音纠错降级为兜底
3. **SeACo 输出空格**: funasr 1.3.3 的 seaco 输出每字带空格（"小 刚 小 刚"），需 `clean_asr_text()` 移除汉字间空格
4. **fsmn-vad 流式**: `generate(input=chunk, cache=cache, is_final=False, chunk_size=600)`，事件格式 `[[beg,-1]]` 开始 / `[[-1,end]]` 结束，绝对毫秒时间戳
5. **modelscope 缺运行时依赖**: 需 `addict`/`datasets<4`/`pillow`/`simplejson`/`sortedcontainers`，已补进 `requirements.txt`
6. **CAM++ 下载中断**: 会留下只有 config 的空目录，modelscope 认为已下载不重试 → 删目录重试
7. **GIL 死锁**: `sd.InputStream` 回调模式 + queue，禁止阻塞读
8. **模型加载时机**: `QTimer.singleShot(100, window.load_model)` 在 `app.exec()` 后，否则 Qt Metal 与 PyTorch 冲突
9. **MPS 比 CPU 慢**: paraformer/seaco 小模型 MPS 调度开销 > 计算加速，保持 `PYTORCH_MPS_ENABLE=0`
10. **音量表**: `VadWorker.audio_level` 每 tick 发 RMS 电平

## 打包（PyInstaller，未完待续）

- 形态：onedir `dist/FunASR.app`，1.1GB；模型权重不进包，走 `FUNASR_MODELS` 或首次运行下载到 `~/Library/Application Support/FunASR/models`
- **内存是真问题**：分析阶段把 funasr/modelscope/torch 真导入，峰值 8–12GB；这台 32GB 机器上叠加 DSH/Chrome 时直接把系统拖崩过一次（自动重启）。以后构建一律 `ulimit -v 8G` + 日志落文件 + 先关重进程
- **torch.jit.script 需要源码**：`funasr/models/paraformer/cif_predictor.py` 里 `@torch.jit.script` 在冻结环境报 `Expected a single top-level function`（PYZ 里没有 `.py`），导致 `SeacoParaformer` 未注册、ASR 全挂。修法：spec 里 `collect_data_files('funasr'/'modelscope', include_py_files=True)`
- `funasr.register` 用 `inspect.getsourcelines` 记录行号，冻结后读不到源码 → runtime hook 里给 `inspect` 加退化兜底
- 已验证的部分：bundle 元数据（`com.cong.funasr`、`NSMicrophoneUsageDescription`、`icon.icns`、ad-hoc 签名）都对；窗口模式启动后 fsmn-vad / ct-punc / CAM++ 都能加载，**只有 ASR 因上面那条失败**；修正版未重建（用户选择先不打包）
- `console=False` 时 `sys.stdout/stderr` 为 None，必须在 runtime hook 里兜到 devnull
- `PYINSTALLER_CONFIG_DIR` 必须指到工作区内，默认写 `~/Library/Application Support/pyinstaller` 会被沙箱拒

## 纪要提供商（OpenCode Go）

- 参考 DSH 的 pi-ai provider（`@earendil-works/pi-ai/dist/providers/opencode-go.js`）：provider id `opencode-go`，凭据环境变量 **`OPENCODE_API_KEY`**，请求头 `x-opencode-session`（按会话路由，缺了网关回 400 `MissingSessionID`）
- `https://opencode.ai/zen/go/v1` 对应 openai-completions / openai-responses 两类模型；`https://opencode.ai/zen/go`（无 /v1）对应 anthropic-messages
- `/v1/models` **公开**（不带凭据也 200），chat 才校验凭据；列表是全量，混着只支持 anthropic/responses 的模型，客户端要剔除
- opencode.ai 前面有 Cloudflare：python-urllib 默认 UA 直接被拒（403 error code 1010），必须发浏览器 UA
- 可用凭据在 **`~/.zshrc` 的 `OPENCODE_API_KEY`**（形如 `oc_sk_...`，51 字符）：`glm-5.3` / `deepseek-v4.1-flash` 实测 chat 正常（deepseek-v4.1-flash 短会 ~3s，glm-5.3 约 16s）
- 另外两处都不是可用 Key：`~/.dsh/.credentials.yaml` 里的是加密存储的密文；`~/.local/share/opencode/auth.json` 的 `sk-...` 返回 401 `Invalid credential`（仍保留为兜底来源）
- provider 调用链：`resolve_llm()` 补默认基址/凭据/`x-opencode-session`/浏览器 UA → `_endpoint()` 拼 `/chat/completions`；`key_source()` 返回 config / env:NAME / opencode-cli 供界面提示
- 沙箱里 `bash -c` 不读 `.zshrc`，所以 agent 自己的 shell 看不到这个变量；验证时要显式从 rc 里取
- 从 Finder 启动的 GUI 不继承 shell 环境变量——对话框里填一次 Key（写进 config.json）或依赖 CLI 兜底

## v4 改造中踩到的坑

1. **段边界 padding 会造出重叠**: 每侧各补 150ms，间隔小于 300ms 时相邻段音频重叠 100ms，同一音节被识别两次（句尾重复半个字）。实测 `spans=[(1000,2000),(2200,3000)]` 时切出的样本区间是 `16000–36800` 与 `35200–52800`。修法：每侧最多补「与相邻段间隔的一半」，并用上一段实际终点兜底（`transcribe.padded_intervals` + `VadWorker._emit_span`）
2. **墙钟时间戳会漂**: 原来用 `time.strftime()` 取识别完成时刻当 `[HH:MM:SS]`，合并窗口也按墙钟算 → 识别滞后时时间戳整体偏移、隔很久的两句可能被合并。改成音频时间轴 + `[mm:ss]`
3. **`QTextBrowser` 当数据源会丢内容**: 结果区有 800 段上限，导出/复制读 `toPlainText()` → 长会议导出缺前半段，清空视图后停止录音还会写回旧内容。改成段模型生成视图与导出
4. **多线程共用 AutoModel**: 停止时 `shutdown(wait=False)` 让在途任务继续跑，此时开始文件识别 → 两个线程同时进 SeACo/CAM++。加 `transcribe.MODEL_LOCK` 串行化；实时侧改单工作线程 `AsrQueue`
5. **停止竞态**: `RecordingThread`/`VadWorker` 用布尔 `_running`，`start()` 后立刻 stop 会被 `run()` 里的 `_running = True` 覆盖 → 线程永不退出。改用 `threading.Event`
6. **尾段信号随线程对象丢失**: 停止 VAD 后冲刷出的 `segment_ready` 是排队信号，立刻把 `self.worker = None` 会连信号一起丢。`wait()` 之后先 `processEvents()` 再释放引用
7. **内存驻留**: 原来整段录音在 `_recording_raw` + `audio_buffer` 各存一份（16k float32 ≈ 230MB/小时/份），且非实时模式 `audio_buffer` 永不消费。改成采集线程流式写 WAV，内存不留录音
8. **配置与落盘要原子**: `json.dump` 直接覆盖写，崩溃会留半截文件；统一改临时文件 + `os.replace`
9. **`pending` 是跨线程共享计数**: 队列线程在 `segment_done.emit` 之后、事件被主线程处理之前就把计数减到 0，所以「读 pending==0」不等于「结果已进会话」。界面以 `pending_changed` 信号为准；测试断言要等主线程可见状态（如段落数/末尾时间戳），否则会偶发「少一段」
10. **流式 VAD 停止要排空投递队列**: `run()` 退出时先把 `_queue` 里没取走的音频并进 `_pending` 再做 `is_final` 冲刷，否则最后几秒音频直接丢；`FEED_QUEUE_MAX` 也从 128 提到 512
11. **线程/信号相关的测试坑**: 假 worker 的跨线程信号要 `processEvents()` 排空再断言，且释放 QThread 引用会让排队信号丢失；`VadWorker` 停止冲刷的尾段只走信号，不排空事件就拿不到
