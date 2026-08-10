import os
import time
import threading
import html
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import sounddevice as sd
import soundfile as sf
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStatusBar,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .audio_capture import RecordingThread, list_input_devices
from .config import AppConfig
from .dialogs import KeywordDialog, SpeakerRenameDialog
from .file_handler import SUPPORTED_FORMATS
from .file_worker import FileTranscribeWorker
from .model_loader import ModelLoader
from .pinyin_utils import PinyinCorrector
from .speaker_manager import SpeakerManager
from .stream_worker import VadWorker
from .transcribe import (
    apply_punctuation,
    hotword_string,
    join_segment_texts,
    transcribe_segment,
)
from .ui.styles import MAIN_STYLE
from .logger import logger

STREAM_INTERVAL_MS = 200
RECORDER_STOP_TIMEOUT = 1000
# 结果区段落上限，超出删除最早块，防止超长会议 HTML 无限膨胀
MAX_RESULT_BLOCKS = 800
# 同一说话人相邻段的合并时间窗（秒）：间隔更短则拼接到同一条结果
MERGE_INTERVAL_S = 5.0


class MainWindow(QMainWindow):
    commit_html = Signal(str, bool)   # (html, merge) — merge=True 表示替换结果区最后一块

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FunASR 语音识别")
        self.resize(720, 600)
        self.setStyleSheet(MAIN_STYLE)

        self.config = AppConfig()

        # 模型（后台线程逐步就绪）
        self.asr_model = None
        self.vad_model = None
        self.punc_model = None
        self.speaker_mgr = None
        self.model_loader = None

        self.recorder = None
        self.recording = False
        self._rec_mode = None              # 启动录音时记录的模式，停止时以此为准（避免录音中切换模式）
        self.audio_buffer = []
        self.device_sr = 16000
        self.worker = None
        self._recording_raw = []
        self.pinyin_ckr = PinyinCorrector()
        self._commit_executor = None
        self.file_worker = None
        self._session_lines = []           # 本次实时会话的纯文本行（供停止时写同名 txt）
        self._session_ctx = None           # 会话合并上下文（last_label/last_ts/last_text/last_html）

        # 恢复持久化关键词
        for kw in self.config.keywords:
            self.pinyin_ckr.add_keyword(kw)

        self.commit_html.connect(self._on_commit_html)

        self.recordings_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "recordings"
        )
        os.makedirs(self.recordings_dir, exist_ok=True)

        icon_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "resources",
            "icon.svg",
        )
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        self._build_ui()

    # ================= UI 构建 =================

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(16, 12, 16, 8)
        layout.setSpacing(10)

        input_group = QGroupBox("音频输入")
        input_layout = QHBoxLayout(input_group)

        self.device_combo = QComboBox()
        self.device_combo.setMinimumWidth(260)
        input_layout.addWidget(self.device_combo)

        self.btn_record = QPushButton("开始录音")
        input_layout.addWidget(self.btn_record)

        self.btn_stop = QPushButton("停止")
        self.btn_stop.setObjectName("btnStop")
        self.btn_stop.setEnabled(False)
        input_layout.addWidget(self.btn_stop)

        self.btn_file = QPushButton("选择文件")
        self.btn_file.setObjectName("btnSecondary")
        input_layout.addWidget(self.btn_file)

        layout.addWidget(input_group)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("模式:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["实时识别", "仅录音", "录音结束后识别"])
        self.mode_combo.setMinimumWidth(160)
        mode_row.addWidget(self.mode_combo)
        mode_row.addStretch()

        # 麦克风电平表
        mode_row.addWidget(QLabel("音量:"))
        self.level_bar = QProgressBar()
        self.level_bar.setRange(0, 100)
        self.level_bar.setValue(0)
        self.level_bar.setFixedWidth(90)
        self.level_bar.setTextVisible(False)
        mode_row.addWidget(self.level_bar)
        layout.addLayout(mode_row)

        self.stream_label = QLabel("· 等待语音")
        self.stream_label.setWordWrap(True)
        self.stream_label.setVisible(False)
        self.stream_label.setStyleSheet(
            "color: #007AFF; font-size: 13px; padding: 4px 8px; "
            "background: rgba(0,122,255,0.08); border-radius: 4px;"
        )
        layout.addWidget(self.stream_label)

        self.result_browser = QTextBrowser()
        self.result_browser.setPlaceholderText("识别结果将显示在这里…")
        layout.addWidget(self.result_browser, stretch=1)

        btn_layout = QHBoxLayout()
        self.btn_export = QPushButton("导出 TXT")
        self.btn_export.setObjectName("btnSecondary")
        btn_layout.addWidget(self.btn_export)

        self.btn_copy = QPushButton("复制文本")
        self.btn_copy.setObjectName("btnSecondary")
        btn_layout.addWidget(self.btn_copy)

        self.btn_clear = QPushButton("清空结果")
        self.btn_clear.setObjectName("btnSecondary")
        btn_layout.addWidget(self.btn_clear)

        self.btn_keywords = QPushButton("关键词")
        self.btn_keywords.setObjectName("btnSecondary")
        btn_layout.addWidget(self.btn_keywords)

        self.btn_speakers = QPushButton("说话人")
        self.btn_speakers.setObjectName("btnSecondary")
        btn_layout.addWidget(self.btn_speakers)

        btn_layout.addStretch()

        self.btn_open_recordings = QPushButton("录音文件夹")
        self.btn_open_recordings.setObjectName("btnSecondary")
        btn_layout.addWidget(self.btn_open_recordings)

        layout.addLayout(btn_layout)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_label = QLabel("就绪")
        self.status_bar.addWidget(self.status_label, 1)

        self.status_timer = QTimer()
        self.status_timer.timeout.connect(self._refresh_devices)

        self.stream_timer = QTimer()
        self.stream_timer.timeout.connect(self._stream_tick)

        self.btn_record.clicked.connect(self._start_recording)
        self.btn_stop.clicked.connect(self._stop_recording)
        self.btn_file.clicked.connect(self._select_file)
        self.btn_export.clicked.connect(self._export_txt)
        self.btn_copy.clicked.connect(self._copy_text)
        self.btn_clear.clicked.connect(self._clear_result)
        self.btn_keywords.clicked.connect(self._manage_keywords)
        self.btn_speakers.clicked.connect(self._manage_speakers)
        self.btn_open_recordings.clicked.connect(self._open_recordings_folder)

        self.mode_combo.setCurrentText(self.config.mode)
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)

        self._refresh_devices()
        if self.config.device_index is not None:
            idx = self.device_combo.findData(self.config.device_index)
            if idx >= 0:
                self.device_combo.setCurrentIndex(idx)

    # ================= 模型加载 =================

    def load_model(self):
        logger.info("=== 应用启动 ===")
        t0 = time.time()
        self._model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
        os.makedirs(self._model_dir, exist_ok=True)
        os.environ["MODELSCOPE_CACHE"] = self._model_dir
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

        self.progress_bar.setVisible(True)
        self.progress_bar.setMaximum(0)
        self.progress_bar.setValue(0)
        self.status_label.setText("正在加载模型…")
        QApplication.processEvents()

        self.model_loader = ModelLoader(self._model_dir, parent=self)
        self.model_loader.model_ready.connect(self._on_model_ready)
        self.model_loader.status.connect(lambda s: self.status_label.setText(s))
        self.model_loader.failed.connect(self._on_model_failed)
        self.model_loader.finished.connect(self._on_models_finished)
        self.model_loader.start()

    def _on_model_ready(self, name, model):
        if name == "vad":
            self.vad_model = model
        elif name == "asr":
            self.asr_model = model
            self.progress_bar.setMaximum(100)
            self.progress_bar.setValue(100)
            self.progress_bar.setVisible(False)
            self.status_label.setText("模型加载完成 — 选择设备后点击「开始录音」")
            self.status_timer.start(5000)
            QApplication.processEvents()
        elif name == "punc":
            self.punc_model = model
        elif name == "speaker":
            # 若录音期间已创建了一个未加载的 SpeakerManager，先清理其临时目录
            if self.speaker_mgr is not None and not self.speaker_mgr.is_available:
                try:
                    self.speaker_mgr.cleanup()
                except Exception:
                    pass
            self.speaker_mgr = model

    def _on_model_failed(self, name, exc):
        logger.error("模型 %s 加载失败（降级）: %s", name, exc)

    def _on_models_finished(self):
        missing = []
        if self.vad_model is None:
            missing.append("语音检测")
        if self.asr_model is None:
            missing.append("语音识别")
        if missing:
            self.status_label.setText("核心模型加载失败，录音不可用")
            QMessageBox.critical(self, "模型加载失败", f"以下模型加载失败：\n{'、'.join(missing)}")

    # ================= 设备 =================

    def _refresh_devices(self):
        # 录音中不刷新设备列表，避免查询干扰采集
        if self.recording:
            return
        current = self.device_combo.currentData()
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        devices = list_input_devices()
        if not devices:
            self.device_combo.addItem("未检测到输入设备", -1)
        else:
            for dev in devices:
                label = (
                    f"{dev['index']}: {dev['name']} "
                    f"({dev['channels']}ch, {dev['samplerate']}Hz)"
                )
                self.device_combo.addItem(label, dev["index"])
            if current is not None:
                idx = self.device_combo.findData(current)
                if idx >= 0:
                    self.device_combo.setCurrentIndex(idx)
        self.device_combo.blockSignals(False)

    def _on_mode_changed(self, mode):
        self.config.set_mode(mode)

    # ================= 录音 =================

    def _start_recording(self):
        device_idx = self.device_combo.currentData()
        if device_idx is None or device_idx == -1:
            QMessageBox.warning(self, "提示", "请先选择音频输入设备")
            return

        mode = self.mode_combo.currentText()
        need_model = mode != "仅录音"

        # 识别类模式需要 ASR + VAD + 标点三模型就绪，否则输出无标点
        if need_model and (
            self.asr_model is None
            or self.vad_model is None
            or self.punc_model is None
        ):
            QMessageBox.warning(self, "提示", "模型尚未加载完成，请稍候")
            return

        self._rec_mode = mode
        self.audio_buffer = []
        self.recording = True
        self._recording_raw = []
        self._session_lines = []
        self._session_ctx = {
            "label": None, "ts": None, "text": "", "html": "",
        }

        # 记住本次设备，下次启动自动恢复
        self.config.set_device(device_idx)

        dev_info = sd.query_devices(device_idx)
        self.device_sr = int(dev_info["default_samplerate"])

        self.stream_label.clear()
        self.stream_label.setVisible(False)

        if mode == "实时识别":
            if self.speaker_mgr is None:
                # CAM++ 由后台 loader 加载；未就绪则本会话不做声纹（不阻塞 UI）
                self.speaker_mgr = SpeakerManager(model_dir=self._model_dir)
            self._commit_executor = ThreadPoolExecutor(max_workers=1)

            self.worker = VadWorker(self.vad_model, sample_rate=16000, parent=self)
            self.worker.segment_ready.connect(self._on_segment_ready)
            self.worker.vad_changed.connect(self._on_vad_changed)
            self.worker.audio_level.connect(self._on_audio_level)
            self.worker.start()

            self.stream_label.setVisible(True)
            self.stream_label.setText("· 等待语音")
            self.stream_timer.start(STREAM_INTERVAL_MS)

        elif mode == "录音结束后识别":
            if self.speaker_mgr is None:
                self.speaker_mgr = SpeakerManager(model_dir=self._model_dir)

        self.recorder = RecordingThread(device_idx, parent=self)
        self.recorder.chunk_ready.connect(self._on_audio_chunk)
        self.recorder.error.connect(self._on_recorder_error)
        self.recorder.start()
        self._rec_start_time = time.time()

        logger.info(
            "录音开始 | 模式=%s | 设备=%d (%s) | 采样率=%d",
            mode, device_idx, dev_info["name"], self.device_sr,
        )

        self.btn_record.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_file.setEnabled(False)
        self.status_label.setText(f"录音中（{mode}）")

    def _on_audio_chunk(self, audio: np.ndarray):
        # RecordingThread 已统一输出 16kHz
        self.audio_buffer.append(audio)
        self._recording_raw.append(audio)

    def _on_recorder_error(self, msg: str):
        self.recording = False
        self._rec_mode = None
        if self.worker:
            try:
                self.worker.request_stop()
                self.worker.wait(2000)
            except Exception:
                pass
            self.worker = None
        if self._commit_executor:
            self._commit_executor.shutdown(wait=False)
            self._commit_executor = None
        self.stream_timer.stop()
        self.stream_label.setVisible(False)
        self.btn_record.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_file.setEnabled(True)
        self.level_bar.setValue(0)
        logger.error("录音设备错误: %s", msg)
        QMessageBox.critical(self, "录音失败", msg)
        self.status_label.setText("录音失败")

    def _stream_tick(self):
        if self.worker is None or not self.worker.isRunning():
            return
        if not self.audio_buffer:
            return
        new_chunks = list(self.audio_buffer)
        self.audio_buffer.clear()
        audio = np.concatenate(new_chunks)
        self.worker.feed(audio)

    # ================= VadWorker 信号 =================

    def _on_vad_changed(self, active: bool):
        if not self.recording:
            return
        if active:
            self.stream_label.setText("● 检测到语音")
        else:
            self.stream_label.setText("· 等待语音")

    def _on_audio_level(self, level: float):
        self.level_bar.setValue(int(level * 100))

    def _on_segment_ready(self, audio_seg: np.ndarray):
        if self._commit_executor:
            # 绑定所属会话的 lines/ctx 引用，避免下一会话开始后任务读到新列表
            self._commit_executor.submit(
                self._commit_task, audio_seg, self._session_lines, self._session_ctx
            )

    # ================= 提交管线（实时识别） =================

    def _hotwords(self):
        return hotword_string(self.pinyin_ckr.snapshot())

    def _commit_task(self, audio_seg: np.ndarray, session_lines: list, ctx: dict):
        """后台线程：段音频 → SeACo 识别 → 标点 → 拼音纠错 → 声纹 → HTML。
        相邻同说话人段（间隔 < MERGE_INTERVAL_S）合并为同一条结果。"""
        if self.asr_model is None:
            return
        text = transcribe_segment(self.asr_model, audio_seg, self._hotwords())
        if not text:
            return

        # 标点
        text = apply_punctuation(self.punc_model, text)

        # 拼音关键词纠错（SeACo 热词已尽力，兜底同音纠正）
        if self.pinyin_ckr.snapshot():
            text, corrections = self.pinyin_ckr.correct(text)
            for orig, corr in corrections:
                logger.info("关键词纠正: %s → %s", orig, corr)

        # 声纹识别
        speaker_label = None
        mgr = self.speaker_mgr
        if mgr and mgr.is_available and len(audio_seg) >= int(16000 * 0.8):
            speaker_label = mgr.detect_speaker(audio_seg)
            mgr.current_label = speaker_label
            mgr.add_audio_duration(len(audio_seg) / 16000)
        elif mgr and mgr.is_available:
            speaker_label = mgr.current_label

        now = time.time()
        # 是否合并到上一条：说话人相同 + 间隔在合并窗口内
        merge = (
            ctx["ts"] is not None
            and speaker_label == ctx["label"]
            and now - ctx["ts"] < MERGE_INTERVAL_S
        )

        if merge:
            # 拼接文本与 HTML，保留块首时间戳
            ctx["text"] = join_segment_texts(ctx["text"], text)
            ctx["ts"] = now   # 更新到最新一句：间隔按相邻两句算，ts_str 仍为块首
            if speaker_label and mgr:
                display = mgr.get_display_name(speaker_label)
                ctx["html"] = (
                    f"<p><b>[{ctx['ts_str']}]</b> "
                    f"<span style='color:#34c759'>{display}</span> {ctx['text']}</p>"
                )
                ctx["line"] = f"[{ctx['ts_str']}] {display} {ctx['text']}"
            else:
                ctx["html"] = f"<p><b>[{ctx['ts_str']}]</b> {ctx['text']}</p>"
                ctx["line"] = f"[{ctx['ts_str']}] {ctx['text']}"
            session_lines[-1] = ctx["line"]
            self.commit_html.emit(ctx["html"], True)
            return

        # 不合并：新起一条
        timestamp = time.strftime("%H:%M:%S")
        logger.info("Commit: %s", text[:100])
        if speaker_label and mgr:
            display = mgr.get_display_name(speaker_label)
            html = (
                f"<p><b>[{timestamp}]</b> "
                f"<span style='color:#34c759'>{display}</span> {text}</p>"
            )
            line = f"[{timestamp}] {display} {text}"
        else:
            html = f"<p><b>[{timestamp}]</b> {text}</p>"
            line = f"[{timestamp}] {text}"

        ctx.update(label=speaker_label, ts=now, ts_str=timestamp, text=text,
                   html=html, line=line)
        session_lines.append(line)
        self.commit_html.emit(html, False)

    def _on_commit_html(self, html: str, merge: bool):
        if merge:
            self._replace_last_html(html)
        else:
            self._append_html(html)

    def _replace_last_html(self, html: str):
        """替换结果区最后一块内容（合并同说话人段用）。"""
        doc = self.result_browser.document()
        if doc.blockCount() == 0:
            self._append_html(html)
            return
        cur = QTextCursor(doc.lastBlock())
        cur.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
        cur.removeSelectedText()
        cur.movePosition(QTextCursor.MoveOperation.End)
        cur.deleteChar()          # 删除块尾段落分隔符
        cur.insertHtml(html)

    def _append_html(self, html: str):
        """追加 HTML 并限制结果区段落总数，超出删除最早块。"""
        self.result_browser.append(html)
        doc = self.result_browser.document()
        excess = doc.blockCount() - MAX_RESULT_BLOCKS
        if excess > 0:
            cur = QTextCursor(doc)
            cur.movePosition(QTextCursor.MoveOperation.Start)
            cur.beginEditBlock()
            for _ in range(excess):
                cur.select(QTextCursor.SelectionType.BlockUnderCursor)
                cur.removeSelectedText()
                cur.deleteChar()
            cur.endEditBlock()

    # ================= 停止录音 =================

    def _stop_recording(self):
        self.stream_timer.stop()
        self.stream_label.setVisible(False)
        self.recording = False
        mode = self._rec_mode or self.mode_combo.currentText()

        # —— 停止 VAD 工作线程（实时识别模式）——
        if self.worker:
            self.worker.request_stop()
            self.worker.wait(3000)
            self.worker = None
            QApplication.processEvents()

        # —— 停止录音 ——
        if self.recorder:
            self.recorder.stop()
            self.recorder.wait(RECORDER_STOP_TIMEOUT)
            self.recorder = None

        session_dur = time.time() - getattr(self, "_rec_start_time", time.time())
        logger.info("录音结束 | 模式=%s | 时长=%.1fs", mode, session_dur)

        if not self._recording_raw:
            self.status_label.setText("未录制到音频")
            self.btn_record.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.btn_file.setEnabled(True)
            self.level_bar.setValue(0)
            return

        total = np.concatenate(self._recording_raw)
        self._recording_raw = []

        # —— 保存音频（后台线程写盘，避免长录音卡 UI）——
        save_path = os.path.join(
            self.recordings_dir,
            f"录音_{time.strftime('%Y%m%d_%H%M%S')}.wav",
        )
        self._save_recording_async(save_path, total)
        duration = len(total) / 16000

        # —— 录音结束后识别模式：整段离线转写 ——
        if mode == "录音结束后识别":
            self._run_batch_asr(total, save_path)
            return

        # —— 实时识别：把 finalize 任务排进提交线程池（单线程，排在所有段任务之后），
        #    确保后台仍在跑的尾段全部完成后，再写包含本次会话全部结果的同名 txt。
        #    仅录音模式无需 txt。 ——
        if mode == "实时识别" and self._commit_executor:
            lines = self._session_lines
            self._commit_executor.submit(self._finalize_transcript_task, save_path, lines)

        # 关闭提交线程池：wait=False 不阻塞 UI，finalize 任务会在已有段跑完后执行
        if self._commit_executor:
            self._commit_executor.shutdown(wait=False)
            self._commit_executor = None

        self.btn_record.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_file.setEnabled(True)
        self.level_bar.setValue(0)
        self.status_label.setText(
            f"{mode} 完成（{duration:.1f}s）已保存: {os.path.basename(save_path)}"
        )

    def _finalize_transcript_task(self, wav_path: str, lines: list):
        """提交线程池后台任务：等所有段识别完成后写同名 .txt。"""
        if not lines:
            return
        txt_path = os.path.splitext(wav_path)[0] + ".txt"
        try:
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except OSError as e:
            logger.warning("转写保存失败 %s: %s", txt_path, e)

    def _save_recording_async(self, path: str, audio: np.ndarray):
        """后台线程写 wav（拷贝数组后立即返回，不阻塞 UI）。"""
        def _write():
            try:
                sf.write(path, audio, 16000)
            except Exception as e:
                logger.warning("录音保存失败 %s: %s", path, e)
        threading.Thread(target=_write, daemon=True).start()

    def _get_speaker_mgr(self):
        """返回可用说话人管理器（不存在则创建实例，模型加载交给调用线程）。"""
        if self.speaker_mgr is None:
            self.speaker_mgr = SpeakerManager(model_dir=self._model_dir)
        return self.speaker_mgr

    def _run_batch_asr(self, audio: np.ndarray, save_path: str):
        """录音结束后识别：后台线程跑统一离线管道。"""
        if self.file_worker and self.file_worker.isRunning():
            return
        self.progress_bar.setVisible(True)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setValue(0)
        self.status_label.setText("正在识别…")
        QApplication.processEvents()

        self.file_worker = FileTranscribeWorker(
            audio,
            self.asr_model,
            self.vad_model,
            self.punc_model,
            self.pinyin_ckr,
            hotwords=self._hotwords(),
            speaker_mgr=self._get_speaker_mgr(),
            parent=self,
        )
        self.file_worker.progress.connect(self._on_file_progress)
        self.file_worker.result_ready.connect(
            lambda text: self._on_batch_result(text, save_path)
        )
        self.file_worker.error.connect(lambda e: self._on_file_error(e))
        self.file_worker.finished_sig.connect(self._on_file_finished)
        self.file_worker.start()

    def _on_batch_result(self, text: str, save_path: str):
        if text:
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            self._append_html(f"<p><b>[{timestamp}]</b></p>" + self._result_html(text))
            # 同名 txt 自动保存
            txt_path = os.path.splitext(save_path)[0] + ".txt"
            try:
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(f"[{timestamp}]\n{text}\n")
            except OSError as e:
                logger.warning("转写保存失败: %s", e)
            self.status_label.setText(f"识别完成，已保存: {os.path.basename(txt_path)}")
        else:
            self.status_label.setText("未检测到语音")

    def _on_file_finished(self):
        self.progress_bar.setVisible(False)
        self.btn_record.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_file.setEnabled(True)
        self.level_bar.setValue(0)

    def _on_file_error(self, msg):
        self.progress_bar.setVisible(False)
        self.status_label.setText("识别失败")
        QMessageBox.critical(self, "识别失败", msg)
        self.btn_record.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_file.setEnabled(True)
        self.level_bar.setValue(0)

    # ================= 文件识别 =================

    def _select_file(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "选择音频文件", "", SUPPORTED_FORMATS
        )
        if not filepath:
            return
        if self.asr_model is None or self.vad_model is None or self.punc_model is None:
            QMessageBox.warning(self, "提示", "模型尚未加载完成，请稍候")
            return
        if self.file_worker and self.file_worker.isRunning():
            QMessageBox.information(self, "提示", "正在识别其他文件，请稍候")
            return

        self.progress_bar.setVisible(True)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"正在识别: {os.path.basename(filepath)}…")
        QApplication.processEvents()

        self.btn_file.setEnabled(False)

        self.file_worker = FileTranscribeWorker(
            filepath,
            self.asr_model,
            self.vad_model,
            self.punc_model,
            self.pinyin_ckr,
            hotwords=self._hotwords(),
            speaker_mgr=self._get_speaker_mgr(),
            parent=self,
        )
        self.file_worker.progress.connect(self._on_file_progress)
        self.file_worker.result_ready.connect(self._on_file_result)
        self.file_worker.error.connect(self._on_file_error)
        self.file_worker.finished_sig.connect(self._on_file_finished)
        self.file_worker.start()

    def _on_file_progress(self, cur, total):
        if total > 0:
            self.progress_bar.setValue(int(cur * 100 / total))

    def _on_file_result(self, text: str):
        if text:
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            self._append_html(self._result_html(text))
            self.status_label.setText("文件识别完成")
            logger.info("文件识别完成: %s", text[:100])
        else:
            self.status_label.setText("文件未检测到语音")

    def _result_html(self, text: str) -> str:
        """多行识别文本 → HTML（转义 + 换行转 <br>），防止注入并正确分行。"""
        escaped = html.escape(text).replace("\n", "<br>")
        return f"<p>{escaped}</p>"

    # ================= 导出 / 复制 / 清空 =================

    def _export_txt(self):
        text = self.result_browser.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "提示", "暂无识别结果可导出")
            return
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "导出为 TXT",
            f"识别结果_{time.strftime('%Y%m%d_%H%M%S')}.txt",
            "文本文件 (*.txt)",
        )
        if filepath:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(text)
            self.status_label.setText(f"已导出: {os.path.basename(filepath)}")

    def _copy_text(self):
        text = self.result_browser.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "提示", "暂无识别结果可复制")
            return
        QApplication.clipboard().setText(text)
        self.status_label.setText("已复制到剪贴板")

    def _clear_result(self):
        self.result_browser.clear()
        self.status_label.setText("结果已清空")

    def _open_recordings_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.recordings_dir))

    # ================= 关键词 / 说话人 =================

    def _manage_keywords(self):
        dlg = KeywordDialog(self.pinyin_ckr.snapshot(), self)
        dlg.exec()
        new_keywords = dlg.result_keywords()
        self.pinyin_ckr.reset()
        for kw in new_keywords:
            self.pinyin_ckr.add_keyword(kw)
        self.config.set_keywords(new_keywords)
        self.status_label.setText(f"关键词已更新（{len(new_keywords)} 个）")

    def _manage_speakers(self):
        if self.speaker_mgr is None or not self.speaker_mgr.profiles:
            QMessageBox.information(self, "提示", "暂无说话人数据，录音后再试")
            return
        dlg = SpeakerRenameDialog(self.speaker_mgr, self)
        dlg.exec()

    # ================= 关闭 =================

    def closeEvent(self, event):
        logger.info("=== 应用关闭 ===")
        self.status_timer.stop()
        self.stream_timer.stop()
        self.recording = False
        if self._commit_executor:
            self._commit_executor.shutdown(wait=False)
            self._commit_executor = None
        if self.worker:
            self.worker.request_stop()
            self.worker.wait(2000)
            self.worker = None
        if self.recorder:
            self.recorder.stop()
            self.recorder.wait(2000)
            self.recorder = None
        if self.file_worker and self.file_worker.isRunning():
            self.file_worker.cancel()
            self.file_worker.wait(2000)
        if self.model_loader and self.model_loader.isRunning():
            self.model_loader.wait(2000)
        if self.speaker_mgr:
            self.speaker_mgr.cleanup()
        self.asr_model = None
        self.vad_model = None
        self.punc_model = None
        event.accept()
