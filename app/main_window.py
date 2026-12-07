"""主窗口 — 录音、实时/批量转写、结果展示与导出。

管线：RecordingThread(落盘 WAV + chunk) → VadWorker(流式切段) → AsrQueue(串行识别)
→ Session(段模型) → 视图 / Markdown / JSON 落盘。

结果区、导出、纪要全部由 Session 生成，不再把 HTML 当作数据源：
清空视图不会影响已落盘内容，长会议也不会因为渲染上限丢掉导出内容。
"""

import os
import time

import numpy as np
import sounddevice as sd

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox

from . import paths
from .audio_capture import list_input_devices
from .config import AppConfig
from .dialogs import KeywordDialog, MinutesDialog, SpeakerRenameDialog
from .file_handler import SUPPORTED_FORMATS
from .logger import logger
from .model_runtime import ModelRuntime
from .pinyin_utils import PinyinCorrector
from .recording_controller import RecordingController
from .rendering import transcript_html
from .session_store import SessionStore
from .transcribe import hotword_string
from .transcript import MERGE_INTERVAL_S, Session, clock, slugify
from .transcription_controller import TranscriptionController
from .ui.main_window_ui import build_timers, build_ui
from .ui.styles import MAIN_STYLE

MAX_RENDER_SEGMENTS = 2000      # 单个会话最多渲染的段数（导出不受限）

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FunASR 语音识别")
        self.resize(880, 700)
        self.setStyleSheet(MAIN_STYLE)

        self.config = AppConfig()

        # 模型（后台线程逐步就绪）
        self.models = ModelRuntime(lambda: self.config.speaker_names, parent=self)

        # 采集与识别
        self.recording_ctrl = RecordingController(parent=self)
        self.recording_ctrl.segment_ready.connect(self._on_segment_ready)
        self.recording_ctrl.vad_changed.connect(self._on_vad_changed)
        self.recording_ctrl.audio_level.connect(self._on_audio_level)
        self.recording_ctrl.feed_overflow.connect(self._on_feed_overflow)
        self.recording_ctrl.warning.connect(lambda text: self._notice(text, "warn"))
        self.recording_ctrl.device_fallback.connect(self._on_device_fallback)
        self.recording_ctrl.error.connect(self._on_recorder_error)

        self.transcription = TranscriptionController(parent=self)
        self.transcription.segment_done.connect(self._on_segment_done)
        self.transcription.segment_empty.connect(self._on_segment_empty)
        self.transcription.pending_changed.connect(self._on_pending_changed)
        self.transcription.overflow.connect(self._on_queue_overflow)
        self.transcription.stalled.connect(self._on_stalled)
        self.transcription.progress.connect(self._on_file_progress)
        self.transcription.batch_finished.connect(self._on_batch_finished)
        self.transcription.batch_failed.connect(self._on_file_error)

        self.pinyin_ckr = PinyinCorrector()
        self._device_signature = None
        self._last_pending = 0
        self._batch_error = False

        for keyword in self.config.keywords:
            self.pinyin_ckr.add_keyword(keyword)

        recordings_dir = paths.recordings_dir()
        os.makedirs(recordings_dir, exist_ok=True)

        # 会话（段模型的唯一真源）与增量落盘
        self.store = SessionStore(recordings_dir, self._names, parent=self)
        self.store.changed.connect(self._render_soon)
        self.store.save_failed.connect(lambda message: self._notice(message, "error"))

        icon_path = os.path.join(paths.resource_dir(), "icon.svg")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        build_ui(self)
        build_timers(self)

        self.models.status.connect(self.status_label.setText)
        self.models.progress_started.connect(self._on_model_progress_started)
        self.models.progress_finished.connect(self._on_model_progress_finished)
        self.models.model_failed.connect(self._on_model_failed)
        self.models.all_finished.connect(self._on_models_finished)
        self.models.punc_ready.connect(self.transcription.set_punc_model)
        self.models.speaker_ready.connect(self.transcription.set_speaker_manager)

    # ================= UI 构建 =================

    # ================= 模型加载 =================

    def load_model(self):
        logger.info("=== 应用启动 ===")
        # 仅录音模式不需要识别模型；切到识别模式或开始识别时再补齐
        self.models.load(needs_recognition=self.config.mode != "仅录音")

    def _on_model_progress_started(self):
        self.progress_bar.setVisible(True)
        self.progress_bar.setMaximum(0)
        self.progress_bar.setValue(0)
        self.status_label.setText("正在加载模型…")
        QApplication.processEvents()

    def _on_model_progress_finished(self):
        self.progress_bar.setMaximum(100)
        self.progress_bar.setValue(100)
        self.progress_bar.setVisible(False)

    def _on_model_failed(self, name, error):
        self._notice(f"模型 {name} 加载失败，相关功能降级：{error}", "warn")

    def _on_models_finished(self, missing):
        if missing:
            self.status_label.setText("核心模型加载失败，录音不可用")
            QMessageBox.critical(
                self, "模型加载失败", f"以下模型加载失败：\n{'、'.join(missing)}"
            )

    # ================= 设备 =================

    def _refresh_devices(self, force=False):
        if self.recording_ctrl.recording:
            return
        devices = list_input_devices()
        signature = tuple(
            (dev["index"], dev["name"], dev["channels"], dev["samplerate"]) for dev in devices
        )
        if not force and signature == self._device_signature and self.device_combo.count():
            return
        self._device_signature = signature

        current = self.device_combo.currentData()
        if current is None and self.config.device_index is not None:
            current = self.config.device_index
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        if not devices:
            self.device_combo.addItem("未检测到输入设备", -1)
        else:
            for dev in devices:
                label = f"{dev['index']}: {dev['name']} ({dev['channels']}ch, {dev['samplerate']}Hz)"
                self.device_combo.addItem(label, dev["index"])
            index = self.device_combo.findData(current) if current is not None else -1
            if index >= 0:
                self.device_combo.setCurrentIndex(index)
        self.device_combo.blockSignals(False)

    def _on_mode_changed(self, mode):
        self.config.set_mode(mode)
        if mode != "仅录音":
            self.models.ensure_recognition_loaded()

    # ================= 录音 =================

    def _start_recording(self):
        if self.recording_ctrl.recording:
            return
        device_index = self.device_combo.currentData()
        if device_index is None or device_index == -1:
            QMessageBox.warning(self, "提示", "请先选择音频输入设备")
            return

        mode = self.mode_combo.currentText()
        need_asr = mode != "仅录音"
        if need_asr:
            self.models.ensure_recognition_loaded()
        if need_asr and (self.models.asr_model is None or self.models.vad_model is None):
            QMessageBox.warning(self, "提示", "模型尚未加载完成，请稍候")
            return
        if need_asr and self.models.punc_model is None:
            self._notice("标点模型未就绪，本次识别将以无标点模式进行", "warn")

        stamp = time.strftime("%Y%m%d_%H%M%S")
        wav_path = os.path.join(self.recordings_dir, f"录音_{stamp}.wav")
        session = Session(
            title=f"录音 {time.strftime('%Y-%m-%d %H:%M')}",
            source="live",
            started_at=time.time(),
            audio_path=wav_path,
            slug=os.path.splitext(os.path.basename(wav_path))[0],
            engine=self.models.engine_name(),
        )
        self._add_session(session)
        self.store.live = session

        # 记住本次设备，下次启动自动恢复
        self.config.set_device(device_index)
        try:
            dev_info = sd.query_devices(device_index)
            device_name = dev_info["name"]
        except Exception as error:
            logger.warning("读取设备信息失败: %s", error)
            device_name = str(device_index)

        self.stream_label.clear()
        self.stream_label.setVisible(False)

        if mode == "实时识别":
            self._ensure_speaker_manager()
            self._ensure_asr_queue()
            self.stream_label.setVisible(True)
            self.stream_label.setText("· 等待语音")
        elif mode == "录音结束后识别":
            self._ensure_speaker_manager()

        self.recording_ctrl.start(
            device_index,
            wav_path,
            mode,
            self.models.vad_model if mode == "实时识别" else None,
        )

        logger.info(
            "录音开始 | 模式=%s | 设备=%s (%s) | 落盘=%s",
            mode, device_index, device_name, wav_path,
        )

        self._set_recording_ui(True)
        self.ui_timer.start()
        self._update_status()

    def _on_device_fallback(self, device_name):
        logger.warning("设备 %s 不可用，已回退系统默认输入", device_name)
        self._notice(f"设备「{device_name}」不可用，已回退到系统默认输入", "warn")

    def _on_recorder_error(self, message: str):
        self.ui_timer.stop()
        self.stream_label.setVisible(False)
        self.store.live = None
        self._set_recording_ui(False)
        self.level_bar.setValue(0)
        QMessageBox.critical(self, "录音失败", message)
        self.status_label.setText("录音失败")

    def _on_feed_overflow(self, dropped):
        self._notice(f"VAD 投递积压，已丢弃 {dropped} 块音频（识别可能滞后）", "warn")

    # ================= VadWorker 信号 =================

    def _on_vad_changed(self, active: bool):
        if not self.recording_ctrl.recording:
            return
        self.stream_label.setText("● 检测到语音" if active else "· 等待语音")

    def _on_audio_level(self, level: float):
        self.level_bar.setValue(int(level * 100))

    def _on_segment_ready(self, audio: np.ndarray, start_s: float, end_s: float):
        session = self.store.live
        if session is None:
            return
        self.transcription.submit(session.id, audio, start_s, end_s)

    # ================= 识别队列信号 =================

    def _on_segment_done(self, session_id, text, start_s, end_s, speaker):
        session = self.store.get(session_id)
        if session is None:
            return
        index, merged = session.add_segment(text, start_s, end_s, speaker, MERGE_INTERVAL_S)
        if index is None:
            return
        logger.info("段识别完成 [%s] %s%s", clock(start_s), text[:80], "（已合并）" if merged else "")
        self.store.session_updated(session)
        self._update_status()

    def _on_segment_empty(self, session_id, start_s, end_s):
        if self.store.get(session_id) is None:
            return
        self._update_status()

    def _on_pending_changed(self, pending: int):
        if pending == self._last_pending:
            self._update_status()
            return
        was_busy = self._last_pending > 0
        self._last_pending = pending
        if was_busy and pending == 0 and not self.recording_ctrl.recording:
            self.status_label.setText("转写完成")
        self._update_status()

    def _on_queue_overflow(self, dropped: int):
        self._notice(f"识别积压，已丢弃最旧的 {dropped} 段音频（请检查识别速度）", "warn")

    def _on_stalled(self, start_s: float, elapsed: float):
        self._notice(
            f"单段识别耗时 {elapsed:.0f}s（起点 {clock(start_s)}），模型可能卡住", "warn"
        )

    def _cancel_transcription(self):
        if not self.transcription.queue_ready:
            return
        cleared = self.transcription.cancel_pending()
        if cleared:
            self._notice(f"已取消 {cleared} 段待识别音频（已识别的部分保留）", "info")
        else:
            self._notice("当前没有待识别的音频", "info")

    # ================= 停止录音 =================

    def _stop_recording(self):
        if not self.recording_ctrl.recording:
            return
        self.ui_timer.stop()
        self.stream_label.setVisible(False)
        mode, elapsed = self.recording_ctrl.stop()
        mode = mode or self.mode_combo.currentText()

        session = self.store.live
        self.store.live = None
        if session is not None:
            session.recorded_seconds = max(session.recorded_seconds, elapsed)
        logger.info("录音结束 | 模式=%s | 时长=%.1fs", mode, elapsed)

        self._set_recording_ui(False)
        self.level_bar.setValue(0)

        pending = self.transcription.pending
        if session is None or not session.segments and not (session.audio_path and os.path.exists(session.audio_path)):
            self.status_label.setText("未录制到音频")
            return

        if mode == "仅录音":
            name = os.path.basename(session.audio_path) if session.audio_path else "录音"
            self.status_label.setText(f"仅录音完成（{clock(elapsed)}），已保存: {name}")
        elif mode == "录音结束后识别" and session.audio_path and os.path.exists(session.audio_path):
            self.store.save(session)
            self._start_batch(session, session.audio_path)
            self.status_label.setText(f"录音结束（{clock(elapsed)}），正在识别…")
        elif mode == "实时识别" and pending:
            self.status_label.setText(
                f"录音结束（{clock(elapsed)}），后台继续转写，待识别 {pending} 段"
            )
        else:
            if session.segments:
                self.store.save(session)
                self.status_label.setText(f"{mode} 完成（{clock(elapsed)}）")
            else:
                self.status_label.setText(f"{mode} 完成（{clock(elapsed)}），未识别到语音")

    # ================= 批量 / 文件识别 =================

    def _start_batch(self, session: Session, data):
        if self.transcription.batch_running():
            self._notice("已有识别任务在运行，请稍候", "warn")
            return
        if self.models.asr_model is None or self.models.vad_model is None:
            self._notice("模型尚未就绪，无法识别", "error")
            return

        self.progress_bar.setVisible(True)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setValue(0)
        QApplication.processEvents()

        self.transcription.start_batch(
            session.id,
            data,
            self.models.asr_model,
            self.models.vad_model,
            self.models.punc_model,
            self.pinyin_ckr,
            self._hotwords(),
            self.models.speaker_mgr,
        )

    def _on_file_progress(self, session_id, current, total):
        if total > 0:
            self.progress_bar.setValue(int(current * 100 / total))
            session = self.store.get(session_id)
            if session is not None:
                # 文件会话没有采集时长，用音频总长作为会话时长
                session.recorded_seconds = max(session.recorded_seconds, total / 16000)

    def _on_batch_finished(self, session_id, completed):
        self.progress_bar.setVisible(False)
        if self._batch_error:
            self._batch_error = False
            return
        session = self.store.get(session_id)
        if session is not None:
            self.store.save(session)
        if not completed:
            self._notice("转写已取消", "info")
            self.status_label.setText("转写已取消")
        elif session is None or not session.segments:
            self.status_label.setText("未检测到语音")
        else:
            self.status_label.setText(
                f"识别完成（{len(session.segments)} 段，{clock(session.duration)}）"
            )

    def _on_file_error(self, message):
        self._batch_error = True
        self.progress_bar.setVisible(False)
        self.status_label.setText("识别失败")
        QMessageBox.critical(self, "识别失败", message)

    def _select_file(self):
        self.models.ensure_recognition_loaded()
        if self.models.asr_model is None or self.models.vad_model is None:
            QMessageBox.warning(self, "提示", "模型尚未加载完成，请稍候")
            return
        if self.transcription.batch_running():
            QMessageBox.information(self, "提示", "正在识别其他文件，请稍候")
            return

        filepath, _ = QFileDialog.getOpenFileName(self, "选择音频文件", "", SUPPORTED_FORMATS)
        if not filepath:
            return

        name = os.path.basename(filepath)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        session = Session(
            title=name,
            source="file",
            started_at=time.time(),
            audio_path=None,
            slug=f"{slugify(os.path.splitext(name)[0])}_{stamp}",
            engine=self.models.engine_name(),
        )
        self.store.add(session)
        self._ensure_speaker_manager()
        self._start_batch(session, filepath)
        self.status_label.setText(f"正在识别: {name}…")

    # ================= 会话与渲染 =================

    @property
    def recordings_dir(self):
        """录音与转写产物目录（真源在 SessionStore）。"""
        return self.store.directory

    @recordings_dir.setter
    def recordings_dir(self, path):
        self.store.directory = path

    def _names(self):
        if self.models.speaker_mgr is not None:
            return self.models.speaker_mgr.display_names
        return self.config.speaker_names

    def _ensure_speaker_manager(self):
        manager = self.models.ensure_speaker_manager()
        self.transcription.set_speaker_manager(manager)
        return manager

    def _ensure_asr_queue(self):
        return self.transcription.ensure_queue(
            self.models.asr_model,
            self.models.punc_model,
            self.pinyin_ckr,
            self._hotwords,
            self.models.speaker_mgr,
        )

    def _hotwords(self):
        return hotword_string(self.pinyin_ckr.snapshot())

    def _render_soon(self):
        if not self.render_timer.isActive():
            self.render_timer.start()

    def _render_transcript(self):
        scrollbar = self.result_browser.verticalScrollBar()
        at_bottom = scrollbar.value() >= scrollbar.maximum() - 8
        previous = scrollbar.value()

        body = transcript_html(self.store.sessions, self._names(), MAX_RENDER_SEGMENTS)
        self.result_browser.setHtml(body)
        if body:
            scrollbar.setValue(
                scrollbar.maximum() if at_bottom else min(previous, scrollbar.maximum())
            )

    def _update_status(self):
        pending = self.transcription.pending
        total_segments = sum(len(session.segments) for session in self.store.sessions)
        info = f"段 {total_segments}"
        if pending:
            info += f" · 待识别 {pending}"
        self.info_label.setText(info)
        if self.recording_ctrl.recording:
            elapsed = self.recording_ctrl.elapsed
            suffix = f" · 待识别 {pending} 段" if pending else ""
            self.status_label.setText(f"录音中（{self.recording_ctrl.mode}）{clock(elapsed)}{suffix}")

    def _set_recording_ui(self, recording: bool):
        self.btn_record.setEnabled(not recording)
        self.btn_stop.setEnabled(recording)
        self.btn_file.setEnabled(not recording)
        self.btn_cancel_asr.setEnabled(self.transcription.queue_ready)

    # ================= 落盘 =================

    # ================= 导出 / 复制 / 清空 =================

    def _all_markdown(self) -> str:
        names = self._names()
        return "\n\n---\n\n".join(
            session.markdown(names) for session in self.store.content_sessions()
        ).strip()

    def _all_plain(self) -> str:
        names = self._names()
        blocks = []
        for session in self.store.content_sessions():
            blocks.append(f"{session.title}\n{session.plain_text(names)}".strip())
        return "\n\n".join(blocks).strip()

    def _export_markdown(self):
        text = self._all_markdown()
        if not text:
            QMessageBox.information(self, "提示", "暂无识别结果可导出")
            return
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "导出 Markdown",
            f"会议记录_{time.strftime('%Y%m%d_%H%M%S')}.md",
            "Markdown (*.md);;文本文件 (*.txt)",
        )
        if not filepath:
            return
        try:
            with open(filepath, "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
        except OSError as error:
            QMessageBox.critical(self, "导出失败", str(error))
            return
        self.status_label.setText(f"已导出: {os.path.basename(filepath)}")

    def _export_txt(self):
        text = self._all_plain()
        if not text:
            QMessageBox.information(self, "提示", "暂无识别结果可导出")
            return
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "导出为 TXT",
            f"识别结果_{time.strftime('%Y%m%d_%H%M%S')}.txt",
            "文本文件 (*.txt)",
        )
        if not filepath:
            return
        try:
            with open(filepath, "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
        except OSError as error:
            QMessageBox.critical(self, "导出失败", str(error))
            return
        self.status_label.setText(f"已导出: {os.path.basename(filepath)}")

    def _copy_text(self):
        text = self._all_plain()
        if not text:
            QMessageBox.information(self, "提示", "暂无识别结果可复制")
            return
        QApplication.clipboard().setText(text)
        self.status_label.setText("已复制到剪贴板")

    def _clear_result(self):
        if not self.store.sessions:
            return
        answer = QMessageBox.question(
            self, "清空结果",
            "清空当前结果区？已落盘的 JSON / Markdown 文件不受影响。",
        )
        if answer != QMessageBox.Yes:
            return
        self.store.clear()
        self.transcription.cancel_pending()
        self._render_transcript()
        self._update_status()
        self.status_label.setText("结果已清空")

    def _open_recordings_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.recordings_dir))

    # ================= 关键词 / 说话人 / 纪要 =================

    def _manage_keywords(self):
        dialog = KeywordDialog(self.pinyin_ckr.snapshot(), self)
        dialog.exec()
        new_keywords = dialog.result_keywords()
        self.pinyin_ckr.reset()
        for keyword in new_keywords:
            self.pinyin_ckr.add_keyword(keyword)
        self.config.set_keywords(new_keywords)
        self.status_label.setText(f"关键词已更新（{len(new_keywords)} 个）")

    def _manage_speakers(self):
        if self.models.speaker_mgr is None and not self.config.speaker_names:
            QMessageBox.information(self, "提示", "暂无说话人数据，录音后再试")
            return
        if self.models.speaker_mgr is None:
            self._ensure_speaker_manager()
        if self.models.speaker_mgr is None:
            QMessageBox.information(self, "提示", "暂无说话人数据，录音后再试")
            return

        dialog = SpeakerRenameDialog(self.models.speaker_mgr, self)
        dialog.exec()
        self.config.set_speaker_names(self.models.speaker_mgr.display_names)
        # 命名变更要回填已渲染的历史行与已落盘的 Markdown
        self._render_transcript()
        self.store.save_all()

    def _open_minutes(self):
        session = next(
            (item for item in reversed(self.store.sessions) if item.segments), None
        )
        if session is None:
            QMessageBox.information(self, "提示", "当前没有可生成纪要的转写内容")
            return
        names = self._names()
        dialog = MinutesDialog(
            session.title,
            session.plain_text(names),
            self.config.llm,
            session.minutes,
            self,
        )
        if not dialog.exec():
            return
        session.minutes = dialog.minutes_text()
        self.config.set_llm(dialog.llm_config())
        self.store.save(session)
        self._render_transcript()
        self.status_label.setText("会议纪要已保存")

    # ================= 提示 =================

    def _notice(self, message: str, level: str = "info"):
        colors = {"info": "#007aff", "warn": "#b25e00", "error": "#ff3b30"}
        color = colors.get(level, colors["info"])
        self.notice_label.setStyleSheet(
            "font-size: 12px; padding: 4px 8px; border-radius: 4px; "
            f"color: {color}; background: rgba(0,0,0,0.04);"
        )
        self.notice_label.setText(message)
        self.notice_label.setVisible(True)
        self.notice_timer.start()

    # ================= 关闭 =================

    def closeEvent(self, event):
        logger.info("=== 应用关闭 ===")
        self.ui_timer.stop()
        self.render_timer.stop()
        self.device_timer.stop()
        self.store.shutdown()
        self.notice_timer.stop()
        self.recording_ctrl.stop()

        # 先停线程并排空事件，再关队列，最后落盘（顺序反了会丢末尾段）
        self.transcription.shutdown()

        self.store.save_all()

        self.models.shutdown()
        event.accept()