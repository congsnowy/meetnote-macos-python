"""后台文件/批量转写线程 — 统一离线管道，带进度与取消。

data 可为文件路径(str) 或 16kHz float32 ndarray（内存音频）。
每识别出一段就发 segment 信号（文本 / 起点秒 / 终点秒 / 说话人标签），
段的合并与落盘由会话模型负责，本线程只做识别。
"""

import numpy as np
from PySide6.QtCore import QThread, Signal

from .file_handler import read_audio_file
from .logger import logger
from .transcribe import apply_punctuation, transcribe_audio

# 短于该长度的段不单独做声纹识别，沿用当前说话人
MIN_EMBED_SECONDS = 0.8


class FileTranscribeWorker(QThread):
    progress = Signal(int, int)                     # (当前样本, 总样本)
    segment = Signal(str, float, float, object)     # (text, start_s, end_s, speaker_label)
    error = Signal(str)
    finished_sig = Signal(bool)                     # True=正常完成，False=被取消

    def __init__(
        self,
        data,
        asr_model,
        vad_model,
        punc_model,
        pinyin_ckr,
        hotwords="",
        speaker_mgr=None,
        parent=None,
    ):
        super().__init__(parent)
        self.data = data
        self.asr_model = asr_model
        self.vad_model = vad_model
        self.punc_model = punc_model
        self.pinyin_ckr = pinyin_ckr
        self.hotwords = hotwords
        self.speaker_mgr = speaker_mgr
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            if isinstance(self.data, (str, bytes)):
                audio = read_audio_file(str(self.data))
            else:
                audio = np.asarray(self.data, dtype=np.float32)
        except Exception as error:
            self.error.emit(str(error))
            self.finished_sig.emit(False)
            return

        total = len(audio)
        if total == 0:
            self.error.emit("音频为空")
            self.finished_sig.emit(False)
            return

        # 声纹模型按需加载（工作线程内，不阻塞 UI）；失败则降级为无声纹标注
        if self.speaker_mgr is not None:
            try:
                self.speaker_mgr.ensure_model()
            except Exception:
                self.speaker_mgr = None

        def on_segment_audio(text, start_s, end_s, seg_audio):
            if self._cancel:
                return
            text = apply_punctuation(self.punc_model, text)
            if self.pinyin_ckr is not None and text:
                text, corrections = self.pinyin_ckr.correct(text)
                for original, corrected in corrections:
                    logger.info("关键词纠正: %s → %s", original, corrected)
            self.segment.emit(text, start_s, end_s, self._speaker_label(seg_audio))
            self.progress.emit(min(total, int(end_s * 16000)), total)

        transcribe_audio(
            self.asr_model,
            self.vad_model,
            audio,
            hotwords=self.hotwords,
            on_segment_audio=on_segment_audio,
            should_stop=lambda: self._cancel,
        )
        if self._cancel:
            self.finished_sig.emit(False)
            return

        self.progress.emit(total, total)
        self.finished_sig.emit(True)

    def _speaker_label(self, seg_audio):
        mgr = self.speaker_mgr
        if mgr is None or not mgr.is_available:
            return None
        if len(seg_audio) >= int(16000 * MIN_EMBED_SECONDS):
            label = mgr.detect_speaker(seg_audio)
            mgr.current_label = label
            return label
        return mgr.current_label
