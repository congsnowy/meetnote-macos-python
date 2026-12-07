"""录音生命周期：采集线程 + 流式 VAD 线程 + 音频缓冲。

MainWindow 只负责会话、界面与用户交互；线程的启动、停止、尾部冲刷
与超时保活都在这里，便于脱离窗口用假线程测试。
"""

import time

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QApplication

from .audio_capture import RecordingThread
from .lifecycle import keep_alive_if_running
from .logger import logger
from .stream_worker import VadWorker

STREAM_INTERVAL_MS = 200
STOP_TIMEOUT_MS = 3000
REALTIME_MODE = "实时识别"


class RecordingController(QObject):
    """管理一次录音：音频采集、流式 VAD 切段与线程收尾。"""

    segment_ready = Signal(object, float, float)   # (音频, 起点秒, 终点秒)
    vad_changed = Signal(bool)
    audio_level = Signal(float)
    feed_overflow = Signal(int)
    warning = Signal(str)
    device_fallback = Signal(str)
    error = Signal(str)

    def __init__(self, parent=None, recorder_factory=RecordingThread, vad_factory=VadWorker):
        super().__init__(parent)
        self._recorder_factory = recorder_factory
        self._vad_factory = vad_factory
        self._recorder = None
        self._vad = None
        self._buffer = []
        self._mode = None
        self._started_at = 0.0
        self._recording = False
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._stream_tick)

    # ----- 对外状态 -----

    @property
    def recording(self) -> bool:
        return self._recording

    @property
    def mode(self):
        return self._mode

    @property
    def elapsed(self) -> float:
        if not self._recording:
            return 0.0
        return max(0.0, time.time() - self._started_at)

    # ----- 启动 / 停止 -----

    def start(self, device_index, wav_path, mode, vad_model=None) -> bool:
        """启动采集（实时模式同时启动流式 VAD）。返回 False 表示已在录音。"""
        if self._recording:
            return False
        self._mode = mode
        self._buffer = []
        self._started_at = time.time()
        self._recording = True

        if mode == REALTIME_MODE:
            self._vad = self._vad_factory(vad_model, sample_rate=16000, parent=self)
            self._vad.segment_ready.connect(self.segment_ready)
            self._vad.vad_changed.connect(self.vad_changed)
            self._vad.audio_level.connect(self.audio_level)
            self._vad.overflow.connect(self.feed_overflow)
            self._vad.start()
            self._timer.start(STREAM_INTERVAL_MS)

        self._recorder = self._recorder_factory(device_index, wav_path=wav_path, parent=self)
        self._recorder.chunk_ready.connect(self._on_audio_chunk)
        self._recorder.error.connect(self._on_recorder_error)
        self._recorder.warning.connect(self.warning)
        self._recorder.device_fallback.connect(self.device_fallback)
        self._recorder.start()
        return True

    def stop(self):
        """停止采集与 VAD，返回 (模式, 录音时长秒)。幂等。"""
        if not self._recording:
            return None, 0.0
        self._recording = False
        self._timer.stop()
        mode = self._mode
        self._mode = None
        self._stop_threads()
        return mode, max(0.0, time.time() - self._started_at)

    # ----- 内部 -----

    def _stop_threads(self):
        if self._vad is not None:
            if self._buffer:
                self._vad.feed(np.concatenate(self._buffer))
                self._buffer = []
            self._vad.request_stop()
            # 冲刷出的尾段是排队信号，先排空事件再释放引用
            keep_alive_if_running(self._vad, STOP_TIMEOUT_MS, "VAD 线程")
            QApplication.processEvents()
            self._vad = None
        if self._recorder is not None:
            self._recorder.stop()
            keep_alive_if_running(self._recorder, STOP_TIMEOUT_MS, "录音线程")
            self._recorder = None

    def _on_audio_chunk(self, audio):
        # 只有实时模式需要把音频喂给 VAD；录音本身已由采集线程写入 WAV
        if self._mode == REALTIME_MODE:
            self._buffer.append(audio)

    def _stream_tick(self):
        if self._vad is None or not self._vad.isRunning():
            self._buffer = []
            return
        if not self._buffer:
            return
        pending = self._buffer
        self._buffer = []
        self._vad.feed(np.concatenate(pending))

    def _on_recorder_error(self, message: str):
        self._recording = False
        self._timer.stop()
        self._stop_threads()
        logger.error("录音设备错误: %s", message)
        self.error.emit(message)
