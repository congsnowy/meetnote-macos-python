"""后台 VAD 工作线程 — fsmn-vad 流式切段。

设计（会议实时转写，不做逐字预览）：
  - 主线程每 200ms 搬运音频进来（feed）
  - 本线程用 fsmn-vad 流式模式（cache + chunk）做实时静音检测
  - 检测到语音结束时切出整段音频 → segment_ready(音频, 段起点秒, 段终点秒)
  - vad_changed 驱动 UI 状态（聆听中 / 检测到语音），audio_level 驱动音量表

段边界 padding：每侧最多补 150ms，但不超过与上一段间隔的一半；并且用
「上一次实际切出的终点」硬性截断，保证相邻两段音频永不重叠（重叠会让同一个
音节被识别两次，表现为句尾重复字）。

fsmn-vad 流式事件格式（毫秒，绝对时间）：
  [[beg, -1]] 语音开始  |  [[-1, end]] 语音结束  |  [[beg, end]] 整段  |  [] 无事件
"""

import queue
import threading

import numpy as np
from PySide6.QtCore import QThread, Signal

from .logger import logger
from .transcribe import SEGMENT_PADDING_MS

VAD_CHUNK_MS = 600           # fsmn-vad 内部 chunk（毫秒）
VAD_FEED_MS = 200            # 主线程投递粒度（毫秒）
MAX_SEGMENT_SECONDS = 60     # 单段上限，防止超长段
BUFFER_KEEP_SECONDS = 70     # 滚动音频缓冲保留时长（需 ≥ MAX_SEGMENT_SECONDS）
MIN_SEGMENT_SECONDS = 0.3
FEED_QUEUE_MAX = 512         # 约 100 秒音频，正常远用不满


class VadWorker(QThread):
    segment_ready = Signal(object, float, float)   # (音频 float32, 起点秒, 终点秒)
    vad_changed = Signal(bool)                     # True=语音活跃
    audio_level = Signal(float)                    # RMS 电平（0~1），驱动音量表
    overflow = Signal(int)                         # 投递队列满导致丢弃的块数

    def __init__(self, vad_model, sample_rate=16000, parent=None):
        super().__init__(parent)
        self.vad_model = vad_model
        self.sample_rate = sample_rate
        self._queue = queue.Queue(maxsize=FEED_QUEUE_MAX)
        self._stop = threading.Event()
        self._dropped = 0

        # 流式状态
        self.cache = {}
        self.audio_buf = np.array([], dtype=np.float32)   # 滚动音频缓冲
        self.buf_start_ms = 0.0                           # audio_buf[0] 的绝对时间(ms)
        self.consumed_ms = 0.0                            # 已送入 VAD 的绝对时间(ms)
        self.seg_start_ms = None                          # 当前段起始(ms)
        self._last_vad_end_ms = None                      # 上一段的 VAD 终点(ms)
        self._last_emit_end_ms = None                     # 上一段实际切出的终点(ms)
        self._was_active = False
        self._pending = []

    # ===== 对外接口 =====

    def feed(self, audio: np.ndarray):
        try:
            self._queue.put_nowait(audio)
        except queue.Full:
            self._dropped += 1
            if self._dropped in (1, 10) or self._dropped % 50 == 0:
                self.overflow.emit(self._dropped)

    def request_stop(self):
        # 用 Event 而不是布尔量：start() 之后立刻停止也不会被 run() 覆盖
        self._stop.set()

    # ===== 线程主体 =====

    def run(self):
        self.cache = {}
        self.audio_buf = np.array([], dtype=np.float32)
        self.buf_start_ms = 0.0
        self.consumed_ms = 0.0
        self.seg_start_ms = None
        self._last_vad_end_ms = None
        self._last_emit_end_ms = None
        self._pending = []
        self._was_active = False

        while not self._stop.is_set():
            try:
                audio = self._queue.get(timeout=0.05)
            except queue.Empty:
                audio = None
            if audio is not None and len(audio) > 0:
                self._pending.append(audio)
            self._tick()

        # 停止：先把队列里还没取走的音频并进待处理缓冲，再一次性交给 VAD
        # （is_final=True 冲刷尾部段）。漏掉这一步会把最后几秒音频直接丢掉
        while True:
            try:
                audio = self._queue.get_nowait()
            except queue.Empty:
                break
            if len(audio) > 0:
                self._pending.append(audio)
        self._drain_pending(is_final=True)
        if self.seg_start_ms is not None:
            self._emit_segment(forced=True)

    # ===== 内部 =====

    def _drain_pending(self, is_final=False):
        if not self._pending:
            return
        audio = np.concatenate(self._pending)
        self._pending = []
        self._vad_feed(audio, is_final=is_final)

    def _tick(self):
        if self._pending:
            total = sum(len(a) for a in self._pending)
            if total >= int(self.sample_rate * VAD_FEED_MS / 1000):
                self._drain_pending()
                if len(self.audio_buf) >= 1600:
                    level = float(np.sqrt(np.mean(self.audio_buf[-1600:] ** 2)))
                    self.audio_level.emit(min(1.0, level / 0.1))

    def _slice_audio(self, start_ms: float, end_ms: float) -> np.ndarray:
        """从滚动缓冲切出 [start_ms, end_ms] 的音频。"""
        s = int(start_ms / 1000 * self.sample_rate)
        e = int(end_ms / 1000 * self.sample_rate)
        buf_s = int(self.buf_start_ms / 1000 * self.sample_rate)
        s = max(buf_s, s)
        e = min(buf_s + len(self.audio_buf), e)
        if e <= s:
            return np.array([], dtype=np.float32)
        return self.audio_buf[s - buf_s: e - buf_s]

    def _vad_feed(self, audio: np.ndarray, is_final=False):
        # —— 追加到滚动缓冲（带绝对时间）——
        seg_ms = len(audio) / self.sample_rate * 1000.0
        self.audio_buf = np.concatenate([self.audio_buf, audio])
        self.consumed_ms += seg_ms
        keep = int(BUFFER_KEEP_SECONDS * self.sample_rate)
        if len(self.audio_buf) > keep:
            drop = len(self.audio_buf) - keep
            self.audio_buf = self.audio_buf[drop:]
            self.buf_start_ms += drop / self.sample_rate * 1000.0

        # —— 送入 VAD ——
        try:
            res = self.vad_model.generate(
                input=audio,
                cache=self.cache,
                is_final=is_final,
                chunk_size=VAD_CHUNK_MS,
            )
        except Exception as error:
            logger.warning("VAD 处理异常，本块音频被跳过: %s", error)
            return

        events = []
        if res and res[0].get("value"):
            events = res[0]["value"]

        for event in events:
            if not event or len(event) < 2:
                continue
            beg, end = event[0], event[1]
            if beg >= 0:
                self.seg_start_ms = beg
                self._emit_active(True)
            if end >= 0:
                start_ms = self.seg_start_ms if self.seg_start_ms is not None else 0
                self.seg_start_ms = None
                self._emit_active(False)
                self._emit_span(start_ms, end)
                self._last_vad_end_ms = end

        # 段进行中：VAD 已在处理，这里只更新 UI 状态
        self._emit_active(self.seg_start_ms is not None)

        # —— 超长段保护：单段超过上限强制切段（防止连续语音无限累积，
        #    滚动缓冲会切掉段头导致识别丢失）——
        if self.seg_start_ms is not None:
            if self.consumed_ms - self.seg_start_ms >= MAX_SEGMENT_SECONDS * 1000:
                self._emit_segment(forced=True)

    def _emit_active(self, active: bool):
        if active != self._was_active:
            self._was_active = active
            self.vad_changed.emit(active)

    def _emit_span(self, start_ms: float, end_ms: float, pad_end_ms=None):
        """切出 [start_ms, end_ms] 并补边界 padding，保证与上一段不重叠。"""
        pad_start = SEGMENT_PADDING_MS
        if self._last_vad_end_ms is not None:
            gap = max(0.0, start_ms - self._last_vad_end_ms)
            pad_start = min(SEGMENT_PADDING_MS, gap / 2.0)
        pad_end = SEGMENT_PADDING_MS if pad_end_ms is None else pad_end_ms

        slice_start = max(0.0, start_ms - pad_start)
        if self._last_emit_end_ms is not None:
            slice_start = max(slice_start, self._last_emit_end_ms)
        slice_end = end_ms + pad_end

        seg = self._slice_audio(slice_start, slice_end)
        # 记录实际切出终点（缓冲裁剪后可能短于 slice_end），供下一段避让
        emitted_end = slice_start + len(seg) / self.sample_rate * 1000.0
        self._last_emit_end_ms = max(slice_start, emitted_end)

        if len(seg) >= int(self.sample_rate * MIN_SEGMENT_SECONDS):
            self.segment_ready.emit(seg.astype(np.float32), start_ms / 1000.0, end_ms / 1000.0)

    def _emit_segment(self, forced=False):
        if self.seg_start_ms is None:
            return
        end_ms = self.consumed_ms
        # 强制切段处没有静音，不补尾巴 padding；并重置 VAD cache，避免下一个
        # chunk 仍认为旧段未结束
        self._emit_span(self.seg_start_ms, end_ms, pad_end_ms=0.0)
        self._last_vad_end_ms = end_ms
        self.seg_start_ms = None
        self._emit_active(False)
        if forced:
            self.cache = {}
