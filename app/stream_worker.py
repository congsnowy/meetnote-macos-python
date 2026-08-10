"""后台 VAD 工作线程 — fsmn-vad 流式切段

设计（会议实时转写，去掉逐字预览）：
  - 主线程每 200ms 搬运音频进来（feed）
  - 本线程用 fsmn-vad 流式模式（cache + chunk）做实时静音检测
  - 检测到语音结束时切出整段音频 → segment_ready 信号 → 主线程交给离线 ASR
  - vad_changed 信号驱动 UI 状态（聆听中 / 检测到语音）

fsmn-vad 流式事件格式（毫秒，绝对时间）：
  [[beg, -1]] 语音开始  |  [[-1, end]] 语音结束  |  [[beg, end]] 整段  |  [] 无事件
"""

import queue

import numpy as np
from PySide6.QtCore import QThread, Signal

VAD_CHUNK_MS = 600           # fsmn-vad 内部 chunk（毫秒）
VAD_FEED_MS = 200            # 主线程投递粒度（毫秒）
MAX_SEGMENT_SECONDS = 60     # 单段上限，防止超长段
BUFFER_KEEP_SECONDS = 70     # 滚动音频缓冲保留时长（需 ≥ MAX_SEGMENT_SECONDS）

# 段音频裁剪：VAD 边界前后各补 150ms，避免切掉字头字尾
SEGMENT_PADDING_SAMPLES = int(16000 * 0.15)


class VadWorker(QThread):
    segment_ready = Signal(object)     # (audio_seg np.ndarray float32)
    vad_changed = Signal(bool)         # True=语音活跃
    audio_level = Signal(float)        # RMS 电平（0~1），驱动音量表

    def __init__(self, vad_model, sample_rate=16000, parent=None):
        super().__init__(parent)
        self.vad_model = vad_model
        self.sample_rate = sample_rate
        self._queue = queue.Queue(maxsize=256)
        self._running = False

        # 流式状态
        self.cache = {}
        self.audio_buf = np.array([], dtype=np.float32)   # 滚动音频缓冲
        self.buf_start_ms = 0.0                           # audio_buf[0] 的绝对时间(ms)
        self.consumed_ms = 0.0                            # 已送入 VAD 的绝对时间(ms)，浮点累积避免截断漂移
        self.seg_start_ms = None                          # 当前段起始(ms)
        self._was_active = False
        self._pending = []

    # ===== 对外接口 =====

    def feed(self, audio: np.ndarray):
        try:
            self._queue.put_nowait(audio)
        except queue.Full:
            pass

    def request_stop(self):
        self._running = False

    # ===== 线程主体 =====

    def run(self):
        self.cache = {}
        self.audio_buf = np.array([], dtype=np.float32)
        self.buf_start_ms = 0
        self.consumed_ms = 0
        self.seg_start_ms = None
        self._pending = []
        self._was_active = False
        self._running = True

        while self._running:
            try:
                audio = self._queue.get(timeout=0.05)
            except queue.Empty:
                audio = None
            if audio is not None and len(audio) > 0:
                self._pending.append(audio)
            self._tick()

        # 停止：把残留音频一次性交给 VAD（is_final=True 冲刷尾部段）
        self._drain_pending(is_final=True)
        if self.seg_start_ms is not None:
            self._emit_segment()

    # ===== 内部 =====

    def _drain_pending(self, is_final=False):
        if not self._pending:
            return
        audio = np.concatenate(self._pending)
        self._pending = []
        self._vad_feed(audio, is_final=is_final)

    def _tick(self):
        # 攒够一个 feed 粒度再送 VAD，减少高频小片开销
        fed = False
        if self._pending:
            total = sum(len(a) for a in self._pending)
            if total >= int(self.sample_rate * VAD_FEED_MS / 1000):
                self._drain_pending()
                fed = True

        # 电平表：仅在有新音频喂入时更新（静音时保持最后电平，避免 20Hz 空转信号）
        if fed and len(self.audio_buf) >= 1600:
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
        return self.audio_buf[s - buf_s : e - buf_s]

    def _vad_feed(self, audio: np.ndarray, is_final=False):
        # —— 追加到滚动缓冲（带绝对时间）——
        feed_start_ms = self.consumed_ms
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
        except Exception:
            return

        events = []
        if res and res[0].get("value"):
            events = res[0]["value"]

        for beg, end in events:
            if beg >= 0:
                # 语音开始
                self.seg_start_ms = beg
                self._emit_active(True)
            if end >= 0:
                # 语音结束：切段提交
                start_ms = self.seg_start_ms if self.seg_start_ms is not None else 0
                seg = self._slice_audio(
                    start_ms - int(SEGMENT_PADDING_SAMPLES * 1000 / 16000),
                    end + int(SEGMENT_PADDING_SAMPLES * 1000 / 16000),
                )
                self.seg_start_ms = None
                self._emit_active(False)
                if len(seg) >= int(self.sample_rate * 0.3):
                    self.segment_ready.emit(seg.astype(np.float32))

        # 段进行中：VAD 已在处理，这里只更新 UI 状态
        active = self.seg_start_ms is not None
        self._emit_active(active)

        # —— 超长段保护：单段超过上限强制切段（防止连续语音无限累积，
        #    滚动缓冲 70s 会切掉段头导致识别丢失）——
        if self.seg_start_ms is not None:
            if self.consumed_ms - self.seg_start_ms >= MAX_SEGMENT_SECONDS * 1000:
                self._emit_segment(forced=True)

    def _emit_active(self, active: bool):
        if active != self._was_active:
            self._was_active = active
            self.vad_changed.emit(active)

    def _emit_segment(self, forced=False):
        if self.seg_start_ms is None:
            return
        end_ms = self.consumed_ms
        seg = self._slice_audio(
            self.seg_start_ms - int(SEGMENT_PADDING_SAMPLES * 1000 / 16000),
            end_ms + int(SEGMENT_PADDING_SAMPLES * 1000 / 16000),
        )
        self.seg_start_ms = None
        self._emit_active(False)
        # 强制切段时重置 VAD cache，避免下一个 600ms chunk 仍认为旧段未结束
        if forced:
            self.cache = {}
        if len(seg) >= int(self.sample_rate * 0.3):
            self.segment_ready.emit(seg.astype(np.float32))
