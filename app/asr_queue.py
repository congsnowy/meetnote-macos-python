"""串行识别队列 — 实时段的排队、背压与状态上报。

模型推理无法安全中断，因此队列只做三件事：
  1. 单线程串行识别，避免多个线程同时进同一个模型实例；
  2. 积压超过上限时丢弃最旧待识别段（优先保住最近语音），并上报丢弃数；
  3. 单段耗时超过阈值时上报，便于界面提示「模型可能卡住」。

识别结果通过信号回到主线程，由会话模型负责合并、渲染与落盘。
"""

import queue
import threading
import time
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import QObject, Signal

from .logger import logger
from .transcribe import apply_punctuation, transcribe_segment

# 待识别队列上限（段数）：约 24 段、十几分钟音频，足够覆盖识别滞后
MAX_PENDING_SEGMENTS = 24
# 单段识别超过该时长即上报「可能卡住」（无法中断，只能提示）
STALL_SECONDS = 45.0
# 短于该长度的段不单独做声纹识别，沿用当前说话人
MIN_EMBED_SECONDS = 0.8


class AsrQueue(QObject):
    """实时识别队列（单工作线程）。"""

    segment_done = Signal(str, str, float, float, object)   # session_id, text, start_s, end_s, speaker
    segment_empty = Signal(str, float, float)               # session_id, start_s, end_s（识别为空）
    pending_changed = Signal(int)                           # 待识别段数
    overflow = Signal(int)                                  # 累计丢弃段数
    stalled = Signal(float, float)                          # 段起点(秒), 耗时(秒)

    def __init__(
        self,
        asr_model,
        punc_model,
        pinyin_corrector,
        hotwords_fn: Callable[[], str],
        speaker_mgr=None,
        parent=None,
    ):
        super().__init__(parent)
        self._asr = asr_model
        self._punc = punc_model
        self._pinyin = pinyin_corrector
        self._hotwords_fn = hotwords_fn
        self._speaker_mgr = speaker_mgr

        self._jobs: "queue.Queue" = queue.Queue()
        self._running = True
        self._dropped = 0
        self._pending = 0
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="asr-queue", daemon=True)
        self._thread.start()

    # ----- 对外接口 -----

    @property
    def pending(self) -> int:
        """未完成的段数（排队 + 正在识别）。跨线程可读，但状态栏请以
        pending_changed 信号为准：计数归零时最后一段的结果可能还在事件队列里。"""
        return self._pending

    @property
    def dropped(self) -> int:
        return self._dropped

    def set_speaker_mgr(self, speaker_mgr) -> None:
        self._speaker_mgr = speaker_mgr

    def set_punc_model(self, punc_model) -> None:
        """标点模型晚于队列就绪时补进来（缺失时识别继续，只是没有标点）。"""
        self._punc = punc_model

    def submit(self, session_id: str, audio: np.ndarray, start_s: float, end_s: float) -> bool:
        """投递一段音频；返回 False 表示因积压被丢弃（丢的是最旧的一段）。"""
        if not self._running or audio is None or len(audio) == 0:
            return False
        with self._lock:
            dropped_now = 0
            while self._jobs.qsize() >= MAX_PENDING_SEGMENTS:
                try:
                    self._jobs.get_nowait()
                except queue.Empty:
                    break
                self._dropped += 1
                dropped_now += 1
            if dropped_now:
                # 被丢弃的段不会再被识别线程处理，计数必须同步扣掉
                self._pending = max(0, self._pending - dropped_now)
            self._jobs.put((session_id, audio, start_s, end_s))
            # pending = 已提交但尚未识别完成的段数（排队 + 正在识别的那一段）
            self._pending += 1
            pending = self._pending
        if dropped_now:
            logger.warning("识别队列积压，丢弃 %d 段旧音频（累计 %d）", dropped_now, self._dropped)
            self.overflow.emit(self._dropped)
        self.pending_changed.emit(pending)
        return dropped_now == 0

    def clear(self, reason: str = "用户取消转写") -> int:
        """丢弃所有尚未开始识别的段（正在进行的那段会跑完）。"""
        with self._lock:
            cleared = 0
            while True:
                try:
                    self._jobs.get_nowait()
                except queue.Empty:
                    break
                cleared += 1
            # 正在识别的那一段不计入清空数，它跑完后会自己减回去
            self._pending = max(0, self._pending - cleared)
            pending = self._pending
        if cleared:
            logger.info("%s，丢弃 %d 段待识别音频", reason, cleared)
            self.pending_changed.emit(pending)
        return cleared

    def shutdown(self, timeout: float = 1.0) -> None:
        self._running = False
        self.clear(reason="退出应用")
        try:
            self._jobs.put_nowait((None, None, 0.0, 0.0))
        except queue.Full:
            pass
        self._thread.join(timeout)
        if self._thread.is_alive():
            logger.warning("识别线程未在 %.1fs 内退出（后台任务会在结束后自行释放）", timeout)

    # ----- 工作线程 -----

    def _run(self) -> None:
        while self._running:
            try:
                job = self._jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            session_id, audio, start_s, end_s = job
            if session_id is None:
                break

            t0 = time.monotonic()
            try:
                text = transcribe_segment(self._asr, audio, self._hotwords_fn())
                if text:
                    text = apply_punctuation(self._punc, text)
                    if self._pinyin is not None and self._pinyin.snapshot():
                        text, corrections = self._pinyin.correct(text)
                        for original, corrected in corrections:
                            logger.info("关键词纠正: %s → %s", original, corrected)
                elapsed = time.monotonic() - t0
                if elapsed >= STALL_SECONDS:
                    logger.warning("单段识别耗时 %.1fs（起点 %.1fs）", elapsed, start_s)
                    self.stalled.emit(start_s, elapsed)
                if text:
                    self.segment_done.emit(session_id, text, start_s, end_s, self._speaker_for(audio))
                else:
                    self.segment_empty.emit(session_id, start_s, end_s)
            except Exception as error:  # 单段失败不能拖死整个队列
                logger.error("段识别失败: %s", error)
                self.segment_empty.emit(session_id, start_s, end_s)
            finally:
                # 识别结束才减计数：pending=0 才真正表示「没有待转写内容」
                with self._lock:
                    self._pending = max(0, self._pending - 1)
                    pending = self._pending
                self.pending_changed.emit(pending)

    def _speaker_for(self, audio: np.ndarray) -> Optional[str]:
        mgr = self._speaker_mgr
        if mgr is None or not mgr.is_available:
            return None
        if len(audio) >= int(16000 * MIN_EMBED_SECONDS):
            label = mgr.detect_speaker(audio)
            mgr.current_label = label
            return label
        return mgr.current_label
