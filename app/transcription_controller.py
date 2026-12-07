"""识别运行时：实时串行队列与文件/批量转写线程。

线程/队列的创建、参数装配、信号路由与收尾都在这里；界面只消费信号。
"""

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from .asr_queue import AsrQueue
from .file_worker import FileTranscribeWorker
from .lifecycle import keep_alive_if_running


class TranscriptionController(QObject):
    """实时队列（AsrQueue）与批量线程（FileTranscribeWorker）的所有者。"""

    segment_done = Signal(str, str, float, float, object)
    segment_empty = Signal(str, float, float)
    pending_changed = Signal(int)
    overflow = Signal(int)
    stalled = Signal(float, float)
    progress = Signal(str, int, int)          # session_id, 当前样本, 总样本
    batch_finished = Signal(str, bool)        # session_id, 是否正常完成
    batch_failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._queue = None
        self._batch = None

    # ----- 实时队列 -----

    @property
    def queue_ready(self) -> bool:
        return self._queue is not None

    @property
    def pending(self) -> int:
        return self._queue.pending if self._queue is not None else 0

    def ensure_queue(self, asr_model, punc_model, pinyin, hotwords_fn, speaker_mgr):
        """延迟创建串行识别队列；已存在时只同步会晚到的模型。"""
        if self._queue is None:
            self._queue = AsrQueue(
                asr_model, punc_model, pinyin, hotwords_fn, speaker_mgr, parent=self,
            )
            self._queue.segment_done.connect(self.segment_done)
            self._queue.segment_empty.connect(self.segment_empty)
            self._queue.pending_changed.connect(self.pending_changed)
            self._queue.overflow.connect(self.overflow)
            self._queue.stalled.connect(self.stalled)
        else:
            self._queue.set_punc_model(punc_model)
            self._queue.set_speaker_mgr(speaker_mgr)
        return self._queue

    def set_punc_model(self, model):
        if self._queue is not None:
            self._queue.set_punc_model(model)

    def set_speaker_manager(self, manager):
        if self._queue is not None:
            self._queue.set_speaker_mgr(manager)

    def submit(self, session_id, audio, start_s, end_s) -> bool:
        if self._queue is None:
            return False
        return self._queue.submit(session_id, audio, start_s, end_s)

    def cancel_pending(self) -> int:
        return self._queue.clear() if self._queue is not None else 0

    # ----- 文件 / 批量 -----

    def batch_running(self) -> bool:
        return self._batch is not None and self._batch.isRunning()

    def start_batch(
        self, session_id, data, asr_model, vad_model, punc_model,
        pinyin, hotwords, speaker_mgr,
    ) -> bool:
        if self.batch_running():
            return False
        worker = FileTranscribeWorker(
            data,
            asr_model,
            vad_model,
            punc_model,
            pinyin,
            hotwords=hotwords,
            speaker_mgr=speaker_mgr,
            parent=self,
        )
        worker.progress.connect(
            lambda current, total, sid=session_id: self.progress.emit(sid, current, total)
        )
        worker.segment.connect(
            lambda text, start_s, end_s, speaker, sid=session_id:
            self.segment_done.emit(sid, text, start_s, end_s, speaker)
        )
        worker.error.connect(self.batch_failed)
        worker.finished_sig.connect(
            lambda completed, sid=session_id: self.batch_finished.emit(sid, completed)
        )
        self._batch = worker
        worker.start()
        return True

    # ----- 收尾 -----

    def shutdown(self):
        """停止批量线程并关闭实时队列（在途推理跑完为止）。"""
        if self._batch is not None and self._batch.isRunning():
            self._batch.cancel()
            keep_alive_if_running(self._batch, 3000, "文件识别线程")
        self._batch = None

        # 先排空事件，再关队列，避免末尾段的排队信号丢失
        QApplication.processEvents()
        if self._queue is not None:
            self._queue.shutdown(timeout=1.5)
            self._queue = None
