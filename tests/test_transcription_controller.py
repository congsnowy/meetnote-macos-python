"""识别运行时：队列/批量线程的装配与信号路由（用假线程，不需要模型）。"""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtWidgets import QApplication

    import app.transcription_controller as tc

    HAS_QT = True
except ImportError:  # pragma: no cover
    HAS_QT = False


class _FakeQueue(QObject):
    segment_done = Signal(str, str, float, float, object)
    segment_empty = Signal(str, float, float)
    pending_changed = Signal(int)
    overflow = Signal(int)
    stalled = Signal(float, float)

    def __init__(self, asr, punc, pinyin, hotwords_fn, speaker_mgr, parent=None):
        super().__init__(parent)
        self.pending = 0
        self.submitted = []
        self.cleared = 0
        self.shutdown_called = False
        self.punc = punc
        self.speaker = speaker_mgr

    def submit(self, session_id, audio, start_s, end_s):
        self.submitted.append((session_id, start_s, end_s))
        return True

    def clear(self):
        self.cleared += 1
        return 2

    def set_punc_model(self, model):
        self.punc = model

    def set_speaker_mgr(self, manager):
        self.speaker = manager

    def shutdown(self, timeout=1.0):
        self.shutdown_called = True


class _FakeWorker(QObject):
    progress = Signal(int, int)
    segment = Signal(str, float, float, object)
    error = Signal(str)
    finished_sig = Signal(bool)

    instances = []

    def __init__(self, data, asr, vad, punc, pinyin, hotwords="", speaker_mgr=None, parent=None):
        super().__init__(parent)
        self.data = data
        self._running = False
        _FakeWorker.instances.append(self)

    def start(self):
        self._running = True

    def isRunning(self):
        return self._running

    def cancel(self):
        self._running = False

    def wait(self, timeout=None):
        return True


@unittest.skipUnless(HAS_QT, "PySide6 未安装")
class TranscriptionControllerTest(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self._orig_queue = tc.AsrQueue
        self._orig_worker = tc.FileTranscribeWorker
        tc.AsrQueue = _FakeQueue
        tc.FileTranscribeWorker = _FakeWorker
        _FakeWorker.instances.clear()
        self.controller = tc.TranscriptionController()

    def tearDown(self):
        self.controller.shutdown()
        tc.AsrQueue = self._orig_queue
        tc.FileTranscribeWorker = self._orig_worker

    def test_ensure_queue_creates_once_and_syncs_models(self):
        events = []
        self.controller.segment_done.connect(lambda *args: events.append(args))
        queue = self.controller.ensure_queue(object(), None, None, lambda: "", None)
        self.assertIsInstance(queue, _FakeQueue)
        self.assertTrue(self.controller.queue_ready)

        queue.segment_done.emit("ses", "你好", 1.0, 2.0, None)
        self.assertEqual(len(events), 1)

        self.assertIs(
            self.controller.ensure_queue(object(), "punc", None, lambda: "", "speaker"),
            queue,
        )
        self.assertEqual(queue.punc, "punc")
        self.assertEqual(queue.speaker, "speaker")

    def test_submit_and_cancel_go_through_queue(self):
        queue = self.controller.ensure_queue(object(), None, None, lambda: "", None)
        self.assertTrue(self.controller.submit("ses", None, 1.0, 2.0))
        self.assertEqual(queue.submitted, [("ses", 1.0, 2.0)])
        self.assertEqual(self.controller.cancel_pending(), 2)

    def test_batch_routes_progress_segments_and_completion(self):
        progress, finished, errors = [], [], []
        self.controller.progress.connect(lambda *args: progress.append(args))
        self.controller.batch_finished.connect(lambda *args: finished.append(args))
        self.controller.batch_failed.connect(errors.append)

        self.assertTrue(
            self.controller.start_batch("ses_1", "/tmp/a.wav", None, None, None, None, "", None)
        )
        self.assertTrue(self.controller.batch_running())
        worker = _FakeWorker.instances[-1]

        worker.progress.emit(8000, 16000)
        self.assertEqual(progress, [("ses_1", 8000, 16000)])

        worker.error.emit("boom")
        self.assertEqual(errors, ["boom"])

        worker._running = False
        worker.finished_sig.emit(True)
        self.assertEqual(finished, [("ses_1", True)])

    def test_second_batch_is_rejected_while_running(self):
        self.assertTrue(
            self.controller.start_batch("a", "/tmp/a.wav", None, None, None, None, "", None)
        )
        self.assertFalse(
            self.controller.start_batch("b", "/tmp/b.wav", None, None, None, None, "", None)
        )

    def test_shutdown_closes_queue_and_batch(self):
        queue = self.controller.ensure_queue(object(), None, None, lambda: "", None)
        self.controller.start_batch("ses", "/tmp/a.wav", None, None, None, None, "", None)
        worker = _FakeWorker.instances[-1]
        self.controller.shutdown()
        self.assertTrue(queue.shutdown_called)
        self.assertFalse(worker.isRunning())
        self.assertFalse(self.controller.queue_ready)


if __name__ == "__main__":
    unittest.main()
