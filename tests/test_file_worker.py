"""FileTranscribeWorker 回归：逐段发信号、进度、取消（假模型，直接 run()）。"""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

try:
    from PySide6.QtWidgets import QApplication

    from app.file_worker import FileTranscribeWorker

    HAS_QT = True
except ImportError:  # pragma: no cover
    HAS_QT = False


class FakeVad:
    def __init__(self, spans):
        self.spans = spans

    def generate(self, input=None, **kwargs):
        return [{"value": self.spans}]


class FakeAsr:
    def generate(self, input=None, hotword=None, **kwargs):
        return [{"text": f"你 好{len(input)}"}]


@unittest.skipUnless(HAS_QT, "PySide6 未安装")
class FileWorkerTest(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.audio = np.zeros(int(16000 * 4), dtype=np.float32)

    def run_worker(self, cancel_before=False):
        worker = FileTranscribeWorker(
            self.audio,
            FakeAsr(),
            FakeVad([(1000.0, 2000.0), (2200.0, 3000.0)]),
            None,
            None,
            hotwords="",
        )
        segments = []
        progress = []
        finished = []
        worker.segment.connect(lambda *args: segments.append(args))
        worker.progress.connect(lambda cur, total: progress.append((cur, total)))
        worker.finished_sig.connect(lambda completed: finished.append(completed))
        if cancel_before:
            worker.cancel()
        worker.run()          # 直接调用，避免线程时序
        return segments, progress, finished

    def test_emits_one_signal_per_segment_with_audio_timeline(self):
        segments, progress, finished = self.run_worker()
        self.assertEqual(len(segments), 2)
        self.assertEqual((round(segments[0][1], 3), round(segments[0][2], 3)), (1.0, 2.0))
        self.assertEqual((round(segments[1][1], 3), round(segments[1][2], 3)), (2.2, 3.0))
        self.assertIsNone(segments[0][3])          # 无 speaker mgr 时不标注
        self.assertEqual(finished, [True])
        self.assertEqual(progress[-1], (len(self.audio), len(self.audio)))

    def test_cancel_before_start_emits_no_segments(self):
        segments, _progress, finished = self.run_worker(cancel_before=True)
        self.assertEqual(segments, [])
        self.assertEqual(finished, [False])

    def test_empty_audio_reports_error(self):
        worker = FileTranscribeWorker(
            np.zeros(0, dtype=np.float32), FakeAsr(), FakeVad([]), None, None,
        )
        errors = []
        finished = []
        worker.error.connect(errors.append)
        worker.finished_sig.connect(finished.append)
        worker.run()
        self.assertEqual(errors, ["音频为空"])
        self.assertEqual(finished, [False])


if __name__ == "__main__":
    unittest.main()
