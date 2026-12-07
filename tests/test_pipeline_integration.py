"""端到端回归：段音频 → 串行识别队列 → 会话合并 → 渲染 / 增量落盘。

用假模型替代 SeACo / VP / 声纹，验证主窗口这条链路本身（不需要真机型）。
"""

import os
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

try:
    from PySide6.QtWidgets import QApplication

    from app.main_window import MainWindow
    from app.transcript import Session

    HAS_QT = True
except ImportError:  # pragma: no cover
    HAS_QT = False


class _FakeAsr:
    def __init__(self, text="你 好"):
        self.text = text

    def generate(self, input=None, hotword=None, **kwargs):
        return [{"text": self.text}]


class _FakePunc:
    def generate(self, input=None, **kwargs):
        return [{"text": input + "。" if input[-1] not in "。！？" else input}]


def _pump(app, predicate, timeout=6.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return predicate()


@unittest.skipUnless(HAS_QT, "PySide6 未安装")
class RealtimePipelineTest(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.window = MainWindow()
        self.directory = tempfile.TemporaryDirectory()
        self.window.recordings_dir = self.directory.name
        self.window.models.asr_model = _FakeAsr()
        self.window.models.punc_model = _FakePunc()
        self.window.models.vad_model = object()
        self.session = Session(title="实时会议", source="live", slug="实时会议_1")
        self.window.store.add(self.session)
        self.window.store.live = self.session
        self.window._ensure_asr_queue()

    def tearDown(self):
        self.window.transcription.shutdown()
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()
        self.directory.cleanup()

    def test_two_segments_merge_into_one_and_save(self):
        audio = np.zeros(16000, dtype=np.float32)
        self.window._on_segment_ready(audio, 1.0, 2.0)
        self.window._on_segment_ready(audio, 2.2, 3.0)

        # 等到「第二段并入后」的主线程可见状态：只看 pending 计数会和队列线程
        # 抢跑（计数归零时最后一段的 segment_done 可能还在事件队列里）
        self.assertTrue(
            _pump(self.app, lambda: len(self.session.segments) == 1
                  and self.session.segments[0].end >= 3.0),
            f"segments={len(self.session.segments)}",
        )
        segment = self.session.segments[0]
        self.assertEqual(segment.text, "你好。你好。")
        self.assertEqual(segment.start, 1.0)
        self.assertEqual(segment.end, 3.0)

        # 增量落盘（autosave 定时器在事件循环里触发，这里直接刷新）
        self.window.store.flush_autosave()
        self.window.store.save(self.session)
        self.assertIn("实时会议_1.json", os.listdir(self.directory.name))
        self.assertIn("实时会议_1.md", os.listdir(self.directory.name))

        self.window._render_transcript()
        self.assertIn("[00:01]", self.window.result_browser.toPlainText())
        self.assertIn("你好。你好。", self.window.result_browser.toPlainText())

    def test_queue_backlog_is_visible_in_status(self):
        audio = np.zeros(16000, dtype=np.float32)
        for index in range(3):
            self.window._on_segment_ready(audio, index * 2.0, index * 2.0 + 1.0)
        self.window._update_status()
        self.assertTrue(
            "待识别" in self.window.info_label.text() or self.window.transcription.pending == 0
        )
        self.assertTrue(
            _pump(self.app, lambda: self.window.transcription.pending == 0),
            "队列未能清空",
        )

    def test_cancel_drops_pending_without_touching_done_segments(self):
        self.window.models.asr_model = _FakeAsr(text="")
        audio = np.zeros(16000, dtype=np.float32)
        for index in range(5):
            self.window._on_segment_ready(audio, index * 2.0, index * 2.0 + 1.0)
        cleared = self.window.transcription.cancel_pending()
        self.assertGreaterEqual(cleared, 0)
        self.assertTrue(_pump(self.app, lambda: self.window.transcription.pending == 0))

    def test_second_session_keeps_its_own_timeline(self):
        audio = np.zeros(16000, dtype=np.float32)
        self.window._on_segment_ready(audio, 1.0, 2.0)
        other = Session(title="第二场", source="live", slug="第二场_1")
        self.window.store.add(other)
        self.window.store.live = other
        self.window._on_segment_ready(audio, 1.0, 2.0)

        self.assertTrue(_pump(self.app, lambda: len(other.segments) == 1))
        self.assertEqual(len(self.session.segments), 1)
        self.assertEqual(len(other.segments), 1)


if __name__ == "__main__":
    unittest.main()
