"""Qt 侧回归：串行识别队列与主窗口渲染（offscreen，不需要模型与麦克风）。

PySide6 未安装时整体跳过；这些用例覆盖的是「段模型 → 视图 / 导出」和
「段识别完成 → 信号 → 会话合并」两条主链路。
"""

import os
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

try:
    from PySide6.QtWidgets import QApplication

    from app.asr_queue import MAX_PENDING_SEGMENTS, AsrQueue
    from app.main_window import MainWindow
    from app.rendering import segment_html, transcript_html
    from app.speaker_manager import SpeakerManager
    from app.transcript import Session, Segment

    HAS_QT = True
except ImportError:  # pragma: no cover - 环境缺 PySide6 时跳过
    HAS_QT = False


class _FakeAsr:
    def __init__(self, text="你 好", delay=0.0):
        self.text = text
        self.delay = delay

    def generate(self, input=None, **kwargs):
        if self.delay:
            time.sleep(self.delay)
        return [{"text": self.text}]


def _app():
    return QApplication.instance() or QApplication([])


def _pump(app, predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return predicate()


@unittest.skipUnless(HAS_QT, "PySide6 未安装")
class AsrQueueTest(unittest.TestCase):
    def setUp(self):
        self.app = _app()
        self.queue = None

    def tearDown(self):
        if self.queue is not None:
            self.queue.shutdown(timeout=2.0)

    def test_segment_done_carries_session_and_audio_timeline(self):
        results = []
        self.queue = AsrQueue(_FakeAsr(), None, None, lambda: "", None)
        self.queue.segment_done.connect(lambda *args: results.append(args))
        self.queue.submit("ses_1", np.zeros(16000, dtype=np.float32), 1.5, 2.5)

        self.assertTrue(_pump(self.app, lambda: bool(results)))
        session_id, text, start, end, speaker = results[0]
        self.assertEqual(session_id, "ses_1")
        self.assertEqual(text, "你好")
        self.assertEqual((start, end), (1.5, 2.5))
        self.assertIsNone(speaker)

    def test_empty_text_reports_segment_empty(self):
        events = []
        self.queue = AsrQueue(_FakeAsr(text="  "), None, None, lambda: "", None)
        self.queue.segment_empty.connect(lambda *args: events.append(args))
        self.queue.submit("ses_2", np.zeros(16000, dtype=np.float32), 0.0, 1.0)

        self.assertTrue(_pump(self.app, lambda: bool(events)))
        self.assertEqual(events[0][0], "ses_2")

    def test_pending_count_returns_to_zero(self):
        self.queue = AsrQueue(_FakeAsr(delay=0.02), None, None, lambda: "", None)
        for index in range(3):
            self.queue.submit("ses", np.zeros(1600, dtype=np.float32), index, index + 1.0)
        self.assertTrue(_pump(self.app, lambda: self.queue.pending == 0, timeout=8.0))

    def test_pending_counts_in_flight_segment(self):
        # pending 要包含「正在识别的那一段」：否则界面会在最后一段跑完前就报「完成」
        import threading

        started = threading.Event()
        release = threading.Event()

        class BlockingAsr:
            def generate(self, input=None, **kwargs):
                started.set()
                release.wait(5)
                return [{"text": "你 好"}]

        self.queue = AsrQueue(BlockingAsr(), None, None, lambda: "", None)
        self.queue.submit("ses", np.zeros(16000, dtype=np.float32), 0.0, 1.0)
        self.assertTrue(started.wait(3), "识别线程未开始处理")
        self.app.processEvents()
        self.assertEqual(self.queue.pending, 1)

        release.set()
        self.assertTrue(_pump(self.app, lambda: self.queue.pending == 0))

    def test_clear_drops_queued_segments(self):
        self.queue = AsrQueue(_FakeAsr(delay=0.05), None, None, lambda: "", None)
        for index in range(8):
            self.queue.submit("ses", np.zeros(1600, dtype=np.float32), index, index + 1.0)
        cleared = self.queue.clear()
        self.assertGreater(cleared, 0)
        self.assertTrue(_pump(self.app, lambda: self.queue.pending == 0, timeout=8.0))

    def test_backlog_overflow_drops_oldest(self):
        overflows = []
        self.queue = AsrQueue(_FakeAsr(delay=0.05), None, None, lambda: "", None)
        self.queue.overflow.connect(lambda count: overflows.append(count))
        for index in range(MAX_PENDING_SEGMENTS + 6):
            self.queue.submit("ses", np.zeros(1600, dtype=np.float32), index, index + 1.0)
        self.assertTrue(_pump(self.app, lambda: bool(overflows)))
        self.assertGreaterEqual(overflows[0], 1)

    def test_backlog_overflow_pending_returns_to_zero(self):
        # 丢段只应影响队列内容：pending 必须回到 0，否则状态栏永久显示「待识别 N」
        self.queue = AsrQueue(_FakeAsr(delay=0.02), None, None, lambda: "", None)
        for index in range(MAX_PENDING_SEGMENTS + 6):
            self.queue.submit("ses", np.zeros(1600, dtype=np.float32), index, index + 1.0)
        self.assertTrue(_pump(self.app, lambda: self.queue.pending == 0, timeout=8.0))


@unittest.skipUnless(HAS_QT, "PySide6 未安装")
class MainWindowSmokeTest(unittest.TestCase):
    def setUp(self):
        self.app = _app()
        self.window = MainWindow()
        self.directory = tempfile.TemporaryDirectory()
        self.window.recordings_dir = self.directory.name
        self.session = Session(title="周会", source="live", slug="周会_1")
        self.session.minutes = "## 结论\n\n- 通过"
        self.window.store.add(self.session)

    def tearDown(self):
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()
        self.directory.cleanup()

    def test_segments_merge_and_render_from_model(self):
        self.window._on_segment_done(self.session.id, "你好。", 1.0, 2.0, "Speaker0")
        self.window._on_segment_done(self.session.id, "继续。", 2.2, 3.0, "Speaker0")
        self.assertEqual(len(self.session.segments), 1)

        self.window._render_transcript()
        plain = self.window.result_browser.toPlainText()
        self.assertIn("周会", plain)
        self.assertIn("[00:01]", plain)
        self.assertIn("你好。继续。", plain)
        self.assertIn("## 结论", plain)

    def test_markdown_and_plain_exports(self):
        self.window._on_segment_done(self.session.id, "你好。", 1.0, 2.0, "Speaker0")
        markdown = self.window._all_markdown()
        self.assertIn("# 周会", markdown)
        self.assertIn("**[00:01]** Speaker0 你好。", markdown)
        self.assertIn("## 会议纪要", markdown)

        plain = self.window._all_plain()
        self.assertIn("[00:01] Speaker0 你好。", plain)
        self.assertNotIn("## 转写", plain)

    def test_segment_html_escapes_user_text(self):
        segment = Segment(text="<script>x</script>", start=0.0, end=1.0)
        html_fragment = segment_html(segment, self.session, {})
        self.assertNotIn("<script>", html_fragment)
        self.assertIn("&lt;script&gt;", html_fragment)

    def test_transcript_html_limits_rendered_segments(self):
        for index in range(5):
            self.session.add_segment(f"第{index}句", float(index), index + 0.5, None, merge_interval=0)
        body = transcript_html([self.session], {}, max_segments=2)
        self.assertIn("仅显示最近 2 段", body)
        self.assertIn("第4句", body)
        self.assertNotIn("第2句", body)

    def test_display_name_rename_reaches_render_and_export(self):
        self.window._on_segment_done(self.session.id, "你好。", 1.0, 2.0, "Speaker0")
        self.window.models.speaker_mgr = SpeakerManager()
        self.window.models.speaker_mgr.set_display_name("Speaker0", "张三")
        self.window._render_transcript()
        self.assertIn("张三", self.window.result_browser.toPlainText())
        self.assertIn("张三 你好。", self.window._all_plain())

    def test_sessions_are_saved_to_disk(self):
        self.window._on_segment_done(self.session.id, "你好。", 1.0, 2.0, None)
        self.window.store.save(self.session)
        names = sorted(os.listdir(self.directory.name))
        self.assertIn("周会_1.json", names)
        self.assertIn("周会_1.md", names)

    def test_empty_sessions_render_blank(self):
        self.session.minutes = ""
        self.window._render_transcript()
        self.assertEqual(self.window.result_browser.toPlainText().strip(), "")

    def test_file_progress_sets_session_duration(self):
        self.window._on_file_progress(self.session.id, 8000, 16000)
        self.assertAlmostEqual(self.session.recorded_seconds, 1.0)
        self.assertIsNotNone(self.window.progress_bar)
        self.assertEqual(self.window.progress_bar.value(), 50)

    def test_status_shows_pending(self):
        self.window._update_status()
        self.assertIn("段 0", self.window.info_label.text())


if __name__ == "__main__":
    unittest.main()
