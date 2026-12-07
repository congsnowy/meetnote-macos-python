"""VadWorker 流式切段的回归测试（假 VAD，不需要真模型与麦克风）。"""

import os
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

try:
    from PySide6.QtWidgets import QApplication

    from app.stream_worker import VadWorker

    HAS_QT = True
except ImportError:  # pragma: no cover
    HAS_QT = False


class FakeStreamVad:
    """按累计音频时长返回 fsmn-vad 风格事件（绝对毫秒）。"""

    def __init__(self, plan):
        self.plan = list(plan)
        self.time_ms = 0.0
        self.index = 0
        self.open = False

    def generate(self, input=None, cache=None, is_final=False, chunk_size=None, **kwargs):
        self.time_ms += len(input) / 16.0
        events = []
        while self.index < len(self.plan):
            start_ms, end_ms = self.plan[self.index]
            if not self.open and self.time_ms >= start_ms:
                self.open = True
                events.append([start_ms, -1])
            if self.open and self.time_ms >= end_ms:
                self.open = False
                events.append([-1, end_ms])
                self.index += 1
                continue
            break
        return [{"value": events}]


def _pump(app, predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


@unittest.skipUnless(HAS_QT, "PySide6 未安装")
class VadWorkerTest(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.worker = None

    def tearDown(self):
        if self.worker is not None:
            self.worker.request_stop()
            self.worker.wait(3000)

    def run_worker(self, plan, total_ms, chunk_ms=200):
        self.worker = VadWorker(FakeStreamVad(plan), sample_rate=16000)
        segments = []
        self.worker.segment_ready.connect(lambda *args: segments.append(args))
        self.worker.start()

        chunk = np.zeros(int(16000 * chunk_ms / 1000), dtype=np.float32)
        for _ in range(int(total_ms / chunk_ms)):
            self.worker.feed(chunk)
            self.app.processEvents()
            time.sleep(0.002)

        def drained():
            return self.worker._queue.empty() and not self.worker._pending

        self.assertTrue(_pump(self.app, drained, timeout=5.0), "音频未被消费完")
        self.worker.request_stop()
        self.assertTrue(self.worker.wait(3000), "VAD 线程未能退出")
        # 停止时冲刷出的尾段是以跨线程信号送回来的：先排空事件，再丢弃 worker 引用，
        # 否则 QThread 被回收时排队中的 segment_ready 会一起丢掉
        self.app.processEvents()
        self.app.processEvents()
        result = list(segments)
        self.worker = None
        return result

    def test_segments_carry_audio_timeline_boundaries(self):
        segments = self.run_worker([(500.0, 1000.0), (1400.0, 2000.0)], total_ms=2400)
        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[0][1], 0.5, places=3)
        self.assertAlmostEqual(segments[0][2], 1.0, places=3)
        self.assertAlmostEqual(segments[1][1], 1.4, places=3)
        self.assertAlmostEqual(segments[1][2], 2.0, places=3)

    def test_segment_audio_has_padding_but_stays_short(self):
        segments = self.run_worker([(1000.0, 1500.0)], total_ms=2000)
        self.assertEqual(len(segments), 1)
        audio, start_s, end_s = segments[0]
        expected = int(16000 * (end_s - start_s))
        # 边界各补 150ms，但受总音频长度限制，不应超出 300ms 的额外样本
        self.assertGreaterEqual(len(audio), expected)
        self.assertLessEqual(len(audio), expected + int(16000 * 0.35))

    def test_stop_flushes_open_segment(self):
        # 语音开始后未等 VAD 报结束就停止：残留段要被冲刷出来
        segments = self.run_worker([(500.0, 5000.0)], total_ms=1600)
        self.assertEqual(len(segments), 1)
        self.assertAlmostEqual(segments[0][1], 0.5, places=3)
        self.assertGreater(segments[0][2], 1.0)


if __name__ == "__main__":
    unittest.main()
