"""录音控制器：用假线程验证启动、音频搬运、停止与错误上报。"""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

try:
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtWidgets import QApplication

    from app.recording_controller import RecordingController

    HAS_QT = True
except ImportError:  # pragma: no cover
    HAS_QT = False


class _FakeRecorder(QObject):
    chunk_ready = Signal(object)
    error = Signal(str)
    warning = Signal(str)
    device_fallback = Signal(str)

    def __init__(self, device_index, wav_path=None, parent=None):
        super().__init__(parent)
        self.device_index = device_index
        self.wav_path = wav_path
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def wait(self, timeout=None):
        return True


class _FakeVad(QObject):
    segment_ready = Signal(object, float, float)
    vad_changed = Signal(bool)
    audio_level = Signal(float)
    overflow = Signal(int)

    def __init__(self, vad_model=None, sample_rate=16000, parent=None):
        super().__init__(parent)
        self.vad_model = vad_model
        self.sample_rate = sample_rate
        self.fed = []
        self.started = False
        self.stop_requested = False

    def start(self):
        self.started = True

    def feed(self, audio):
        self.fed.append(audio)

    def request_stop(self):
        self.stop_requested = True

    def wait(self, timeout=None):
        return True

    def isRunning(self):
        return self.started and not self.stop_requested


@unittest.skipUnless(HAS_QT, "PySide6 未安装")
class RecordingControllerTest(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.recorders = []
        self.vads = []

        def recorder_factory(device_index, wav_path=None, parent=None):
            recorder = _FakeRecorder(device_index, wav_path, parent)
            self.recorders.append(recorder)
            return recorder

        def vad_factory(vad_model=None, sample_rate=16000, parent=None):
            vad = _FakeVad(vad_model, sample_rate, parent)
            self.vads.append(vad)
            return vad

        self.controller = RecordingController(
            recorder_factory=recorder_factory,
            vad_factory=vad_factory,
        )

    def test_realtime_recording_feeds_vad_and_stops(self):
        segments = []
        self.controller.segment_ready.connect(lambda *args: segments.append(args))
        self.assertTrue(self.controller.start(0, "/tmp/a.wav", "实时识别", object()))
        self.assertTrue(self.controller.recording)

        recorder = self.recorders[-1]
        vad = self.vads[-1]
        self.assertTrue(recorder.started)
        self.assertTrue(vad.started)

        recorder.chunk_ready.emit(np.ones(1600, dtype=np.float32))
        self.controller._stream_tick()
        self.assertEqual(len(vad.fed), 1)

        vad.segment_ready.emit(np.zeros(1600, dtype=np.float32), 1.0, 2.0)
        self.assertEqual(len(segments), 1)

        mode, elapsed = self.controller.stop()
        self.assertEqual(mode, "实时识别")
        self.assertGreaterEqual(elapsed, 0.0)
        self.assertTrue(vad.stop_requested)
        self.assertTrue(recorder.stopped)
        self.assertFalse(self.controller.recording)

    def test_recording_only_mode_has_no_vad(self):
        self.controller.start(0, "/tmp/a.wav", "仅录音")
        self.assertEqual(self.vads, [])
        mode, _elapsed = self.controller.stop()
        self.assertEqual(mode, "仅录音")

    def test_recorder_error_stops_recording_and_reports(self):
        errors = []
        self.controller.error.connect(errors.append)
        self.controller.start(0, "/tmp/a.wav", "实时识别", object())
        self.recorders[-1].error.emit("设备不可用")
        self.assertEqual(errors, ["设备不可用"])
        self.assertFalse(self.controller.recording)

    def test_recorder_warnings_are_forwarded(self):
        warnings = []
        self.controller.warning.connect(warnings.append)
        self.controller.start(0, "/tmp/a.wav", "仅录音")
        self.recorders[-1].warning.emit("采集缓冲溢出")
        self.assertEqual(warnings, ["采集缓冲溢出"])
        self.controller.stop()


if __name__ == "__main__":
    unittest.main()
