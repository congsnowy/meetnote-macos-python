"""模型运行时：加载编排、就绪路由与失败降级（假 loader / 假模型）。"""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtWidgets import QApplication

    import app.model_runtime as mr

    HAS_QT = True
except ImportError:  # pragma: no cover
    HAS_QT = False


class _FakeLoader(QObject):
    model_ready = Signal(str, object)
    status = Signal(str)
    failed = Signal(str, object)
    finished = Signal()

    instances = []

    def __init__(self, model_dir, speaker_mgr=None, parent=None):
        super().__init__(parent)
        self.model_dir = model_dir
        self.speaker_mgr = speaker_mgr
        self.asr_name = "Fake-ASR"
        self.started = False
        self.cancelled = False
        _FakeLoader.instances.append(self)

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True

    def wait(self, timeout=None):
        return True


@unittest.skipUnless(HAS_QT, "PySide6 未安装")
class ModelRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self._orig_loader = mr.ModelLoader
        mr.ModelLoader = _FakeLoader
        _FakeLoader.instances.clear()
        self._env_backup = {
            key: os.environ.get(key) for key in ("MODELSCOPE_CACHE", "HF_ENDPOINT")
        }
        self.runtime = mr.ModelRuntime(lambda: {"Speaker0": "张三"})

    def tearDown(self):
        self.runtime.shutdown()
        mr.ModelLoader = self._orig_loader
        for key, value in self._env_backup.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_load_starts_loader_and_sets_environment(self):
        statuses = []
        self.runtime.status.connect(statuses.append)
        self.runtime.load()
        loader = _FakeLoader.instances[-1]
        self.assertTrue(loader.started)
        self.assertIs(self.runtime.loader, loader)
        self.assertIsNotNone(self.runtime.speaker_mgr)
        self.assertEqual(self.runtime.speaker_mgr.display_names, {"Speaker0": "张三"})
        loader.status.emit("加载中")
        self.assertIn("加载中", statuses)

    def test_model_ready_populates_state_and_routes(self):
        started, finished, punc, speaker = [], [], [], []
        self.runtime.progress_started.connect(lambda: started.append(1))
        self.runtime.progress_finished.connect(lambda: finished.append(1))
        self.runtime.punc_ready.connect(punc.append)
        self.runtime.speaker_ready.connect(speaker.append)
        self.runtime.load()
        loader = _FakeLoader.instances[-1]
        self.assertEqual(len(started), 1)

        vad, asr, punc_model = object(), object(), object()
        loader.model_ready.emit("vad", vad)
        self.assertIs(self.runtime.vad_model, vad)
        loader.model_ready.emit("asr", asr)
        self.assertIs(self.runtime.asr_model, asr)
        self.assertEqual(len(finished), 1)
        loader.model_ready.emit("punc", punc_model)
        self.assertEqual(punc, [punc_model])
        loader.model_ready.emit("speaker", self.runtime.speaker_mgr)
        self.assertEqual(len(speaker), 1)

    def test_finished_reports_missing_core_models(self):
        missing = []
        self.runtime.all_finished.connect(missing.append)
        self.runtime.load()
        loader = _FakeLoader.instances[-1]
        loader.finished.emit()
        self.assertEqual(missing, [["语音检测", "语音识别"]])
        loader.model_ready.emit("vad", object())
        loader.model_ready.emit("asr", object())
        loader.finished.emit()
        self.assertEqual(missing[-1], [])

    def test_failed_model_is_forwarded(self):
        failures = []
        self.runtime.model_failed.connect(lambda name, error: failures.append((name, error)))
        self.runtime.load()
        _FakeLoader.instances[-1].failed.emit("punc", RuntimeError("boom"))
        self.assertEqual(failures[0][0], "punc")

    def test_engine_name_falls_back_before_load(self):
        self.assertEqual(self.runtime.engine_name(), "FunASR SeACo-Paraformer")
        self.runtime.load()
        self.assertEqual(self.runtime.engine_name(), "FunASR Fake-ASR")

    def test_shutdown_cancels_loader(self):
        self.runtime.load()
        loader = _FakeLoader.instances[-1]
        self.runtime.shutdown()
        self.assertTrue(loader.cancelled)
        self.assertIsNone(self.runtime.asr_model)


if __name__ == "__main__":
    unittest.main()
