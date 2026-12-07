"""模型运行时：后台预热 4 个模型并持有就绪实例。

MainWindow 只负责界面提示；加载顺序、失败降级与声纹管理器复用都在这里。
"""

import os

from PySide6.QtCore import QObject, Signal

from . import paths
from .lifecycle import keep_alive_if_running
from .logger import logger
from .model_loader import ModelLoader
from .speaker_manager import SpeakerManager


class ModelRuntime(QObject):
    """模型状态的所有者：ASR / VAD / 标点 / 声纹 + 后台加载线程。"""

    status = Signal(str)
    progress_started = Signal()
    progress_finished = Signal()
    model_failed = Signal(str, object)
    all_finished = Signal(list)          # 缺失的核心模型名列表
    punc_ready = Signal(object)
    speaker_ready = Signal(object)

    def __init__(self, speaker_names_provider=None, parent=None):
        super().__init__(parent)
        self._speaker_names_provider = speaker_names_provider or (lambda: {})
        self.model_dir = paths.models_dir()
        self.asr_model = None
        self.vad_model = None
        self.punc_model = None
        self.speaker_mgr = None
        self.loader = None
        self.asr_name = ""
        self._loaded = set()
        self._pending_stages = []
        self._recognition_requested = False
        self._closing = False

    # ----- 加载 -----

    def load(self, needs_recognition: bool = True):
        """启动后台加载；仅录音模式只加载 VAD，识别模型按需补齐。"""
        os.makedirs(self.model_dir, exist_ok=True)
        os.environ["MODELSCOPE_CACHE"] = self.model_dir
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        self.progress_started.emit()

        # 声纹管理器提前建好并交给 loader 复用：录音中途模型就绪也不会换实例，
        # 已分配的 SpeakerN 标签不会从头重来
        if self.speaker_mgr is None:
            self.speaker_mgr = SpeakerManager(model_dir=self.model_dir)
            self.speaker_mgr.set_display_names(self._speaker_names_provider())

        self._recognition_requested = needs_recognition
        stages = ("vad", "asr", "punc", "speaker") if needs_recognition else ("vad",)
        self._start_loader(stages)

    def ensure_recognition_loaded(self):
        """识别功能真正被使用前补齐 ASR / 标点 / 声纹（幂等）。"""
        if self._closing or self._recognition_requested:
            return
        self._recognition_requested = True
        remaining = [name for name in ("asr", "punc", "speaker") if name not in self._loaded]
        if not remaining:
            return
        self.progress_started.emit()
        if self.loader is not None and self.loader.isRunning():
            # 当前 loader 还在跑：等它结束后再加载，避免并发写模型缓存
            self._pending_stages = remaining
        else:
            self._start_loader(remaining)

    def _start_loader(self, stages):
        loader = ModelLoader(
            self.model_dir, speaker_mgr=self.speaker_mgr, parent=self, stages=tuple(stages),
        )
        loader.model_ready.connect(self._on_model_ready)
        loader.status.connect(self.status)
        loader.failed.connect(self._on_model_failed)
        loader.finished.connect(self._on_loader_finished)
        self.loader = loader
        loader.start()

    def _on_model_ready(self, name, model):
        self._loaded.add(name)
        if name == "vad":
            self.vad_model = model
        elif name == "asr":
            self.asr_model = model
            self.asr_name = self.loader.asr_name if self.loader is not None else ""
            self.progress_finished.emit()
            self.status.emit("模型加载完成 — 选择设备后点击「开始录音」")
        elif name == "punc":
            self.punc_model = model
            self.punc_ready.emit(model)
        elif name == "speaker":
            self.speaker_mgr = model
            self.speaker_mgr.set_display_names(self._speaker_names_provider())
            self.speaker_ready.emit(model)

    def _on_model_failed(self, name, error):
        logger.error("模型 %s 加载失败（降级）: %s", name, error)
        self.model_failed.emit(name, error)

    def _on_loader_finished(self):
        if self._pending_stages:
            stages = self._pending_stages
            self._pending_stages = []
            self._start_loader(stages)
            return
        # 加载结束（含失败）都要收掉进度条，不能让它一直转
        self.progress_finished.emit()
        if not self._recognition_requested:
            return
        missing = []
        if self.vad_model is None:
            missing.append("语音检测")
        if self.asr_model is None:
            missing.append("语音识别")
        self.all_finished.emit(missing)

    # ----- 对外 -----

    def ensure_speaker_manager(self):
        if self.speaker_mgr is None:
            self.speaker_mgr = SpeakerManager(model_dir=self.model_dir)
            self.speaker_mgr.set_display_names(self._speaker_names_provider())
        return self.speaker_mgr

    def engine_name(self) -> str:
        if self.asr_name:
            return f"FunASR {self.asr_name}"
        return "FunASR SeACo-Paraformer"

    def shutdown(self):
        self._closing = True
        self._pending_stages = []
        if self.loader is not None:
            self.loader.cancel()
            keep_alive_if_running(self.loader, 3000, "模型加载线程")
        self.asr_model = None
        self.vad_model = None
        self.punc_model = None
