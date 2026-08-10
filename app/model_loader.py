"""后台模型加载线程 — 启动后逐个预加载，避免首次录音卡顿。"""

import time

from PySide6.QtCore import QThread, Signal

from .logger import logger


class ModelLoader(QThread):
    """按顺序加载：fsmn-vad(轻) → SeACo-Paraformer(主) → ct-punc → CAM++ 声纹。

    每个模型就绪后通过 model_ready 信号上报，main_window 逐个启用，
    录音按钮在主 ASR 就绪后即可用，其余模型继续后台加载。
    """

    model_ready = Signal(str, object)   # (name, model)
    status = Signal(str)                # 状态文本
    failed = Signal(str, object)        # (name, exception)
    finished = Signal()                 # 全部完成（含失败降级）

    def __init__(self, model_dir, pinyin_keywords=None, parent=None):
        super().__init__(parent)
        self._model_dir = model_dir
        self._pinyin_keywords = pinyin_keywords or []
        self.asr_model = None
        self.vad_model = None
        self.punc_model = None
        self.speaker_mgr = None

    def run(self):
        self._load_vad()
        self._load_asr()
        self._load_punc()
        self._load_speaker()
        self.finished.emit()

    # ----- 各模型加载 -----

    def _load_vad(self):
        try:
            self.status.emit("正在加载语音检测模型（fsmn-vad）…")
            t0 = time.time()
            from funasr import AutoModel
            self.vad_model = AutoModel(
                model="fsmn-vad",
                model_dir=self._model_dir,
                disable_update=True,
            )
            logger.info("fsmn-vad 加载完成: %.1fs", time.time() - t0)
            self.model_ready.emit("vad", self.vad_model)
        except Exception as e:
            logger.error("fsmn-vad 加载失败: %s", e)
            self.failed.emit("vad", e)

    def _load_asr(self):
        try:
            self.status.emit("正在加载语音识别模型（SeACo-Paraformer）…")
            t0 = time.time()
            from funasr import AutoModel
            self.asr_model = AutoModel(
                model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
                model_dir=self._model_dir,
                disable_update=True,
            )
            logger.info("SeACo-Paraformer 加载完成: %.1fs", time.time() - t0)
            self.model_ready.emit("asr", self.asr_model)
        except Exception as e:
            logger.error("SeACo-Paraformer 加载失败: %s", e)
            self.failed.emit("asr", e)

    def _load_punc(self):
        try:
            self.status.emit("正在加载标点模型（ct-punc）…")
            t0 = time.time()
            from funasr import AutoModel
            self.punc_model = AutoModel(
                model="ct-punc",
                model_dir=self._model_dir,
                disable_update=True,
            )
            logger.info("ct-punc 加载完成: %.1fs", time.time() - t0)
            self.model_ready.emit("punc", self.punc_model)
        except Exception as e:
            logger.error("ct-punc 加载失败: %s", e)
            self.failed.emit("punc", e)

    def _load_speaker(self):
        try:
            self.status.emit("正在加载声纹识别模型（CAM++）…")
            t0 = time.time()
            from .speaker_manager import SpeakerManager
            self.speaker_mgr = SpeakerManager(model_dir=self._model_dir)
            self.speaker_mgr.ensure_model()
            logger.info("CAM++ 加载完成: %.1fs", time.time() - t0)
            self.model_ready.emit("speaker", self.speaker_mgr)
        except Exception as e:
            logger.error("CAM++ 加载失败: %s", e)
            self.failed.emit("speaker", e)
