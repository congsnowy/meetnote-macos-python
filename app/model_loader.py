"""后台模型加载线程 — 启动后逐个预加载，避免首次录音卡顿。

加载顺序：fsmn-vad（轻）→ SeACo-Paraformer（主）→ ct-punc → CAM++ 声纹。
每个模型就绪后通过 model_ready 上报，主 ASR 就绪即可录音。
支持 cancel()：退出应用时不再继续加载后续模型（已加载的保持可用）。
"""

import os
import time

from PySide6.QtCore import QThread, Signal

from .logger import logger

# 可选的加载阶段（按顺序执行）；惰性加载时只传入需要的阶段
STAGES = ("vad", "asr", "punc", "speaker")

# 主 ASR 候选：SeACo 优先，失败时退到普通 Paraformer，避免整机不可用
ASR_CANDIDATES = [
    ("iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch", "SeACo-Paraformer-large"),
    ("paraformer-zh", "Paraformer-zh"),
]


class ModelLoader(QThread):
    model_ready = Signal(str, object)   # (name, model)
    status = Signal(str)                # 状态文本
    failed = Signal(str, object)        # (name, exception)
    finished = Signal()                 # 全部完成（含失败降级）

    def __init__(self, model_dir, speaker_mgr=None, pinyin_keywords=None, parent=None,
                 stages=STAGES):
        super().__init__(parent)
        self._model_dir = model_dir
        self._stages = tuple(stages)
        self._pinyin_keywords = pinyin_keywords or []
        self.asr_model = None
        self.vad_model = None
        self.punc_model = None
        self.speaker_mgr = speaker_mgr
        self.asr_name = ""
        self._cancelled = False

    def cancel(self):
        """请求停止加载后续模型（当前正在加载的那个会跑完）。"""
        self._cancelled = True

    def run(self):
        for stage in self._stages:
            getattr(self, f"_load_{stage}")()
        self.finished.emit()

    # ----- 各模型加载 -----

    def _stopped(self) -> bool:
        return self._cancelled

    def _load_vad(self):
        if self._stopped():
            return
        try:
            self.status.emit("正在加载语音检测模型（fsmn-vad）…")
            t0 = time.time()
            from funasr import AutoModel
            self.vad_model = AutoModel(
                model="fsmn-vad",
                model_dir=self._model_dir,
                disable_update=True,
                device="cpu",
            )
            logger.info("fsmn-vad 加载完成: %.1fs", time.time() - t0)
            self.model_ready.emit("vad", self.vad_model)
        except Exception as error:
            logger.error("fsmn-vad 加载失败: %s", error, exc_info=True)
            self.failed.emit("vad", error)

    def _load_asr(self):
        for model_id, label in ASR_CANDIDATES:
            if self._stopped():
                return
            try:
                self.status.emit(f"正在加载语音识别模型（{label}）…")
                t0 = time.time()
                from funasr import AutoModel
                model = AutoModel(
                    model=model_id,
                    model_dir=self._model_dir,
                    disable_update=True,
                    device="cpu",
                )
                self.asr_model = model
                self.asr_name = label
                logger.info("%s 加载完成: %.1fs", label, time.time() - t0)
                self.model_ready.emit("asr", model)
                return
            except Exception as error:
                logger.error("%s 加载失败: %s", label, error, exc_info=True)
                self.asr_model = None
                self.failed.emit("asr", error)

    def _load_punc(self):
        if self._stopped():
            return
        try:
            self.status.emit("正在加载标点模型（ct-punc）…")
            t0 = time.time()
            from funasr import AutoModel
            # ct-punc-c（中文小模型，约 293MB）对比 ct-punc（cn-en large，约 1.1GB）：
            # 实测中文标点质量相当，英文/路径场景反而更稳，加载快约 13s
            punc_id = os.environ.get("FUNASR_PUNC_MODEL", "ct-punc-c")
            self.punc_model = AutoModel(
                model=punc_id,
                model_dir=self._model_dir,
                disable_update=True,
                device="cpu",
            )
            logger.info("%s 加载完成: %.1fs", punc_id, time.time() - t0)
            self.model_ready.emit("punc", self.punc_model)
        except Exception as error:
            logger.error("ct-punc 加载失败: %s", error, exc_info=True)
            self.failed.emit("punc", error)

    def _load_speaker(self):
        if self._stopped():
            return
        try:
            self.status.emit("正在加载声纹识别模型（CAM++）…")
            t0 = time.time()
            from .speaker_manager import SpeakerManager
            if self.speaker_mgr is None:
                self.speaker_mgr = SpeakerManager(model_dir=self._model_dir)
            self.speaker_mgr.ensure_model()
            logger.info("CAM++ 加载完成: %.1fs", time.time() - t0)
            self.model_ready.emit("speaker", self.speaker_mgr)
        except Exception as error:
            logger.error("CAM++ 加载失败: %s", error, exc_info=True)
            self.failed.emit("speaker", error)
