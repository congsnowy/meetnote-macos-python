"""后台文件/批量转写线程 — 统一离线管道，带进度与取消。

data 可为文件路径(str) 或 16kHz float32 ndarray（内存音频）。
每段做标点 + 拼音纠错 + 声纹识别（speaker_mgr 提供时），输出带说话人标签的多行文本。
"""

import numpy as np
from PySide6.QtCore import QThread, Signal

from .file_handler import read_audio_file
from .transcribe import apply_punctuation, clean_asr_text, join_segment_texts, transcribe_audio

# 同一说话人相邻段合并时间窗（秒）：间隔更短则拼到同一条结果（与实时路径一致）
MERGE_INTERVAL_S = 5.0


class FileTranscribeWorker(QThread):
    progress = Signal(int, int)      # (current_samples, total_samples)
    result_ready = Signal(str)       # 完整文本（每段一行，带 [mm:ss] 与说话人标签）
    error = Signal(str)
    finished_sig = Signal()

    def __init__(
        self,
        data,
        asr_model,
        vad_model,
        punc_model,
        pinyin_ckr,
        hotwords="",
        speaker_mgr=None,
        parent=None,
    ):
        super().__init__(parent)
        self.data = data
        self.asr_model = asr_model
        self.vad_model = vad_model
        self.punc_model = punc_model
        self.pinyin_ckr = pinyin_ckr
        self.hotwords = hotwords
        self.speaker_mgr = speaker_mgr
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            if isinstance(self.data, (str, bytes)):
                audio = read_audio_file(str(self.data))
            else:
                audio = np.asarray(self.data, dtype=np.float32)
        except Exception as e:
            self.error.emit(str(e))
            return

        total = len(audio)
        if total == 0:
            self.error.emit("音频为空")
            return

        # 声纹模型按需加载（工作线程内，不阻塞 UI）；失败则降级为无声纹标注
        if self.speaker_mgr is not None:
            try:
                self.speaker_mgr.ensure_model()
            except Exception:
                self.speaker_mgr = None

        lines = []
        # 上一段的说话人/结束时间/起始时间/文本（用于相邻同说话人段合并）
        last = {"label": None, "end_s": None, "start_s": 0, "text": ""}

        def on_segment_audio(text, s, e, seg_audio):
            if self._cancel:
                return
            # 每段标点 + 拼音纠错（与实时 _commit_task 一致）
            text = apply_punctuation(self.punc_model, clean_asr_text(text))
            if self.pinyin_ckr and text:
                text, _ = self.pinyin_ckr.correct(text)
            # 声纹：段 < 0.8s 不识别，沿用当前说话人
            display = ""
            label = None
            mgr = self.speaker_mgr
            if mgr is not None and mgr.is_available:
                if len(seg_audio) >= int(16000 * 0.8):
                    label = mgr.detect_speaker(seg_audio)
                    mgr.current_label = label
                    mgr.add_audio_duration(len(seg_audio) / 16000)
                else:
                    label = mgr.current_label
                if label:
                    display = mgr.get_display_name(label)
            mm, ss = int(s) // 60, int(s) % 60
            prefix = f"[{mm:02d}:{ss:02d}]"
            # 相邻同说话人段合并（label 一致 + 间隔在窗口内），保留起始时间戳；
            # label 为 None（无声纹降级）时同样按时间窗合并，与实时路径行为一致
            if (
                last["end_s"] is not None
                and label == last["label"]
                and s - last["end_s"] < MERGE_INTERVAL_S
            ):
                last["text"] = join_segment_texts(last["text"], text)
                # end_s 更新到最新一句（间隔按相邻两句计算），start_s 保留为块首时间戳
                last["end_s"] = e
                mm0, ss0 = int(last["start_s"]) // 60, int(last["start_s"]) % 60
                last_prefix = f"[{mm0:02d}:{ss0:02d}]"
                lines[-1] = f"{last_prefix} {display} {last['text']}" if display else f"{last_prefix} {last['text']}"
            else:
                line = f"{prefix} {display} {text}".rstrip() if display else f"{prefix} {text}"
                lines.append(line)
                last.update(label=label, end_s=e, start_s=s, text=text)
            self.progress.emit(int(e * 16000), total)

        # VAD 切段 + SeACo 识别 + 每段标点/纠错/声纹
        transcribe_audio(
            self.asr_model,
            self.vad_model,
            audio,
            hotwords=self.hotwords,
            on_segment_audio=on_segment_audio,
        )
        if self._cancel:
            return

        text = "\n".join(lines)
        self.progress.emit(total, total)
        self.result_ready.emit(text)
        self.finished_sig.emit()
