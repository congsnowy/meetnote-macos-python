"""统一离线转写管道 — VAD 切段 + SeACo-Paraformer 识别 + 标点恢复。

实时 FINAL 管道 / 文件识别 / 录音结束后识别三处共用，保证行为一致。
SeACo 支持原生热词（hotword），优于纯拼音后纠错。

所有模型调用都经过 MODEL_LOCK 串行化：实时队列、文件线程、声纹线程共享
同一批 AutoModel 实例，FunASR 与 CAM++ 都不是并发安全的。
"""

import re
import threading
from typing import Callable, List, Optional, Tuple

from .logger import logger

SAMPLE_RATE = 16000
# 段边界补 150ms，避免切掉字头字尾；相邻段间隔更短时按间隔的一半裁剪，绝不重叠
SEGMENT_PADDING_MS = 150.0
MIN_SEGMENT_SECONDS = 0.3

# 中文句末标点：以这些结尾时合并可无缝衔接，无需插空格
_SENTENCE_END_PUNCT = "。！？；：，、"

# 汉字 + 常见中文标点
_CJK_RE = re.compile(
    r"(?<=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])"
    r"\s+"
    r"(?=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])"
)

# 所有模型调用的全局串行闸门（可重入，便于组合调用）
MODEL_LOCK = threading.RLock()


def join_segment_texts(a: str, b: str) -> str:
    """拼接两段识别文本：前句以中文标点结尾则直接相接，否则用空格分隔。"""
    if not a:
        return b
    if not b:
        return a
    if a[-1] in _SENTENCE_END_PUNCT:
        return a + b
    return f"{a} {b}"


def clean_asr_text(text: str) -> str:
    """清理 ASR 输出的杂散空格（SeACo 在 funasr 1.3.3 中每个字之间带空格）。

    只去除「汉字/中文标点」之间的空格，保留英文单词之间的空格。
    """
    if not text:
        return text
    text = _CJK_RE.sub("", text)
    return text.strip()


def hotword_string(keywords) -> str:
    """把关键词集合转成 SeACo hotword 参数（空格分隔）。"""
    if not keywords:
        return ""
    return " ".join(sorted(keywords))


def transcribe_segment(asr_model, seg_audio, hotwords: str = "") -> str:
    """对单个语音段做离线识别，返回清理后的文本。"""
    if asr_model is None or seg_audio is None or len(seg_audio) == 0:
        return ""
    try:
        with MODEL_LOCK:
            if hotwords:
                res = asr_model.generate(input=seg_audio, hotword=hotwords)
            else:
                res = asr_model.generate(input=seg_audio)
        if res and len(res) > 0:
            return clean_asr_text(res[0].get("text", "").strip())
    except Exception as e:
        logger.warning("段识别异常: %s", e)
    return ""


def apply_punctuation(punc_model, text: str) -> str:
    """标点恢复（失败时返回原文）。"""
    if punc_model is None or len(text) <= 1:
        return text
    try:
        with MODEL_LOCK:
            res = punc_model.generate(input=text)
        if res and len(res) > 0:
            return res[0].get("text", "").strip() or text
    except Exception as e:
        logger.warning("标点恢复异常: %s", e)
    return text


def detect_spans(vad_model, audio, sample_rate: int = SAMPLE_RATE) -> List[Tuple[float, float]]:
    """离线 VAD 切段，返回 [(start_ms, end_ms), ...]（毫秒，绝对时间）。"""
    if vad_model is None or audio is None or len(audio) == 0:
        return []
    try:
        with MODEL_LOCK:
            res = vad_model.generate(input=audio)
    except Exception as e:
        logger.warning("VAD 异常: %s", e)
        return []
    if not res or not res[0].get("value"):
        return []
    spans = []
    for item in res[0]["value"]:
        try:
            start_ms, end_ms = float(item[0]), float(item[1])
        except (TypeError, ValueError, IndexError):
            continue
        if end_ms > start_ms:
            spans.append((start_ms, end_ms))
    return spans


def padded_intervals(
    spans: List[Tuple[float, float]],
    sample_rate: int = SAMPLE_RATE,
    total_samples: Optional[int] = None,
    padding_ms: float = SEGMENT_PADDING_MS,
) -> List[Tuple[int, int]]:
    """按相邻段间隔裁剪 padding，返回每段的样本区间 [start, end)。

    每侧最多补 padding_ms，但不超过与相邻段间隔的一半，因此相邻段切出的
    音频永不重叠（重叠会让同一音节被识别两次，表现为句尾重复字）。
    再以「上一段实际终点」兜底，即使 VAD 给出互相重叠的区间也不会重叠。
    """
    intervals = []
    last_end = None
    for index, (start_ms, end_ms) in enumerate(spans):
        prev_end = spans[index - 1][1] if index > 0 else None
        next_start = spans[index + 1][0] if index + 1 < len(spans) else None

        pad_start = padding_ms
        if prev_end is not None:
            pad_start = min(padding_ms, max(0.0, (start_ms - prev_end) / 2.0))
        pad_end = padding_ms
        if next_start is not None:
            pad_end = min(padding_ms, max(0.0, (next_start - end_ms) / 2.0))

        start = int((start_ms - pad_start) / 1000.0 * sample_rate)
        end = int((end_ms + pad_end) / 1000.0 * sample_rate)
        if last_end is not None:
            start = max(start, last_end)
        start = max(0, start)
        if total_samples is not None:
            end = min(int(total_samples), end)
        end = max(start, end)
        intervals.append((start, end))
        last_end = end
    return intervals


def padded_bounds(
    spans: List[Tuple[float, float]],
    index: int,
    sample_rate: int = SAMPLE_RATE,
    total_samples: Optional[int] = None,
    padding_ms: float = SEGMENT_PADDING_MS,
) -> Tuple[int, int]:
    """单段样本区间（见 padded_intervals）。"""
    return padded_intervals(spans, sample_rate, total_samples, padding_ms)[index]



def transcribe_audio(
    asr_model,
    vad_model,
    audio,
    hotwords: str = "",
    on_segment=None,
    on_segment_audio=None,
    sample_rate: int = SAMPLE_RATE,
    should_stop: Optional[Callable[[], bool]] = None,
):
    """离线识别整段音频（文件/批量识别共用）。

    Args:
        asr_model: SeACo-Paraformer 模型
        vad_model: fsmn-vad 模型（离线模式）
        audio: 16kHz float32 音频
        hotwords: SeACo 热词字符串
        on_segment: 可选回调 fn(text, start_s, end_s)
        on_segment_audio: 可选回调 fn(text, start_s, end_s, seg_audio)，
            额外携带段音频，供声纹识别等需要音频的下游使用
        sample_rate: 采样率（默认 16kHz）
        should_stop: 可选回调，返回 True 时提前结束（取消转写）

    Returns:
        [(text, start_s, end_s), ...]，时间取 VAD 边界（不含 padding）
    """
    spans = detect_spans(vad_model, audio, sample_rate)
    if not spans:
        return []

    results = []
    total = len(audio)
    intervals = padded_intervals(spans, sample_rate, total)
    for index, (start_ms, end_ms) in enumerate(spans):
        if should_stop is not None and should_stop():
            break
        if (end_ms - start_ms) / 1000.0 < MIN_SEGMENT_SECONDS:
            continue
        start_s, end_s = start_ms / 1000.0, end_ms / 1000.0
        offset, limit = intervals[index]
        seg_audio = audio[offset:limit]
        if len(seg_audio) == 0:
            continue
        text = transcribe_segment(asr_model, seg_audio, hotwords)
        if not text:
            continue
        results.append((text, start_s, end_s))
        if on_segment is not None:
            on_segment(text, start_s, end_s)
        if on_segment_audio is not None:
            on_segment_audio(text, start_s, end_s, seg_audio)
    return results
