"""统一离线转写管道 — VAD 切段 + SeACo-Paraformer 识别 + 标点恢复

实时 FINAL 管道 / 文件识别 / 录音结束后识别三处共用，保证行为一致。
SeACo 支持原生热词（hotword），优于纯拼音后纠错。
"""

import re

from .logger import logger

# 汉字 + 常见中文标点
_CJK_RE = re.compile(
    r"(?<=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])"
    r"\s+"
    r"(?=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])"
)

# 段边界补 150ms（与实时 VadWorker 一致，避免切掉字头字尾）
SEGMENT_PADDING_SAMPLES = int(16000 * 0.15)

# 中文句末标点：以这些结尾时合并可无缝衔接，无需插空格
_SENTENCE_END_PUNCT = "。！？；：，、"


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
    try:
        if hotwords:
            res = asr_model.generate(input=seg_audio, hotword=hotwords)
        else:
            res = asr_model.generate(input=seg_audio)
        if res and len(res) > 0:
            return clean_asr_text(res[0].get("text", "").strip())
    except Exception as e:
        logger.warning("段识别异常: %s", e)
    return ""


def transcribe_audio(
    asr_model,
    vad_model,
    audio,
    hotwords: str = "",
    on_segment=None,
    on_segment_audio=None,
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

    Returns:
        (segments: list[str], full_text: str)
    """
    try:
        res = vad_model.generate(input=audio)
        if not res or not res[0].get("value"):
            return [], ""
    except Exception as e:
        logger.warning("VAD 异常: %s", e)
        return [], ""

    segments = []
    for start_ms, end_ms in res[0]["value"]:
        # 段边界前后各补 150ms，避免切掉字头字尾（与实时 VadWorker 一致）
        s = max(0, int(start_ms * 16) - SEGMENT_PADDING_SAMPLES)
        e = min(len(audio), int(end_ms * 16) + SEGMENT_PADDING_SAMPLES)
        if e <= s:
            continue
        seg_audio = audio[s:e]
        text = transcribe_segment(asr_model, seg_audio, hotwords)
        if not text:
            continue
        segments.append(text)
        if on_segment is not None:
            on_segment(text, start_ms / 1000.0, end_ms / 1000.0)
        if on_segment_audio is not None:
            on_segment_audio(text, start_ms / 1000.0, end_ms / 1000.0, seg_audio)

    return segments, "".join(segments)


def apply_punctuation(punc_model, text: str) -> str:
    """标点恢复（失败时返回原文）。"""
    if punc_model is None or len(text) <= 1:
        return text
    try:
        res = punc_model.generate(input=text)
        if res and len(res) > 0:
            return res[0].get("text", "").strip() or text
    except Exception as e:
        logger.warning("标点恢复异常: %s", e)
    return text
