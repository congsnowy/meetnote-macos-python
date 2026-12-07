"""切段与离线管道的回归测试（用假模型，不需要真模型与麦克风）。"""

import unittest

import numpy as np

from app.transcribe import (
    SEGMENT_PADDING_MS,
    clean_asr_text,
    detect_spans,
    hotword_string,
    join_segment_texts,
    padded_bounds,
    padded_intervals,
    transcribe_audio,
)


def samples(ms, rate=16000):
    return int(ms / 1000 * rate)


class FakeVad:
    def __init__(self, spans):
        self.spans = spans
        self.calls = 0

    def generate(self, input=None, **kwargs):
        self.calls += 1
        return [{"value": self.spans}]


class FakeAsr:
    """返回该段样本数，便于验证切段覆盖情况。"""

    def __init__(self):
        self.slices = []

    def generate(self, input=None, hotword=None, **kwargs):
        self.slices.append(input)
        return [{"text": str(len(input))}]


class PaddedBoundsTest(unittest.TestCase):
    TOTAL = samples(6000)

    def check_no_overlap(self, spans):
        intervals = padded_intervals(spans, total_samples=self.TOTAL)
        for i in range(len(intervals) - 1):
            self.assertLessEqual(
                intervals[i][1], intervals[i + 1][0],
                f"段 {i} 与 {i + 1} 的音频重叠：{intervals}",
            )
        return intervals

    def test_short_gap_never_overlaps(self):
        # 间隔 200ms 是历史上会产生 100ms 重叠（重复半个字）的场景
        spans = [(1000.0, 2000.0), (2200.0, 3000.0)]
        start0, end0 = padded_bounds(spans, 0, total_samples=self.TOTAL)
        start1, end1 = padded_bounds(spans, 1, total_samples=self.TOTAL)
        self.assertEqual(end0, start1)
        self.assertEqual(end0, samples(2100))
        self.check_no_overlap(spans)

    def test_long_gap_keeps_full_padding(self):
        spans = [(1000.0, 2000.0), (5000.0, 6000.0)]
        start0, end0 = padded_bounds(spans, 0, total_samples=self.TOTAL)
        start1, end1 = padded_bounds(spans, 1, total_samples=self.TOTAL)
        self.assertEqual(end0, samples(2000 + SEGMENT_PADDING_MS))
        self.assertEqual(start1, samples(5000 - SEGMENT_PADDING_MS))

    def test_back_to_back_segments_touch_without_overlap(self):
        spans = [(1000.0, 2000.0), (2000.0, 3000.0)]
        self.check_no_overlap(spans)

    def test_three_segments_with_mixed_gaps(self):
        spans = [(500.0, 900.0), (1000.0, 1800.0), (1750.0, 2200.0)]
        self.check_no_overlap(spans)

    def test_overlapping_vad_spans_are_clamped(self):
        # VAD 偶发给出互相重叠的区间时，切出的音频仍不能重叠
        spans = [(1000.0, 2000.0), (1500.0, 2500.0), (2400.0, 3000.0)]
        intervals = self.check_no_overlap(spans)
        self.assertEqual(intervals[0][1], intervals[1][0])

    def test_single_segment_gets_full_padding(self):
        spans = [(1000.0, 2000.0)]
        start, end = padded_bounds(spans, 0, total_samples=self.TOTAL)
        self.assertEqual(start, samples(1000 - SEGMENT_PADDING_MS))
        self.assertEqual(end, samples(2000 + SEGMENT_PADDING_MS))

    def test_first_segment_start_clamped_to_zero(self):
        spans = [(50.0, 800.0)]
        start, _ = padded_bounds(spans, 0, total_samples=self.TOTAL)
        self.assertEqual(start, 0)

    def test_end_clamped_to_audio_length(self):
        spans = [(1000.0, 5990.0)]
        _, end = padded_bounds(spans, 0, total_samples=self.TOTAL)
        self.assertEqual(end, self.TOTAL)


class TranscribeAudioTest(unittest.TestCase):
    def test_returns_vad_boundaries_and_covers_each_segment(self):
        spans = [(1000.0, 2000.0), (2200.0, 3000.0)]
        audio = np.zeros(samples(4000), dtype=np.float32)
        asr = FakeAsr()
        slices = []

        results = transcribe_audio(
            asr, FakeVad(spans), audio,
            on_segment_audio=lambda text, s, e, seg: slices.append((s, e, len(seg))),
        )

        self.assertEqual([round(item[1], 3) for item in results], [1.0, 2.2])
        self.assertEqual([round(item[2], 3) for item in results], [2.0, 3.0])
        self.assertEqual(len(slices), 2)
        offsets = []
        for index, (_, _, length) in enumerate(slices):
            start, _end = padded_bounds(spans, index, total_samples=len(audio))
            offsets.append((start, start + length))
        self.assertLessEqual(offsets[0][1], offsets[1][0])

    def test_short_segments_are_skipped(self):
        spans = [(1000.0, 1100.0), (2000.0, 3000.0)]
        audio = np.zeros(samples(4000), dtype=np.float32)
        results = transcribe_audio(FakeAsr(), FakeVad(spans), audio)
        self.assertEqual(len(results), 1)

    def test_cancel_stops_early(self):
        spans = [(1000.0, 2000.0), (3000.0, 4000.0), (5000.0, 6000.0)]
        audio = np.zeros(samples(7000), dtype=np.float32)
        state = {"count": 0}

        def should_stop():
            return state["count"] >= 1

        def on_segment(text, start_s, end_s):
            state["count"] += 1

        results = transcribe_audio(
            FakeAsr(), FakeVad(spans), audio,
            on_segment=on_segment, should_stop=should_stop,
        )
        self.assertEqual(len(results), 1)

    def test_no_speech_returns_empty(self):
        audio = np.zeros(samples(1000), dtype=np.float32)
        self.assertEqual(transcribe_audio(FakeAsr(), FakeVad([]), audio), [])

    def test_vad_failure_is_swallowed(self):
        class BrokenVad:
            def generate(self, **kwargs):
                raise RuntimeError("boom")

        audio = np.zeros(samples(1000), dtype=np.float32)
        self.assertEqual(detect_spans(BrokenVad(), audio), [])
        self.assertEqual(transcribe_audio(FakeAsr(), BrokenVad(), audio), [])

    def test_asr_failure_yields_empty_text(self):
        class BrokenAsr:
            def generate(self, **kwargs):
                raise RuntimeError("boom")

        audio = np.zeros(samples(4000), dtype=np.float32)
        results = transcribe_audio(BrokenAsr(), FakeVad([(1000.0, 2000.0)]), audio)
        self.assertEqual(results, [])


class TextHelpersTest(unittest.TestCase):
    def test_clean_asr_text_removes_cjk_spaces_only(self):
        self.assertEqual(clean_asr_text("小 刚 说 hello world"), "小刚说 hello world")
        self.assertEqual(clean_asr_text(" 你 好 ， 世 界 "), "你好，世界")
        self.assertEqual(clean_asr_text(""), "")

    def test_join_segment_texts(self):
        self.assertEqual(join_segment_texts("", "你好"), "你好")
        self.assertEqual(join_segment_texts("你好", ""), "你好")
        self.assertEqual(join_segment_texts("你好。", "再见"), "你好。再见")
        self.assertEqual(join_segment_texts("你好", "再见"), "你好 再见")

    def test_hotword_string(self):
        self.assertEqual(hotword_string([]), "")
        self.assertEqual(hotword_string(["小刚", "炼钢"]), "小刚 炼钢")


if __name__ == "__main__":
    unittest.main()
