"""会话段模型与落盘的回归测试（不依赖模型/麦克风/Qt）。"""

import json
import os
import tempfile
import time
import unittest

from app.transcript import (
    MERGE_INTERVAL_S,
    Session,
    Segment,
    clock,
    load_session,
    save_session,
    slugify,
)


class ClockTest(unittest.TestCase):
    def test_formats(self):
        self.assertEqual(clock(0), "00:00")
        self.assertEqual(clock(9.9), "00:09")
        self.assertEqual(clock(61), "01:01")
        self.assertEqual(clock(3600), "1:00:00")
        self.assertEqual(clock(3725), "1:02:05")
        self.assertEqual(clock(-5), "00:00")


class SlugTest(unittest.TestCase):
    def test_strips_path_characters(self):
        self.assertEqual(slugify("会议/2026:10*30"), "会议20261030")
        self.assertEqual(slugify("  团队 周会  "), "团队_周会")
        self.assertEqual(slugify(""), "会议记录")
        self.assertEqual(slugify("///"), "会议记录")

    def test_length_capped(self):
        self.assertLessEqual(len(slugify("会" * 200)), 60)


class SessionMergeTest(unittest.TestCase):
    def setUp(self):
        self.session = Session(title="测试会议")

    def test_empty_text_is_ignored(self):
        index, merged = self.session.add_segment("   ", 0, 1, "Speaker0")
        self.assertIsNone(index)
        self.assertFalse(merged)
        self.assertEqual(self.session.segments, [])

    def test_same_speaker_within_window_merges(self):
        self.session.add_segment("第一句。", 0.0, 2.0, "Speaker0")
        index, merged = self.session.add_segment("第二句。", 2.5, 4.0, "Speaker0")
        self.assertTrue(merged)
        self.assertEqual(index, 0)
        self.assertEqual(len(self.session.segments), 1)
        segment = self.session.segments[0]
        self.assertEqual(segment.text, "第一句。第二句。")
        self.assertEqual(segment.start, 0.0)      # 保留块首时间戳
        self.assertEqual(segment.end, 4.0)        # 终点跟进最新一句

    def test_gap_beyond_window_starts_new_segment(self):
        self.session.add_segment("第一句。", 0.0, 2.0, "Speaker0")
        index, merged = self.session.add_segment(
            "很久以后。", 2.0 + MERGE_INTERVAL_S + 0.1, 10.0, "Speaker0"
        )
        self.assertFalse(merged)
        self.assertEqual(index, 1)
        self.assertEqual(len(self.session.segments), 2)

    def test_different_speaker_never_merges(self):
        self.session.add_segment("第一句。", 0.0, 2.0, "Speaker0")
        index, merged = self.session.add_segment("接话。", 2.1, 3.0, "Speaker1")
        self.assertFalse(merged)
        self.assertEqual(index, 1)

    def test_overlapping_timestamps_do_not_merge(self):
        # 音频时间轴倒流（乱序/重复提交）时不应把旧内容并进最后一段
        self.session.add_segment("第二句。", 5.0, 6.0, "Speaker0")
        index, merged = self.session.add_segment("第一句。", 1.0, 2.0, "Speaker0")
        self.assertFalse(merged)

    def test_duration_uses_recorded_seconds(self):
        self.session.add_segment("短句", 0.0, 1.0, None)
        self.assertEqual(self.session.duration, 1.0)
        self.session.recorded_seconds = 42.5
        self.assertEqual(self.session.duration, 42.5)


class SessionExportTest(unittest.TestCase):
    def setUp(self):
        self.session = Session(title="周会", started_at=time.mktime((2026, 10, 30, 9, 5, 0, 0, 0, -1)))
        self.session.add_segment("你好，", 1.0, 2.0, "Speaker0")
        self.session.add_segment("开始吧。", 2.2, 4.0, "Speaker0")
        self.session.add_segment("我同意。", 30.0, 31.0, "Speaker1")
        self.session.minutes = "## 结论\n\n- 通过"

    def test_plain_text_uses_audio_timeline(self):
        text = self.session.plain_text()
        self.assertIn("[00:01] Speaker0 你好，开始吧。", text)
        self.assertIn("[00:30] Speaker1 我同意。", text)
        self.assertNotIn("\n\n", text)

    def test_plain_text_applies_display_names(self):
        text = self.session.plain_text({"Speaker1": "张三"})
        self.assertIn("张三 我同意。", text)
        self.assertIn("Speaker0 你好，开始吧。", text)

    def test_markdown_contains_metadata_and_minutes(self):
        markdown = self.session.markdown()
        self.assertTrue(markdown.startswith("# 周会"))
        self.assertIn("- 日期：2026-10-30 09:05", markdown)
        self.assertIn("- 转写段落：2", markdown)
        self.assertIn("## 会议纪要", markdown)
        self.assertIn("## 转写", markdown)
        self.assertIn("**[00:01]** Speaker0 你好，开始吧。", markdown)

    def test_serialization_roundtrip(self):
        raw = self.session.to_dict()
        self.assertEqual(raw["version"], 1)
        json.dumps(raw, ensure_ascii=False)
        restored = Session.from_dict(raw)
        self.assertEqual(restored.title, "周会")
        self.assertEqual(len(restored.segments), 2)
        self.assertEqual(restored.segments[1].text, "我同意。")
        self.assertEqual(restored.minutes, "## 结论\n\n- 通过")
        self.assertEqual(restored.segments[0].start, 1.0)

    def test_bad_dict_is_tolerated(self):
        self.assertIsNone(Session.from_dict(None))
        session = Session.from_dict({"title": "", "segments": [None, {"text": ""}, {"text": "有效", "start": "x"}]})
        self.assertEqual(session.title, "未命名会议")
        self.assertEqual(len(session.segments), 1)
        self.assertEqual(session.segments[0].start, 0.0)


class SaveSessionTest(unittest.TestCase):
    def test_writes_json_markdown_and_txt(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = os.path.join(directory, "录音_20261030.wav")
            with open(audio, "wb") as handle:
                handle.write(b"RIFF")
            session = Session(title="落地测试", audio_path=audio, slug="录音_20261030")
            session.add_segment("一句话。", 0.0, 1.5, None)
            written = save_session(session, directory, {"Speaker0": "张三"})

            self.assertEqual(len(written), 3)
            for path in written:
                self.assertTrue(os.path.exists(path), path)
            self.assertEqual(os.listdir(directory).count("录音_20261030.json"), 1)
            self.assertEqual(
                [name for name in os.listdir(directory) if ".tmp-" in name], [],
                "临时文件不应残留",
            )

            with open(os.path.join(directory, "录音_20261030.md"), encoding="utf-8") as handle:
                markdown = handle.read()
            self.assertIn("# 落地测试", markdown)
            self.assertIn("**[00:00]** 一句话。", markdown)

            loaded = load_session(os.path.join(directory, "录音_20261030.json"))
            self.assertEqual(loaded.segments[0].text, "一句话。")

    def test_file_session_does_not_write_next_to_source(self):
        with tempfile.TemporaryDirectory() as directory:
            source_dir = os.path.join(directory, "src")
            os.makedirs(source_dir)
            source = os.path.join(source_dir, "meeting.m4a")
            with open(source, "wb") as handle:
                handle.write(b"fake")

            session = Session(title="meeting.m4a", source="file", slug="meeting_1")
            save_session(session, directory)
            self.assertEqual(os.listdir(source_dir), ["meeting.m4a"])


class SegmentTest(unittest.TestCase):
    def test_negative_times_are_clamped(self):
        segment = Segment.from_dict({"text": "x", "start": -3, "end": -1})
        self.assertEqual(segment.start, 0.0)
        self.assertEqual(segment.end, 0.0)


if __name__ == "__main__":
    unittest.main()
