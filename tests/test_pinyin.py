"""拼音同音纠错的回归测试（pypinyin 缺失时自动跳过）。"""

import unittest

from app.pinyin_utils import PinyinCorrector, lazy_pinyin

HAS_PYPINYIN = lazy_pinyin is not None


@unittest.skipUnless(HAS_PYPINYIN, "pypinyin 未安装")
class PinyinCorrectorTest(unittest.TestCase):
    def setUp(self):
        self.corrector = PinyinCorrector()
        self.corrector.add_keyword("炼钢")
        self.corrector.add_keyword("寅子")

    def test_homophone_is_replaced(self):
        text, corrections = self.corrector.correct("今天练钢很顺利")
        self.assertEqual(text, "今天炼钢很顺利")
        self.assertEqual(corrections, [("练钢", "炼钢")])

    def test_correct_word_is_left_alone(self):
        text, corrections = self.corrector.correct("今天炼钢很顺利")
        self.assertEqual(text, "今天炼钢很顺利")
        self.assertEqual(corrections, [])

    def test_single_character_keyword_is_ignored(self):
        self.corrector.add_keyword("钢")
        text, corrections = self.corrector.correct("一块钢板")
        self.assertEqual(text, "一块钢板")
        self.assertEqual(corrections, [])

    def test_english_and_punctuation_preserved(self):
        text, _ = self.corrector.correct("hello 练钢, world!")
        self.assertEqual(text, "hello 炼钢, world!")

    def test_no_keywords_is_noop(self):
        corrector = PinyinCorrector()
        self.assertEqual(corrector.correct("随便说说"), ("随便说说", []))

    def test_multiple_occurrences(self):
        text, corrections = self.corrector.correct("练钢和练钢")
        self.assertEqual(text, "炼钢和炼钢")
        self.assertEqual(len(corrections), 2)

    def test_snapshot_is_a_copy(self):
        snapshot = self.corrector.snapshot()
        snapshot.append("新的")
        self.assertNotIn("新的", self.corrector.snapshot())

    def test_reset_clears_keywords_and_cache(self):
        self.corrector.reset()
        self.assertEqual(self.corrector.snapshot(), [])
        self.assertEqual(self.corrector.correct("练钢"), ("练钢", []))


if __name__ == "__main__":
    unittest.main()
