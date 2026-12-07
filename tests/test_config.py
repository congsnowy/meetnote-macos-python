"""配置持久化与校验的回归测试。"""

import json
import os
import tempfile
import unittest

from app.config import DEFAULT_LLM, AppConfig, sanitize


class SanitizeTest(unittest.TestCase):
    def test_garbage_input_falls_back_to_defaults(self):
        for raw in (None, [], "config", 42):
            data = sanitize(raw)
            self.assertEqual(data["keywords"], [])
            self.assertIsNone(data["device_index"])
            self.assertEqual(data["mode"], "实时识别")
            self.assertEqual(data["llm"], DEFAULT_LLM)

    def test_keyword_list_is_cleaned(self):
        data = sanitize({"keywords": [" 炼钢 ", "炼钢", "", None, 7, "小刚"]})
        self.assertEqual(data["keywords"], ["炼钢", "小刚"])

    def test_keyword_count_and_length_capped(self):
        data = sanitize({"keywords": [f"关键词{i}" for i in range(500)]})
        self.assertEqual(len(data["keywords"]), 200)
        long_word = sanitize({"keywords": ["字" * 100]})["keywords"][0]
        self.assertEqual(len(long_word), 40)

    def test_keywords_string_is_not_split_into_characters(self):
        data = sanitize({"keywords": "炼钢"})
        self.assertEqual(data["keywords"], [])

    def test_device_and_mode_validation(self):
        self.assertEqual(sanitize({"device_index": True})["device_index"], None)
        self.assertEqual(sanitize({"device_index": "3"})["device_index"], None)
        self.assertEqual(sanitize({"device_index": 3.0})["device_index"], 3)
        self.assertEqual(sanitize({"mode": "未知模式"})["mode"], "实时识别")
        self.assertEqual(sanitize({"mode": "仅录音"})["mode"], "仅录音")

    def test_llm_fields_are_normalized(self):
        llm = sanitize({"llm": {
            "enabled": "yes",
            "base_url": "  http://127.0.0.1:11434/v1/  ",
            "model": " qwen2.5:7b ",
            "api_key": "sk-1",
            "timeout_s": 9999,
        }})["llm"]
        self.assertFalse(llm["enabled"])                 # 非 bool 不启用
        self.assertEqual(llm["base_url"], "http://127.0.0.1:11434/v1")
        self.assertEqual(llm["model"], "qwen2.5:7b")
        self.assertEqual(llm["api_key"], "sk-1")
        self.assertEqual(llm["timeout_s"], 600)          # 上限收敛

    def test_llm_provider_is_validated(self):
        self.assertEqual(sanitize({"llm": {"provider": "opencode-go"}})["llm"]["provider"], "opencode-go")
        self.assertEqual(sanitize({"llm": {"provider": "custom"}})["llm"]["provider"], "custom")
        self.assertEqual(sanitize({"llm": {"provider": "bogus"}})["llm"]["provider"], "ollama")
        self.assertEqual(sanitize({})["llm"]["provider"], "ollama")

    def test_speaker_names_are_strings(self):
        names = sanitize({"speaker_names": {"Speaker0": " 张三 ", "Speaker1": "", 2: "x"}})["speaker_names"]
        self.assertEqual(names, {"Speaker0": "张三"})


class AppConfigTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.directory.name, "config.json")

    def tearDown(self):
        self.directory.cleanup()

    def test_roundtrip(self):
        config = AppConfig(self.path)
        config.set_keywords(["炼钢", " 小刚 "])
        config.set_device(2)
        config.set_mode("仅录音")
        config.set_speaker_names({"Speaker0": "张三"})
        config.set_llm({"base_url": "http://localhost:8000/v1", "model": "m", "enabled": True})

        reloaded = AppConfig(self.path)
        self.assertEqual(reloaded.keywords, ["炼钢", "小刚"])
        self.assertEqual(reloaded.device_index, 2)
        self.assertEqual(reloaded.mode, "仅录音")
        self.assertEqual(reloaded.speaker_names, {"Speaker0": "张三"})
        self.assertEqual(reloaded.llm["model"], "m")
        self.assertTrue(reloaded.llm["enabled"])

    def test_corrupt_file_falls_back(self):
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write("{ this is not json")
        config = AppConfig(self.path)
        self.assertEqual(config.keywords, [])
        self.assertEqual(config.mode, "实时识别")

    def test_save_is_atomic_and_leaves_no_temp_files(self):
        config = AppConfig(self.path)
        config.set_keywords(["a", "b"])
        config.set_mode("实时识别")
        names = os.listdir(self.directory.name)
        self.assertEqual(names, ["config.json"])
        with open(self.path, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["keywords"], ["a", "b"])

    def test_invalid_mode_is_ignored(self):
        config = AppConfig(self.path)
        config.set_mode("奇怪模式")
        self.assertEqual(config.mode, "实时识别")

    def test_missing_file_is_fine(self):
        config = AppConfig(os.path.join(self.directory.name, "nope", "config.json"))
        self.assertEqual(config.keywords, [])


if __name__ == "__main__":
    unittest.main()
