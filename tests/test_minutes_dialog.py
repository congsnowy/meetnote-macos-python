"""会议纪要对话框：提供商切换、模型下拉与配置回传（offscreen，无网络）。"""

import os
import tempfile
import threading
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication

    from app.dialogs import MinutesDialog
    from app.minutes import PROVIDERS, provider_default_base_url

    HAS_QT = True
except ImportError:  # pragma: no cover
    HAS_QT = False


@unittest.skipUnless(HAS_QT, "PySide6 未安装")
class MinutesDialogTest(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self._env_backup = {
            name: os.environ.get(name) for name in ("OPENCODE_API_KEY", "OPENCODE_AUTH_FILE")
        }
        os.environ.pop("OPENCODE_API_KEY", None)
        self._auth_dir = tempfile.TemporaryDirectory()
        os.environ["OPENCODE_AUTH_FILE"] = os.path.join(self._auth_dir.name, "auth.json")

    def tearDown(self):
        for name, value in self._env_backup.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self._auth_dir.cleanup()

    def make(self, llm=None, minutes="", transcript="[00:01] 你好"):
        return MinutesDialog("周会", transcript, llm or {}, minutes, None)

    def test_opencode_go_is_preselected_with_default_base_url(self):
        dialog = self.make({"provider": "opencode-go", "model": "glm-5.3"})
        self.assertEqual(dialog.combo_provider.currentData(), "opencode-go")
        self.assertEqual(dialog.edit_base_url.text(), "https://opencode.ai/zen/go/v1")
        self.assertEqual(dialog.selected_model(), "glm-5.3")
        dialog.close()

    def test_model_combo_lists_chat_completions_models_only(self):
        dialog = self.make({"provider": "opencode-go"})
        ids = [dialog.combo_model.itemData(i) for i in range(dialog.combo_model.count())]
        self.assertIn("glm-5.3", ids)
        self.assertNotIn("claude-haiku-5-5", ids)   # 只走 anthropic-messages
        self.assertNotIn("gpt-5.6-luna", ids)       # 只走 responses
        dialog.close()

    def test_switching_provider_updates_base_url_and_hint(self):
        dialog = self.make({"provider": "opencode-go"})
        index = dialog.combo_provider.findData("ollama")
        dialog.combo_provider.setCurrentIndex(index)
        self.assertEqual(dialog.edit_base_url.text(), provider_default_base_url("ollama"))
        self.assertEqual(dialog.provider_hint.text(), PROVIDERS["ollama"]["hint"])
        self.assertEqual(dialog.combo_model.count(), 0)      # Ollama 没有内置目录，留给手输
        dialog.close()

    def test_selected_model_accepts_label_and_free_text(self):
        dialog = self.make({"provider": "opencode-go"})
        index = dialog.combo_model.findData("glm-5.3")
        dialog.combo_model.setCurrentIndex(index)
        self.assertEqual(dialog.selected_model(), "glm-5.3")
        dialog.combo_model.setEditText("qwen3.8-max")
        self.assertEqual(dialog.selected_model(), "qwen3.8-max")
        dialog.close()

    def test_llm_config_round_trips_provider(self):
        dialog = self.make({"provider": "opencode-go", "model": "glm-5.3", "api_key": ""})
        dialog.edit_api_key.setText("sk-typed")
        config = dialog.llm_config()
        self.assertEqual(config["provider"], "opencode-go")
        self.assertEqual(config["model"], "glm-5.3")
        self.assertEqual(config["api_key"], "sk-typed")
        self.assertTrue(config["enabled"])
        self.assertEqual(config["base_url"], "https://opencode.ai/zen/go/v1")
        dialog.close()

    def test_key_hint_mentions_environment_variable(self):
        os.environ["OPENCODE_API_KEY"] = "sk-env"
        dialog = self.make({"provider": "opencode-go"})
        self.assertIn("环境变量", dialog.key_hint.text())
        dialog.edit_api_key.setText("sk-typed")
        self.assertIn("这里填写", dialog.key_hint.text())
        dialog.close()

    def test_key_hint_mentions_cli_login_when_available(self):
        with open(os.environ["OPENCODE_AUTH_FILE"], "w", encoding="utf-8") as handle:
            handle.write('{"opencode-go": {"key": "oc_sk_cli"}}')
        dialog = self.make({"provider": "opencode-go"})
        self.assertIn("opencode CLI", dialog.key_hint.text())
        dialog.close()

    def test_closing_dialog_during_model_fetch_keeps_worker_alive(self):
        # QThread 在运行中被销毁会让进程 abort：关闭对话框后线程必须能自行跑完
        started = threading.Event()
        release = threading.Event()

        def slow_list_models(llm):
            started.set()
            release.wait(5)
            return []

        dialog = self.make({"provider": "opencode-go"})
        try:
            with mock.patch("app.dialogs.list_models", slow_list_models):
                dialog._fetch_models()
                self.assertTrue(started.wait(3), "模型列表线程未启动")
                worker = dialog._model_worker
                self.assertIsNone(worker.parent(), "线程不应挂在对话框上")
                dialog.close()
                dialog.deleteLater()
                self.app.processEvents()   # 真正销毁对话框
                release.set()
                self.assertTrue(worker.wait(5000), "线程应能自行结束")
        finally:
            release.set()

    def test_custom_provider_starts_with_empty_base_url(self):
        dialog = self.make({"provider": "custom", "model": "my-model"})
        self.assertEqual(dialog.edit_base_url.text(), "")
        self.assertEqual(dialog.selected_model(), "my-model")
        dialog.close()


if __name__ == "__main__":
    unittest.main()
