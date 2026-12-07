"""会议纪要生成的回归测试：本地起一个 OpenAI 兼容假服务，不发外网请求。"""

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from app.minutes import (
    DEFAULT_PROVIDER,
    OPENCODE_GO_CHAT_MODELS,
    SESSION_HEADER,
    MinutesError,
    build_prompt,
    generate_minutes,
    key_source,
    list_models,
    provider_default_base_url,
    resolve_llm,
    suggested_models,
)

LLM = {"base_url": "http://127.0.0.1:PORT/v1", "model": "fake-model", "api_key": "", "timeout_s": 10}


class _Handler(BaseHTTPRequestHandler):
    reply = {"choices": [{"message": {"content": "## 结论\n\n- 通过"}}]}
    models = {"object": "list", "data": [{"id": "m-b"}, {"id": "m-a"}]}
    status = 200
    captured = {}

    def _record(self, body=None):
        type(self).captured = {
            "path": self.path,
            "method": self.command,
            "body": body,
            "auth": self.headers.get("Authorization"),
            "session": self.headers.get(SESSION_HEADER),
            "user_agent": self.headers.get("User-Agent"),
            "accept": self.headers.get("Accept"),
        }

    def _reply(self, payload, status=None):
        blob = json.dumps(payload).encode()
        self.send_response(status if status is not None else type(self).status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self._record(json.loads(self.rfile.read(length) or b"{}"))
        self._reply(type(self).reply)

    def do_GET(self):
        self._record()
        self._reply(type(self).models)

    def log_message(self, *args):
        pass


class MinutesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _Handler.status = 200
        _Handler.reply = {"choices": [{"message": {"content": "## 结论\n\n- 通过"}}]}
        _Handler.models = {"object": "list", "data": [{"id": "m-b"}, {"id": "m-a"}]}
        _Handler.captured = {}
        self._env_backup = {
            name: os.environ.get(name)
            for name in ("OPENCODE_API_KEY", "OPENCODE_GO_API_KEY", "OPENCODE_AUTH_FILE")
        }
        for name in ("OPENCODE_API_KEY", "OPENCODE_GO_API_KEY"):
            os.environ.pop(name, None)
        # 不依赖开发机上的 opencode 登录状态：默认指向一个不存在的文件
        self._auth_dir = tempfile.TemporaryDirectory()
        os.environ["OPENCODE_AUTH_FILE"] = os.path.join(self._auth_dir.name, "auth.json")

    def tearDown(self):
        for name, value in self._env_backup.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self._auth_dir.cleanup()

    def llm(self, **overrides):
        config = dict(LLM)
        config["base_url"] = config["base_url"].replace("PORT", str(self.port))
        config.update(overrides)
        return config

    # ----- 提示词与基本调用 -----

    def test_prompt_contains_title_and_transcript(self):
        prompt = build_prompt("周会", "[00:01] 你好")
        self.assertIn("## 结论、## 讨论要点、## 待办", prompt)
        self.assertIn("会议标题：周会", prompt)
        self.assertIn("[00:01] 你好", prompt)

    def test_successful_generation(self):
        text = generate_minutes(self.llm(), "周会", "[00:01] 你好")
        self.assertEqual(text, "## 结论\n\n- 通过")
        captured = _Handler.captured
        self.assertEqual(captured["path"], "/v1/chat/completions")
        self.assertEqual(captured["method"], "POST")
        self.assertEqual(captured["body"]["model"], "fake-model")
        self.assertEqual(captured["body"]["messages"][0]["role"], "system")
        self.assertIn("周会", captured["body"]["messages"][1]["content"])
        self.assertIsNone(captured["auth"])

    def test_api_key_becomes_bearer_header(self):
        generate_minutes(self.llm(api_key="sk-test"), "周会", "转写")
        self.assertEqual(_Handler.captured["auth"], "Bearer sk-test")

    def test_browser_user_agent_and_accept_are_sent(self):
        generate_minutes(self.llm(), "周会", "转写")
        self.assertNotIn("python-urllib", (_Handler.captured["user_agent"] or "").lower())
        self.assertIn("Mozilla/5.0", _Handler.captured["user_agent"] or "")
        self.assertEqual(_Handler.captured["accept"], "application/json")

    def test_code_fence_is_stripped(self):
        _Handler.reply = {"choices": [{"message": {"content": "```markdown\n## 结论\n- ok\n```"}}]}
        self.assertEqual(generate_minutes(self.llm(), "周会", "转写"), "## 结论\n- ok")

    def test_missing_model_or_transcript(self):
        with self.assertRaises(MinutesError):
            generate_minutes(self.llm(model=""), "周会", "转写")
        with self.assertRaises(MinutesError):
            generate_minutes(self.llm(), "周会", "   ")

    def test_http_error_surfaces_message(self):
        _Handler.status = 401
        _Handler.reply = {"error": {"message": "bad key"}}
        with self.assertRaises(MinutesError) as context:
            generate_minutes(self.llm(api_key="sk-bad"), "周会", "转写")
        self.assertIn("凭据无效", str(context.exception))

    def test_empty_content_is_rejected(self):
        _Handler.reply = {"choices": [{"message": {"content": "   "}}]}
        with self.assertRaises(MinutesError):
            generate_minutes(self.llm(), "周会", "转写")

    def test_endpoint_normalization(self):
        base = f"http://127.0.0.1:{self.port}/v1"
        generate_minutes(dict(LLM, base_url=base, model="m", timeout_s=10), "t", "x")
        self.assertEqual(_Handler.captured["path"], "/v1/chat/completions")
        generate_minutes(dict(LLM, base_url=base + "/chat/completions", model="m", timeout_s=10), "t", "x")
        self.assertEqual(_Handler.captured["path"], "/v1/chat/completions")

    # ----- 提供商解析 -----

    def test_default_provider_is_ollama(self):
        resolved = resolve_llm({})
        self.assertEqual(resolved["provider"], DEFAULT_PROVIDER)
        self.assertEqual(resolved["base_url"], provider_default_base_url("ollama"))
        self.assertFalse(resolved["requires_key"])

    def test_opencode_go_defaults_and_session_header(self):
        resolved = resolve_llm({"provider": "opencode-go", "model": "glm-5.3"})
        self.assertEqual(resolved["provider"], "opencode-go")
        self.assertEqual(resolved["base_url"], "https://opencode.ai/zen/go/v1")
        self.assertTrue(resolved["requires_key"])
        self.assertEqual(resolved["headers"][SESSION_HEADER], resolved["headers"][SESSION_HEADER])
        self.assertTrue(resolved["headers"][SESSION_HEADER])
        self.assertNotIn("Authorization", resolved["headers"])   # 没 Key 时不发空 Bearer

    def test_opencode_go_key_from_environment(self):
        os.environ["OPENCODE_API_KEY"] = "sk-env"
        resolved = resolve_llm({"provider": "opencode-go"})
        self.assertEqual(resolved["api_key"], "sk-env")
        self.assertEqual(resolved["headers"]["Authorization"], "Bearer sk-env")

    def test_opencode_go_config_key_wins_over_env(self):
        os.environ["OPENCODE_API_KEY"] = "sk-env"
        resolved = resolve_llm({"provider": "opencode-go", "api_key": "sk-config"})
        self.assertEqual(resolved["headers"]["Authorization"], "Bearer sk-config")

    def test_opencode_go_request_carries_session_header(self):
        os.environ["OPENCODE_API_KEY"] = "sk-env"
        config = self.llm(provider="opencode-go", base_url=f"http://127.0.0.1:{self.port}/v1", model="deepseek-v4.1-flash")
        generate_minutes(config, "周会", "转写")
        captured = _Handler.captured
        self.assertEqual(captured["path"], "/v1/chat/completions")
        self.assertEqual(captured["auth"], "Bearer sk-env")
        self.assertTrue(captured["session"])
        self.assertIn("Mozilla/5.0", captured["user_agent"] or "")

    def test_opencode_go_key_from_opencode_cli_login(self):
        with open(os.environ["OPENCODE_AUTH_FILE"], "w", encoding="utf-8") as handle:
            json.dump({"opencode-go": {"key": "oc_sk_cli", "type": "api key"}}, handle)
        resolved = resolve_llm({"provider": "opencode-go"})
        self.assertEqual(resolved["api_key"], "oc_sk_cli")
        self.assertEqual(resolved["headers"]["Authorization"], "Bearer oc_sk_cli")
        self.assertEqual(key_source({"provider": "opencode-go"}), "opencode-cli")

    def test_environment_key_wins_over_cli_login(self):
        with open(os.environ["OPENCODE_AUTH_FILE"], "w", encoding="utf-8") as handle:
            json.dump({"opencode-go": {"key": "oc_sk_cli"}}, handle)
        os.environ["OPENCODE_API_KEY"] = "oc_sk_env"
        self.assertEqual(resolve_llm({"provider": "opencode-go"})["api_key"], "oc_sk_env")
        self.assertEqual(key_source({"provider": "opencode-go"}), "env:OPENCODE_API_KEY")

    def test_key_source_reports_config_first(self):
        self.assertEqual(key_source({"provider": "opencode-go", "api_key": "oc_sk_cfg"}), "config")
        self.assertEqual(key_source({"provider": "opencode-go"}), "")

    def test_broken_cli_auth_file_is_ignored(self):
        with open(os.environ["OPENCODE_AUTH_FILE"], "w", encoding="utf-8") as handle:
            handle.write("{not json")
        self.assertEqual(resolve_llm({"provider": "opencode-go"})["api_key"], "")

    def test_opencode_go_without_key_fails_fast(self):
        config = self.llm(provider="opencode-go")
        with self.assertRaises(MinutesError) as context:
            generate_minutes(config, "周会", "转写")
        self.assertIn("OPENCODE_API_KEY", str(context.exception))

    def test_custom_provider_requires_base_url(self):
        with self.assertRaises(MinutesError) as context:
            generate_minutes({"provider": "custom", "model": "m"}, "t", "x")
        self.assertIn("接口地址", str(context.exception))

    # ----- 模型列表 -----

    def test_list_models_sorts_and_dedupes(self):
        _Handler.models = {"object": "list", "data": [{"id": "b"}, {"id": "a"}, {"id": "a"}, {"no_id": 1}]}
        models = list_models(self.llm())
        self.assertEqual(models, ["a", "b"])
        self.assertEqual(_Handler.captured["path"], "/v1/models")
        self.assertEqual(_Handler.captured["method"], "GET")

    def test_list_models_filters_to_chat_completions_for_opencode_go(self):
        os.environ["OPENCODE_API_KEY"] = "sk-env"
        _Handler.models = {"object": "list", "data": [
            {"id": "claude-haiku-5-5"},           # 只支持 anthropic-messages
            {"id": "gpt-5.6-luna"},               # 只支持 responses
            {"id": "brand-new-model"},            # 目录外的新模型：保留
            {"id": "glm-5.3"},                    # 走 chat/completions
        ]}
        models = list_models({
            "provider": "opencode-go",
            "base_url": f"http://127.0.0.1:{self.port}/v1",
        })
        self.assertEqual(models, ["glm-5.3", "brand-new-model"])   # 目录内优先
        self.assertTrue(_Handler.captured["session"])

    def test_list_models_rejects_provider_without_chat_models(self):
        _Handler.models = {"object": "list", "data": [{"id": "claude-haiku-5-5"}]}
        with self.assertRaises(MinutesError) as context:
            list_models({
                "provider": "opencode-go",
                "base_url": f"http://127.0.0.1:{self.port}/v1",
            })
        self.assertIn("chat/completions", str(context.exception))

    def test_list_models_bad_payload(self):
        _Handler.models = {"unexpected": True}
        with self.assertRaises(MinutesError):
            list_models(self.llm())

    def test_suggested_models_are_offline_available(self):
        models = suggested_models("opencode-go")
        self.assertEqual(len(models), len(OPENCODE_GO_CHAT_MODELS))
        self.assertIn("glm-5.3", models)
        self.assertEqual(suggested_models("ollama"), [])


if __name__ == "__main__":
    unittest.main()
