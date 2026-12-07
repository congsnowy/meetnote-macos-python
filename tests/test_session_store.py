"""会话存储：查找、变更通知、增量落盘与失败上报（不需要窗口）。"""

import json
import os
import tempfile
import unittest

from PySide6.QtCore import QCoreApplication

from app.session_store import SessionStore
from app.transcript import Session


def _app():
    return QCoreApplication.instance() or QCoreApplication([])


class SessionStoreTest(unittest.TestCase):
    def setUp(self):
        self.app = _app()
        self.directory = tempfile.TemporaryDirectory()
        self.store = SessionStore(self.directory.name, lambda: {"Speaker0": "张三"})

    def tearDown(self):
        self.store.shutdown()
        self.directory.cleanup()

    def _session(self, slug="会议_1"):
        session = Session(title="会议", slug=slug)
        session.add_segment("你好。", 1.0, 2.0, "Speaker0")
        return session

    def test_add_and_lookup(self):
        session = self._session()
        changes = []
        self.store.changed.connect(lambda: changes.append(1))
        self.store.add(session)
        self.assertIs(self.store.get(session.id), session)
        self.assertEqual(self.store.sessions, (session,))
        self.assertEqual(len(changes), 1)

    def test_save_writes_json_markdown_and_txt(self):
        session = self._session()
        session.audio_path = os.path.join(self.directory.name, "会议_1.wav")
        self.store.add(session)
        self.assertTrue(self.store.save(session))
        names = sorted(os.listdir(self.directory.name))
        self.assertIn("会议_1.json", names)
        self.assertIn("会议_1.md", names)
        self.assertIn("会议_1.txt", names)
        with open(os.path.join(self.directory.name, "会议_1.json"), encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertEqual(payload["segments"][0]["speaker"], "Speaker0")

    def test_autosave_flushes_target(self):
        session = self._session()
        self.store.add(session)
        self.store.schedule_autosave(session)
        self.store.flush_autosave()
        self.assertIn("会议_1.json", os.listdir(self.directory.name))

    def test_cleared_session_is_not_written_back(self):
        session = self._session()
        self.store.add(session)
        self.store.schedule_autosave(session)
        self.store.clear()
        self.store.flush_autosave()
        self.assertNotIn("会议_1.json", os.listdir(self.directory.name))

    def test_save_failure_is_reported(self):
        blocker = os.path.join(self.directory.name, "not-a-dir")
        with open(blocker, "w", encoding="utf-8") as handle:
            handle.write("x")
        self.store.directory = blocker
        messages = []
        self.store.save_failed.connect(messages.append)
        self.assertFalse(self.store.save(self._session()))
        self.assertEqual(len(messages), 1)

    def test_clear_resets_live_and_sessions(self):
        session = self._session()
        self.store.add(session)
        self.store.live = session
        self.store.clear()
        self.assertEqual(self.store.sessions, ())
        self.assertIsNone(self.store.live)
        self.assertIsNone(self.store.get(session.id))


if __name__ == "__main__":
    unittest.main()
