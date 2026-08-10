"""配置持久化 — 关键词、上次设备、模式等跨会话记忆。"""

import json
import os

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config")
CONFIG_FILE = os.path.join(CONFIG_DIR, "config.json")

DEFAULTS = {
    "keywords": [],
    "device_index": None,
    "mode": "实时识别",
}


class AppConfig:
    def __init__(self, path=CONFIG_FILE):
        self._path = path
        self.data = dict(DEFAULTS)
        self.load()

    def load(self):
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                for k, v in DEFAULTS.items():
                    if k in loaded:
                        self.data[k] = loaded[k]
        except (FileNotFoundError, json.JSONDecodeError):
            pass

    def save(self):
        os.makedirs(os.path.dirname(self._path), exist_ok=True)
        try:
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
        except OSError:
            pass

    @property
    def keywords(self):
        return list(self.data.get("keywords", []))

    @property
    def device_index(self):
        return self.data.get("device_index")

    @property
    def mode(self):
        return self.data.get("mode", "实时识别")

    def set_device(self, idx):
        self.data["device_index"] = idx
        self.save()

    def set_mode(self, mode):
        self.data["mode"] = mode
        self.save()

    def set_keywords(self, keywords):
        self.data["keywords"] = sorted(keywords)
        self.save()
