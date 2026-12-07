"""配置持久化 — 关键词、上次设备、模式、说话人名、纪要模型。

- 写入走临时文件 + 原子替换，避免中途崩溃留下半截 JSON；
- 读取时逐字段收敛类型，坏值回退默认值，不让一个脏字段拖垮启动；
- 关键词去重、去空、限长限数量。
"""

import json
import os
import uuid

from . import paths
from .logger import logger

CONFIG_DIR = paths.config_dir()
CONFIG_FILE = paths.config_file()

ALLOWED_MODES = ("实时识别", "仅录音", "录音结束后识别")
MAX_KEYWORDS = 200
MAX_KEYWORD_CHARS = 40

DEFAULT_LLM = {
    "enabled": False,
    "provider": "ollama",
    "base_url": "http://127.0.0.1:11434/v1",
    "model": "",
    "api_key": "",
    "timeout_s": 120,
}

LLM_PROVIDERS = ("ollama", "opencode-go", "custom")

DEFAULTS = {
    "keywords": [],
    "device_index": None,
    "mode": "实时识别",
    "speaker_names": {},
    "llm": dict(DEFAULT_LLM),
}


def _sanitize_llm(raw: dict) -> dict:
    llm = dict(DEFAULT_LLM)
    enabled = raw.get("enabled")
    if isinstance(enabled, bool):
        llm["enabled"] = enabled
    provider = raw.get("provider")
    if provider in LLM_PROVIDERS:
        llm["provider"] = provider
    base_url = raw.get("base_url")
    if isinstance(base_url, str) and base_url.strip():
        llm["base_url"] = base_url.strip().rstrip("/")
    model = raw.get("model")
    if isinstance(model, str):
        llm["model"] = model.strip()[:120]
    api_key = raw.get("api_key")
    if isinstance(api_key, str):
        llm["api_key"] = api_key.strip()[:200]
    timeout = raw.get("timeout_s")
    if isinstance(timeout, (int, float)) and not isinstance(timeout, bool):
        llm["timeout_s"] = max(10, min(600, int(timeout)))
    return llm


def sanitize(raw) -> dict:
    """把任意输入收敛成合法配置。"""
    data = {
        "keywords": [],
        "device_index": None,
        "mode": DEFAULTS["mode"],
        "speaker_names": {},
        "llm": dict(DEFAULT_LLM),
    }
    if not isinstance(raw, dict):
        return data

    keywords = raw.get("keywords")
    if isinstance(keywords, list):
        cleaned = []
        for item in keywords:
            if not isinstance(item, str):
                continue
            word = item.strip()[:MAX_KEYWORD_CHARS]
            if word and word not in cleaned:
                cleaned.append(word)
        data["keywords"] = cleaned[:MAX_KEYWORDS]

    device = raw.get("device_index")
    if isinstance(device, (int, float)) and not isinstance(device, bool):
        data["device_index"] = int(device)

    mode = raw.get("mode")
    if mode in ALLOWED_MODES:
        data["mode"] = mode

    names = raw.get("speaker_names")
    if isinstance(names, dict):
        data["speaker_names"] = {
            str(key): str(value).strip()[:60]
            for key, value in names.items()
            if isinstance(key, str) and isinstance(value, str) and value.strip()
        }

    llm = raw.get("llm")
    if isinstance(llm, dict):
        data["llm"] = _sanitize_llm(llm)
    return data


class AppConfig:
    def __init__(self, path=CONFIG_FILE):
        self._path = path
        self.data = sanitize({})
        self.load()

    # ----- 读写 -----

    def load(self):
        try:
            with open(self._path, "r", encoding="utf-8") as handle:
                self.data = sanitize(json.load(handle))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            self.data = sanitize({})

    def save(self):
        directory = os.path.dirname(self._path) or "."
        tmp = f"{self._path}.tmp-{uuid.uuid4().hex[:8]}"
        try:
            os.makedirs(directory, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(self.data, handle, ensure_ascii=False, indent=2)
            os.replace(tmp, self._path)
        except OSError as error:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            logger.warning("配置保存失败 %s: %s", self._path, error)

    # ----- 字段 -----

    @property
    def keywords(self):
        return list(self.data.get("keywords", []))

    @property
    def device_index(self):
        return self.data.get("device_index")

    @property
    def mode(self):
        return self.data.get("mode", DEFAULTS["mode"])

    @property
    def speaker_names(self):
        return dict(self.data.get("speaker_names") or {})

    @property
    def llm(self):
        return dict(self.data.get("llm") or DEFAULT_LLM)

    def set_device(self, index):
        self.data["device_index"] = int(index) if index is not None else None
        self.save()

    def set_mode(self, mode):
        if mode in ALLOWED_MODES:
            self.data["mode"] = mode
            self.save()

    def set_keywords(self, keywords):
        self.data["keywords"] = sanitize({"keywords": list(keywords)})["keywords"]
        self.save()

    def set_speaker_names(self, names):
        self.data["speaker_names"] = sanitize({"speaker_names": dict(names or {})})["speaker_names"]
        self.save()

    def set_llm(self, llm):
        self.data["llm"] = _sanitize_llm(dict(llm or {}))
        self.save()
