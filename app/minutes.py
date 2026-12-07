"""会议纪要的模型提供商 — OpenAI 兼容 /chat/completions 客户端。

内置三个提供商：
  - 本机 Ollama（默认，http://127.0.0.1:11434/v1，无需 Key）
  - OpenCode Go（https://opencode.ai/zen/go/v1，需要凭据；chat 还必须带
    `x-opencode-session`，否则网关直接 400 MissingSessionID）
  - 自定义（任意 OpenAI 兼容服务）

两个实测约束写进了默认请求头：opencode.ai 前面的 Cloudflare 会拒绝 python-urllib
的默认 User-Agent（403 error code 1010），所以固定发浏览器 UA；模型列表接口是公开的，
可以先用它把模型名拉下来，再让用户挑。

转写文本过长时只取前 12 万字符，避免超出上下文窗口。
"""

import json
import os
import urllib.error
import urllib.request
import uuid
from typing import List, Optional

MAX_TRANSCRIPT_CHARS = 120_000
SYSTEM_PROMPT = "你是会议记录助手。只输出 Markdown，不要寒暄，不要解释。"

# Cloudflare 会拦 urllib 默认 UA（403 error code 1010），统一用浏览器 UA
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# 网关按 session 做路由优化，chat 请求缺这个头会直接 400 MissingSessionID
SESSION_HEADER = "x-opencode-session"
SESSION_ID = uuid.uuid4().hex

# opencode CLI 登录后把凭据写在这里，可作为环境变量之外的兜底（可用环境变量覆盖路径）
OPENCODE_AUTH_FILE = os.path.join("~", ".local", "share", "opencode", "auth.json")

PROVIDERS = {
    "ollama": {
        "label": "本机 Ollama",
        "base_url": "http://127.0.0.1:11434/v1",
        "requires_key": False,
        "key_env": (),
        "hint": "本机模型，无需 API Key；模型名例如 qwen2.5:7b",
    },
    "opencode-go": {
        "label": "OpenCode Go",
        "base_url": "https://opencode.ai/zen/go/v1",
        "requires_key": True,
        "key_env": ("OPENCODE_API_KEY", "OPENCODE_GO_API_KEY"),  # 与 DSH 的 opencode-go provider 一致
        "hint": "Key 可留空，自动读取环境变量 OPENCODE_API_KEY；点「获取模型」拉取可用模型",
    },
    "custom": {
        "label": "自定义（OpenAI 兼容）",
        "base_url": "",
        "requires_key": False,
        "key_env": ("OPENAI_API_KEY",),
        "hint": "填写任意 OpenAI 兼容服务的接口地址（带 /v1）",
    },
}

# OpenCode Go 里走 OpenAI /chat/completions 的那批模型（另一批走 anthropic-messages /
# openai-responses，本客户端只讲 chat/completions，不列出来免得选中就报错）
OPENCODE_GO_CHAT_MODELS = {
    "deepseek-v4-flash": "DeepSeek V4 Flash",
    "deepseek-v4-flash-vision-exp": "DeepSeek V4 Flash Vision Exp",
    "deepseek-v4-pro": "DeepSeek V4 Pro (New)",
    "deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
    "glm-5.2": "GLM-5.2",
    "glm-5.3": "GLM-5.3",
    "glm-5.3-flash": "GLM-5.3-Flash",
    "hy3": "Hy3",
    "hy4-preview": "Hy4 preview",
    "kimi-k2.7-code": "Kimi K2.7 Code",
    "kimi-k3": "Kimi K3",
    "longcat-2.0": "LongCat-2.0",
    "longcat-2.5-preview-free": "LongCat 2.5 Preview Free",
    "mimo-v2.5": "MiMo V2.5",
    "mimo-v2.5-pro": "MiMo V2.5 Pro",
    "mimo-v2.6-flash": "MiMo-V2.6-Flash",
    "mimo-v2.6-pro": "MiMo-V2.6-Pro",
    "minimax-m2.7": "MiniMax-M2.7",
    "space-bunny": "Space Bunny",
}

# 同一网关下只支持 anthropic-messages / openai-responses 的模型：本客户端讲
# /chat/completions，列出来只会让人选中后报错，拉取列表时剔除
OPENCODE_GO_NON_CHAT_MODELS = {
    "claude-haiku-5-5",
    "minimax-m3",
    "qwen3.7-plus",
    "qwen3.8-flash",
    "qwen3.8-max",
    "gpt-5.6-luna",
    "gpt-6-luna",
    "grok-4.6",
    "grok-4.7",
    "muse-spark-1.2-contributor",
    "muse-spark-1.3-contributor",
}

UNSUPPORTED_MODELS = {
    "opencode-go": OPENCODE_GO_NON_CHAT_MODELS,
}

# 提供商的推荐模型（界面下拉框用；都允许手输）
CATALOGS = {
    "opencode-go": OPENCODE_GO_CHAT_MODELS,
}

DEFAULT_PROVIDER = "ollama"


class MinutesError(Exception):
    """纪要生成失败（配置缺失、网络错误、模型返回为空等）。"""


def provider_ids() -> List[str]:
    return list(PROVIDERS.keys())


def provider_label(provider: str) -> str:
    return PROVIDERS.get(provider, PROVIDERS[DEFAULT_PROVIDER])["label"]


def provider_hint(provider: str) -> str:
    return PROVIDERS.get(provider, PROVIDERS[DEFAULT_PROVIDER]).get("hint", "")


def provider_default_base_url(provider: str) -> str:
    return PROVIDERS.get(provider, PROVIDERS[DEFAULT_PROVIDER])["base_url"]


def provider_requires_key(provider: str) -> bool:
    return bool(PROVIDERS.get(provider, PROVIDERS[DEFAULT_PROVIDER])["requires_key"])


def _env_key(provider: str) -> tuple:
    """环境变量里的凭据，返回 (key, 变量名)。"""
    for name in PROVIDERS.get(provider, {}).get("key_env", ()):
        value = os.environ.get(name, "").strip()
        if value:
            return value, name
    return "", ""


def _cli_key(provider: str) -> str:
    """opencode CLI 登录后的凭据（~/.local/share/opencode/auth.json 的 <provider>.key）。"""
    if provider != "opencode-go":
        return ""
    path = os.path.expanduser(os.environ.get("OPENCODE_AUTH_FILE") or OPENCODE_AUTH_FILE)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return ""
    entry = data.get("opencode-go") if isinstance(data, dict) else None
    key = entry.get("key") if isinstance(entry, dict) else None
    return key.strip() if isinstance(key, str) else ""


def key_source(llm: Optional[dict]) -> str:
    """凭据来源：config / env:<NAME> / opencode-cli / ''。"""
    raw = dict(llm or {})
    if str(raw.get("api_key") or "").strip():
        return "config"
    provider = raw.get("provider") if raw.get("provider") in PROVIDERS else DEFAULT_PROVIDER
    env_key, env_name = _env_key(provider)
    if env_key:
        return f"env:{env_name}"
    if _cli_key(provider):
        return "opencode-cli"
    return ""


def effective_api_key(llm: Optional[dict]) -> str:
    """凭据解析顺序：配置 → 提供商环境变量 → opencode CLI 登录凭据。"""
    raw = dict(llm or {})
    key = str(raw.get("api_key") or "").strip()
    if key:
        return key
    provider = raw.get("provider") if raw.get("provider") in PROVIDERS else DEFAULT_PROVIDER
    env_key, _name = _env_key(provider)
    return env_key or _cli_key(provider)


def resolve_llm(llm: Optional[dict]) -> dict:
    """把配置收敛成可直接发请求的形态（补齐默认地址、环境变量 Key、必需请求头）。"""
    raw = dict(llm or {})
    provider = raw.get("provider")
    if provider not in PROVIDERS:
        provider = DEFAULT_PROVIDER
    spec = PROVIDERS[provider]

    base_url = str(raw.get("base_url") or "").strip().rstrip("/")
    if not base_url:
        base_url = spec["base_url"]
    model = str(raw.get("model") or "").strip()
    api_key = effective_api_key({**raw, "provider": provider})
    timeout = raw.get("timeout_s")
    timeout_s = int(timeout) if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) else 120

    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if provider == "opencode-go":
        headers[SESSION_HEADER] = SESSION_ID

    return {
        "provider": provider,
        "base_url": base_url,
        "model": model,
        "api_key": api_key,
        "headers": headers,
        "timeout_s": max(10, min(600, timeout_s)),
        "requires_key": spec["requires_key"],
    }


def suggested_models(provider: str) -> List[str]:
    """提供商推荐的模型 id（离线可用，避免用户手打错名字）。"""
    catalog = CATALOGS.get(provider)
    return sorted(catalog) if catalog else []


def model_label(provider: str, model_id: str) -> str:
    catalog = CATALOGS.get(provider) or {}
    return catalog.get(model_id, "")


def _endpoint(base_url: str, suffix: str) -> str:
    base = (base_url or "").strip().rstrip("/")
    if not base:
        raise MinutesError("请先填写接口地址")
    for tail in ("/chat/completions", "/models"):
        if base.endswith(tail):
            base = base[: -len(tail)]
    if base.endswith("/v1"):
        return f"{base}/{suffix}"
    return f"{base}/v1/{suffix}"


def _describe_http_error(error: urllib.error.HTTPError) -> str:
    detail = ""
    try:
        detail = error.read().decode("utf-8", "replace")[:300]
    except Exception:
        pass
    if error.code == 401:
        base = "凭据无效或已过期，请检查 API Key"
    elif error.code == 403:
        base = "请求被网关拒绝（可能需要代理/网络，或该凭据无权限）"
    elif error.code == 404:
        base = "接口路径不存在，请检查接口地址"
    elif error.code == 429:
        base = "请求过于频繁或额度用尽"
    else:
        base = f"接口返回 {error.code}"
    return f"{base}：{detail}" if detail else base


def _request(url: str, headers: dict, timeout: int, payload: Optional[dict] = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url, data=data, headers=headers, method="POST" if data is not None else "GET"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        raise MinutesError(_describe_http_error(error)) from error
    except urllib.error.URLError as error:
        raise MinutesError(f"无法连接模型服务：{error.reason}") from error
    except TimeoutError as error:
        raise MinutesError("模型服务请求超时") from error
    try:
        return json.loads(raw)
    except json.JSONDecodeError as error:
        raise MinutesError(f"无法解析模型服务返回：{raw[:200]}") from error


def list_models(llm: Optional[dict]) -> List[str]:
    """拉取提供商可用模型 id，按字母序返回（opencode.ai 的模型列表是公开的）。"""
    config = resolve_llm(llm)
    url = _endpoint(config["base_url"], "models")
    data = _request(url, config["headers"], min(config["timeout_s"], 60))
    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise MinutesError("模型列表格式无法识别（缺少 data 字段）")
    ids = []
    for item in items:
        model_id = item.get("id") if isinstance(item, dict) else None
        if isinstance(model_id, str) and model_id.strip():
            ids.append(model_id.strip())
    if not ids:
        raise MinutesError("模型列表为空")
    unsupported = UNSUPPORTED_MODELS.get(config["provider"], set())
    ids = [model_id for model_id in sorted(set(ids)) if model_id not in unsupported]
    if not ids:
        raise MinutesError("模型列表里没有可用于 /chat/completions 的模型")
    # 内置目录里的模型排前面（已知能用），其余按字母序跟在后面
    catalog = CATALOGS.get(config["provider"]) or {}
    order = {model_id: index for index, model_id in enumerate(catalog)}
    return sorted(ids, key=lambda model_id: (order.get(model_id, len(order)), model_id))


def build_prompt(title: str, transcript: str) -> str:
    return "\n".join([
        "请根据下面的会议转写生成会议纪要。",
        "",
        "要求：",
        "- 只输出 Markdown，固定使用三个小节：## 结论、## 讨论要点、## 待办。",
        "- 用短句要点，每条不超过 40 字；必要时标注时间戳，如 [12:34]。",
        "- 待办写成「- [ ] 负责人（可选）— 事项」；没有内容的章节可以省略。",
        "",
        f"会议标题：{title.strip() or '（未命名会议）'}",
        "",
        "转写：",
        transcript,
    ])


def _strip_fence(text: str) -> str:
    body = text.strip()
    if not body.startswith("```"):
        return body
    lines = body.splitlines()
    if len(lines) >= 2 and lines[-1].strip().startswith("```"):
        return "\n".join(lines[1:-1]).strip()
    return body


def generate_minutes(llm: Optional[dict], title: str, transcript: str) -> str:
    """阻塞调用纪要模型，返回 Markdown 文本。

    Raises:
        MinutesError: 配置缺失、请求失败或返回为空。
    """
    config = resolve_llm(llm)
    if config["requires_key"] and not config["api_key"]:
        raise MinutesError(
            f"{provider_label(config['provider'])} 需要凭据：请填写 API Key 或设置 "
            f"{PROVIDERS[config['provider']]['key_env'][0]} 环境变量"
        )
    model = config["model"]
    if not model:
        raise MinutesError("请先选择或填写模型名称")
    body_text = (transcript or "").strip()
    if not body_text:
        raise MinutesError("转写为空，无法生成纪要")
    body_text = body_text[:MAX_TRANSCRIPT_CHARS]

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(title, body_text)},
        ],
        "temperature": 0.2,
        "stream": False,
    }
    url = _endpoint(config["base_url"], "chat/completions")
    data = _request(url, config["headers"], config["timeout_s"], payload)

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise MinutesError("无法解析模型返回（缺少 choices[0].message.content）") from error

    text = _strip_fence(content if isinstance(content, str) else "")
    if not text:
        raise MinutesError("模型返回了空内容")
    return text
