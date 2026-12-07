"""转写会话数据模型 — 结果区渲染、落盘与导出的唯一真源。

设计要点：
  - 时间戳取音频时间轴（相对会话起点），与「识别完成时刻」无关；
  - 同一说话人、间隔小于合并窗口的相邻段拼成一条，时间戳保留块首；
  - 会话增量写 JSON + Markdown（临时文件 + 原子替换），崩溃最多丢最后一句；
  - 视图、导出、纪要全部从模型生成，不再依赖 QTextBrowser 里的 HTML 文本。
"""

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .transcribe import join_segment_texts

# 同一说话人相邻段的合并时间窗（秒），按音频时间轴计算
MERGE_INTERVAL_S = 5.0
ENGINE_NAME = "FunASR SeACo-Paraformer"
SCHEMA_VERSION = 1


def clock(seconds: float) -> str:
    """秒 → [mm:ss] / [h:mm:ss]。"""
    total = max(0, int(seconds or 0))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def wall_clock(timestamp: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(timestamp))


def slugify(text: str, fallback: str = "会议记录") -> str:
    """标题 → 文件名安全的 slug（保留中文，去掉路径分隔符与控制字符）。"""
    cleaned = "".join(
        ch for ch in (text or "").strip()
        if ch not in '\\/:*?"<>|' and ch.isprintable()
    ).strip()
    cleaned = cleaned.replace(" ", "_")
    return cleaned[:60] or fallback


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass
class Segment:
    """一句识别结果。start/end 为相对会话起点的音频时间（秒）。"""

    text: str
    start: float
    end: float
    speaker: Optional[str] = None
    id: str = field(default_factory=lambda: _new_id("seg"))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "text": self.text,
            "speaker": self.speaker,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> Optional["Segment"]:
        if not isinstance(raw, dict):
            return None
        text = str(raw.get("text") or "").strip()
        if not text:
            return None
        start = _as_float(raw.get("start"), 0.0)
        end = _as_float(raw.get("end"), start)
        speaker = raw.get("speaker")
        return cls(
            text=text,
            start=max(0.0, start),
            end=max(max(0.0, start), end),
            speaker=str(speaker) if isinstance(speaker, str) and speaker.strip() else None,
            id=str(raw.get("id") or _new_id("seg")),
        )


def _as_float(value, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


@dataclass
class Session:
    """一次录音或一个音频文件的转写结果。"""

    title: str
    source: str = "live"                 # live / file
    started_at: float = field(default_factory=time.time)
    audio_path: Optional[str] = None
    engine: str = ENGINE_NAME
    minutes: str = ""
    segments: List[Segment] = field(default_factory=list)
    recorded_seconds: float = 0.0
    id: str = field(default_factory=lambda: _new_id("ses"))
    slug: str = "会议记录"

    # ----- 追加与合并 -----

    def add_segment(
        self,
        text: str,
        start: float,
        end: float,
        speaker: Optional[str] = None,
        merge_interval: float = MERGE_INTERVAL_S,
    ) -> Tuple[Optional[int], bool]:
        """追加一段；命中合并规则时并入最后一段。

        Returns:
            (段索引, 是否合并)；文本为空时返回 (None, False)。
        """
        text = (text or "").strip()
        if not text:
            return None, False
        start = max(0.0, float(start))
        end = max(start, float(end))
        last = self.segments[-1] if self.segments else None
        if (
            last is not None
            and last.speaker == speaker
            and 0.0 <= start - last.end < merge_interval
        ):
            last.text = join_segment_texts(last.text, text)
            last.end = max(last.end, end)
            return len(self.segments) - 1, True
        self.segments.append(Segment(text=text, start=start, end=end, speaker=speaker))
        return len(self.segments) - 1, False

    # ----- 派生信息 -----

    @property
    def duration(self) -> float:
        last_end = max((seg.end for seg in self.segments), default=0.0)
        return max(last_end, self.recorded_seconds)

    @property
    def has_content(self) -> bool:
        return bool(self.segments or self.minutes.strip())

    def display_name(self, label: Optional[str], names: Optional[Dict[str, str]] = None) -> str:
        if not label:
            return ""
        if names and names.get(label):
            return names[label]
        return label

    # ----- 导出 -----

    def plain_text(self, names: Optional[Dict[str, str]] = None) -> str:
        lines = []
        for seg in self.segments:
            who = self.display_name(seg.speaker, names)
            prefix = f"[{clock(seg.start)}]"
            lines.append(f"{prefix} {who} {seg.text}" if who else f"{prefix} {seg.text}")
        return "\n".join(lines)

    def markdown(self, names: Optional[Dict[str, str]] = None) -> str:
        lines = [
            f"# {self.title.strip() or '未命名会议'}",
            "",
            f"- 日期：{wall_clock(self.started_at)}",
            f"- 时长：{clock(self.duration)}",
            f"- 转写段落：{len(self.segments)}",
            f"- 识别引擎：{self.engine}",
        ]
        if self.audio_path:
            lines.append(f"- 音频文件：{os.path.basename(self.audio_path)}")
        lines.append("")
        if self.minutes.strip():
            lines.extend(["## 会议纪要", "", self.minutes.strip(), ""])
        lines.extend(["## 转写", ""])
        if not self.segments:
            lines.append("（暂无转写）")
        else:
            for seg in self.segments:
                who = self.display_name(seg.speaker, names)
                head = f"**[{clock(seg.start)}]**"
                lines.append(f"{head} {who} {seg.text}" if who else f"{head} {seg.text}")
                lines.append("")
        body = "\n".join(lines).rstrip() + "\n"
        return body

    # ----- 序列化 -----

    def to_dict(self) -> dict:
        return {
            "version": SCHEMA_VERSION,
            "id": self.id,
            "slug": self.slug,
            "title": self.title,
            "source": self.source,
            "engine": self.engine,
            "startedAt": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.started_at)),
            "audioPath": self.audio_path,
            "recordedSeconds": round(float(self.recorded_seconds), 3),
            "minutes": self.minutes,
            "segments": [seg.to_dict() for seg in self.segments],
        }

    @classmethod
    def from_dict(cls, raw: dict) -> Optional["Session"]:
        if not isinstance(raw, dict):
            return None
        title = str(raw.get("title") or "").strip() or "未命名会议"
        started_at = _parse_iso(raw.get("startedAt"))
        segments = []
        for item in raw.get("segments") or []:
            seg = Segment.from_dict(item)
            if seg is not None:
                segments.append(seg)
        session = cls(
            title=title,
            source="file" if raw.get("source") == "file" else "live",
            started_at=started_at,
            audio_path=raw.get("audioPath") if isinstance(raw.get("audioPath"), str) else None,
            engine=str(raw.get("engine") or ENGINE_NAME),
            minutes=str(raw.get("minutes") or ""),
            segments=segments,
            recorded_seconds=_as_float(raw.get("recordedSeconds"), 0.0),
            id=str(raw.get("id") or _new_id("ses")),
            slug=str(raw.get("slug") or slugify(title)),
        )
        return session


def _parse_iso(value) -> float:
    if isinstance(value, str):
        try:
            return time.mktime(time.strptime(value, "%Y-%m-%dT%H:%M:%S"))
        except ValueError:
            pass
    return time.time()


def atomic_write(path: str, text: str) -> None:
    """写临时文件再原子替换，避免中途崩溃留下半截文件。"""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    tmp = f"{path}.tmp-{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except OSError:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise


def save_session(
    session: Session,
    directory: str,
    names: Optional[Dict[str, str]] = None,
) -> List[str]:
    """把会话写成 `<slug>.json` + `<slug>.md`（有音频时再写同名 `.txt`）。

    Returns:
        实际写入的文件路径列表；任何一次写入失败都会抛出 OSError 供调用方提示。
    """
    written = []
    payload = json.dumps(session.to_dict(), ensure_ascii=False, indent=2) + "\n"
    json_path = os.path.join(directory, f"{session.slug}.json")
    atomic_write(json_path, payload)
    written.append(json_path)

    md_path = os.path.join(directory, f"{session.slug}.md")
    atomic_write(md_path, session.markdown(names))
    written.append(md_path)

    if session.audio_path:
        txt_path = os.path.splitext(session.audio_path)[0] + ".txt"
        atomic_write(txt_path, session.plain_text(names) + "\n")
        written.append(txt_path)
    return written


def load_session(path: str) -> Optional[Session]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return Session.from_dict(json.load(handle))
    except (OSError, json.JSONDecodeError):
        return None
