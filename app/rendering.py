"""转写结果的 HTML 渲染（纯函数，不依赖 Qt，便于单测）。"""

import html

from .transcript import clock, wall_clock


def segment_html(segment, session, names=None) -> str:
    """单个段的 HTML：音频时间轴时间戳 + 说话人显示名。"""
    who = session.display_name(segment.speaker, names)
    speaker_html = (
        f"<span style='color:#34c759'>{html.escape(who)}</span> " if who else ""
    )
    return (
        f"<p><b>[{clock(segment.start)}]</b> {speaker_html}"
        f"{html.escape(segment.text)}</p>"
    )


def transcript_html(sessions, names=None, max_segments: int = 2000) -> str:
    """把会话列表渲染成结果区 HTML；每个会话最多渲染 max_segments 段。"""
    parts = []
    for session in sessions:
        if not session.has_content:
            continue
        parts.append(f"<h3 style='margin:12px 0 2px'>{html.escape(session.title)}</h3>")
        meta = (
            f"{wall_clock(session.started_at)} · 时长 {clock(session.duration)} · "
            f"{len(session.segments)} 段 · {html.escape(session.engine)}"
        )
        parts.append(f"<p style='color:#8e8e93;font-size:12px;margin:0 0 8px'>{meta}</p>")
        if session.minutes.strip():
            body = html.escape(session.minutes.strip()).replace("\n", "<br>")
            parts.append(
                "<p style='background:rgba(0,122,255,0.07);padding:8px;"
                f"border-radius:6px'>{body}</p>"
            )
        if len(session.segments) > max_segments:
            parts.append(
                f"<p style='color:#8e8e93;font-size:12px'>（仅显示最近 "
                f"{max_segments} 段，完整内容见「导出 Markdown」）</p>"
            )
        for segment in session.segments[-max_segments:]:
            parts.append(segment_html(segment, session, names))
    return "".join(parts)
