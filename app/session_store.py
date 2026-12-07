"""会话集合与增量落盘。

会话列表、当前实时会话、自动保存定时器与 JSON/Markdown/TXT 落盘都收敛在这里；
MainWindow 只负责界面与用户交互。
"""

from PySide6.QtCore import QObject, QTimer, Signal

from .logger import logger
from .transcript import Session, save_session

AUTOSAVE_DELAY_MS = 1500


class SessionStore(QObject):
    """段模型（Session）的容器：负责查找、变更通知与持久化。"""

    changed = Signal()          # 会话内容变化，界面需要重绘
    save_failed = Signal(str)    # 保存失败的用户可读消息

    def __init__(self, directory: str, names_provider=None, parent=None):
        super().__init__(parent)
        self.directory = directory
        self._names_provider = names_provider or (lambda: None)
        self._sessions = []
        self._by_id = {}
        self._live = None
        self._autosave_target = None
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(AUTOSAVE_DELAY_MS)
        self._autosave_timer.timeout.connect(self.flush_autosave)

    # ----- 集合 -----

    @property
    def sessions(self):
        """会话快照；修改必须走 add/clear。"""
        return tuple(self._sessions)

    def get(self, session_id):
        return self._by_id.get(session_id)

    @property
    def live(self):
        """正在录音的会话（没有则为 None）。"""
        return self._live

    @live.setter
    def live(self, session: Session):
        self._live = session

    def add(self, session: Session):
        self._sessions.append(session)
        self._by_id[session.id] = session
        self.changed.emit()

    def content_sessions(self):
        return [session for session in self._sessions if session.has_content]

    def clear(self):
        self._sessions.clear()
        self._by_id.clear()
        self._live = None
        self._autosave_target = None
        self._autosave_timer.stop()

    def session_updated(self, session: Session):
        """段内容变化：通知界面重绘并安排增量落盘。"""
        self.changed.emit()
        self.schedule_autosave(session)

    # ----- 落盘 -----

    def schedule_autosave(self, session: Session):
        self._autosave_target = session
        if not self._autosave_timer.isActive():
            self._autosave_timer.start()

    def flush_autosave(self):
        session = self._autosave_target
        self._autosave_target = None
        # 会话可能已被「清空结果」移除，不能再写回
        if session is not None and self._by_id.get(session.id) is session:
            self.save(session)

    def save(self, session: Session) -> bool:
        try:
            save_session(session, self.directory, self._names_provider())
            return True
        except OSError as error:
            logger.warning("会话保存失败 %s: %s", session.slug, error)
            self.save_failed.emit(f"保存失败（{session.slug}）：{error}")
            return False

    def save_all(self):
        for session in self.content_sessions():
            self.save(session)

    def shutdown(self):
        self._autosave_timer.stop()
