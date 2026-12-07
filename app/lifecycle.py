"""运行中 QThread 的保活，避免线程在运行中被 Qt 销毁导致进程 abort。"""

from .logger import logger

# 进程退出时仍存活的线程引用（解释器关闭前保持对象不被回收）
_ABANDONED = []


def keep_alive_if_running(thread, timeout_ms: int, label: str) -> bool:
    """等待线程退出；超时就脱离父对象并保活。

    Returns:
        True 表示线程已退出，False 表示仍在运行（已转入 _ABANDONED）。
    """
    if thread is None:
        return True
    if thread.wait(timeout_ms):
        return True
    logger.warning("%s 未在 %dms 内退出，保持存活引用", label, timeout_ms)
    thread.setParent(None)
    _ABANDONED.append(thread)
    return False
