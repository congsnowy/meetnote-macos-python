import os
import logging
from logging.handlers import RotatingFileHandler
import atexit

_LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
_LOG_FILE = os.path.join(_LOG_DIR, "funasr.log")


def setup_logger():
    os.makedirs(_LOG_DIR, exist_ok=True)

    logger = logging.getLogger("funasr")
    logger.setLevel(logging.DEBUG)

    # 轮转：单文件 2MB，保留 3 份历史，避免日志无限增长
    fh = RotatingFileHandler(
        _LOG_FILE, mode="a", maxBytes=2 * 1024 * 1024,
        backupCount=3, encoding="utf-8",
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)-5s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    ))
    logger.addHandler(fh)

    return logger


logger = setup_logger()
atexit.register(lambda: logger.info("=== 应用退出 ==="))
