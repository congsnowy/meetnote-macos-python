"""运行期路径解析。

源码运行：所有东西都在项目目录里（models/ recordings/ config/ logs/）。
打包成 .app 后：程序包是只读的，可写数据放到
~/Library/Application Support/FunASR；模型目录可以用 FUNASR_MODELS 指到
已有的 modelscope 缓存，避免在应用包里塞 2GB 权重。
"""

import os
import sys

APP_NAME = "FunASR"


def is_frozen() -> bool:
    """是否运行在 PyInstaller 打出的包里。"""
    return bool(getattr(sys, "frozen", False))


def project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resource_dir() -> str:
    """只读资源目录（图标等）。"""
    if is_frozen():
        base = getattr(sys, "_MEIPASS", None) or os.path.dirname(sys.executable)
        return os.path.join(base, "resources")
    return os.path.join(project_root(), "resources")


def data_root() -> str:
    """可写数据根目录。"""
    override = os.environ.get("FUNASR_DATA_DIR")
    if override:
        return os.path.abspath(os.path.expanduser(override))
    if is_frozen():
        return os.path.join(os.path.expanduser("~/Library/Application Support"), APP_NAME)
    return project_root()


def models_dir() -> str:
    """模型缓存目录（MODELSCOPE_CACHE 指到这里）。"""
    override = os.environ.get("FUNASR_MODELS")
    if override:
        return os.path.abspath(os.path.expanduser(override))
    return os.path.join(data_root(), "models")


def recordings_dir() -> str:
    return os.path.join(data_root(), "recordings")


def config_dir() -> str:
    return os.path.join(data_root(), "config")


def log_dir() -> str:
    return os.path.join(data_root(), "logs")


def config_file() -> str:
    return os.path.join(config_dir(), "config.json")


def ensure_runtime_dirs() -> None:
    """启动时把可写目录建好（模型目录可能已存在或指向外部缓存）。"""
    for path in (models_dir(), recordings_dir(), config_dir(), log_dir()):
        try:
            os.makedirs(path, exist_ok=True)
        except OSError:
            # 目录不可写时让各自模块在真正使用时再报错，不阻塞启动
            pass
