"""打包后的运行期修正。

1. 窗口模式（console=False）下 stdout/stderr 是 None，funasr / tqdm / transformers
   会往它们写进度条，直接抛 AttributeError → 兜到 devnull（真正的日志走 logs/funasr.log）。
2. funasr/register.py 在类注册时用 inspect.getsourcelines 记录源码行号；冻结后纯
   Python 模块只有 .pyc，读不到源码会抛 OSError: could not get source code，导致
   AutoModel 直接不可用。这里给 inspect 加一层「读不到就退化成空行号」的兜底。
"""

import inspect
import os
import sys

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

_original_getsourcelines = inspect.getsourcelines
_original_getfile = inspect.getfile


def _safe_getsourcelines(obj, *args, **kwargs):
    try:
        return _original_getsourcelines(obj, *args, **kwargs)
    except (OSError, TypeError):
        return [], 1


def _safe_getfile(obj):
    try:
        return _original_getfile(obj)
    except TypeError:
        return getattr(obj, "__module__", "frozen")


inspect.getsourcelines = _safe_getsourcelines
inspect.getfile = _safe_getfile
