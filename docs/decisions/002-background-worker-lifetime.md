# 002 后台线程脱离窗口生命周期

- 状态：implemented
- 日期：2026-12-07

## Problem

`MinutesDialog` 里的模型列表/纪要线程以对话框为 parent，而 `closeEvent` 只等待 2 秒。
网络请求的超时上限最长 120 秒，用户关闭对话框后线程仍在运行；对话框的 Python 对象
一销毁，QThread 就在运行中被析构，Qt 直接 abort：

实测复现：`QThread: Destroyed while thread '' is still running`，进程 exit 134。

主窗口退出路径有同类问题：`file_worker` 只 `wait(3000)`，超时后窗口销毁同样会带走
运行中的 QThread；原有的 `_ABANDONED` 只保活了 Python 引用，没有解除 Qt parent。

## Decision

- 对话框的后台线程不再挂在对话框上：`_track_worker()` 把它们放进模块级集合保活，
  线程结束时自行移除。关闭对话框立即返回，不再阻塞等待。
- 主窗口统一用 `_keep_alive_if_running(thread, timeout, label)`：等待超时就
  `setParent(None)` 并加入 `_ABANDONED`，再释放业务引用。

## Alternatives considered

- `closeEvent` 里无限等待：最长冻结 UI 120 秒，不可接受。
- `QThread.terminate()`：会在线程持有锁/模型状态时强杀，可能死锁或损坏模型实例。
- 禁止关闭对话框直到请求结束：体验差，且没有取消网络请求的手段。

选择保活：代价是少量对象延后释放，收益是不会 abort。

## Consequences

- 关闭对话框/退出窗口不再因运行中的 QThread 崩溃。
- 结果返回时若界面已销毁，Qt 自动断开信号，结果被丢弃（不会崩）。
- 残余风险：进程退出时仍在运行的线程由 `_ABANDONED` 持有；解释器关闭阶段能否安全
  回收尚未完全验证，与既有 ModelLoader 的处理保持一致。
