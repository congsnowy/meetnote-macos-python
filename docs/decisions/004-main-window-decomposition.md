# 004 拆分 MainWindow 为协作模块

- 状态：implemented
- 日期：2026-12-07

## Problem

`MainWindow` 曾同时承担 UI 构建、设备轮询、录音线程、VAD、识别队列、批量线程、
会话集合、自动保存、导出、纪要对话框与退出清理：单文件 1073 行，一个实例持有
十几份可变状态。任何改动都要在整窗上下文里理解，且大多数逻辑只能通过窗口冒烟测试。

## Decision

按状态所有权增量抽取模块，MainWindow 只保留 UI、用户动作与状态文案：

- `rendering.py`：结果区 HTML 渲染（纯函数）；
- `lifecycle.py`：运行中 QThread 的保活；
- `session_store.py`：会话集合、实时会话、自动保存与落盘；
- `recording_controller.py`：采集线程 + 流式 VAD + 音频缓冲；
- `transcription_controller.py`：串行识别队列 + 文件/批量线程；
- `model_runtime.py`：模型加载编排与就绪实例；
- `ui/main_window_ui.py`：控件树与定时器装配。

每次抽取后跑全量回归，行为保持不变。

## Alternatives considered

- 一次性重写为 Qt Model/View + 多个 QWidget：改动面太大，缺少 GUI 级测试，无法分步验证。
- 只拆 UI 构建：减少行数但不减少状态所有权，收益有限。
- 不拆、只加注释：状态耦合与测试盲区不会消失。

选择按状态所有权切分：每块都能用假线程或临时目录独立测试。

## Consequences

- `app/main_window.py` 从 1073 行降到约 670 行；新增 7 个模块，职责单一。
- 新增测试 `test_session_store.py`、`test_recording_controller.py`、
  `test_transcription_controller.py`、`test_model_runtime.py`；全量 141 个测试通过。
- 代价：多了一层信号转发与间接调用，追踪一条链路要跨 2–3 个模块。
- 仍未拆分：导出/复制、关键词/说话人/纪要对话框、设备轮询、录音与识别的界面胶水；
  这些主要是 UI 编排，后续按需再动。
