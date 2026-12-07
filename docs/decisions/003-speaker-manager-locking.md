# 003 声纹管理器状态加锁

- 状态：implemented
- 日期：2026-12-07

## Problem

`SpeakerManager` 的 `profiles` / `_pending_new` / `_next_id` / `_display_names`
会被三处并发访问：

1. 实时识别线程（`AsrQueue` 工作线程调用 `detect_speaker`）；
2. 文件识别线程（`FileTranscribeWorker` 同样调用）；
3. 主线程的说话人命名对话框（直接遍历 `profiles`、重命名、重置）。

`MODEL_LOCK` 只保护模型推理，档案的读改写完全裸奔。录音进行时允许启动文件识别，
两种识别可以同时运行，因此这不是理论窗口。

## Decision

引入 `RLock`：

- 推理仍在锁外，由 `MODEL_LOCK` 串行；
- 档案匹配与更新收敛到 `_match_profile()`，在锁内执行；
- 命名的读写、`reset()` 加锁；
- 新增 `profile_labels()` 快照，界面不再直接遍历 `profiles`。

## Alternatives considered

- 把所有声纹操作塞进 `MODEL_LOCK`：界面重命名会被一次 ASR 推理阻塞，锁的语义也变混
  （一个是模型安全，一个是数据结构安全）。
- 只允许一种识别模式同时运行：改变产品能力，且没有解决重命名与识别的竞争。

选择细粒度锁 + 快照：锁只覆盖内存计算，不影响推理吞吐。

## Consequences

- 消除了档案互相覆盖和界面遍历时的并发修改。
- 新增 `tests/test_speaker_manager.py`（匹配、二次建档、并发冒烟、快照、重置）。
- `_pending_new` 把两个不同新说话人合并的算法问题未动：那是语义变更，需要单独决策。
- 用户 2026-12-07 已定方向：歧义时「宁可合并」——宁可少分一个说话人，也不要多分；
  算法调整以此为约束，另行实施。
