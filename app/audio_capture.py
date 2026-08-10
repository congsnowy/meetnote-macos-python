import queue

import numpy as np
import sounddevice as sd
from PySide6.QtCore import QThread, Signal

TARGET_SR = 16000
# 重采样分块粒度：累积到 ~0.5s 原生样本再重采样，减少块边界滤波伪影
RESAMPLE_BLOCK_SECONDS = 0.5


def list_input_devices():
    devices = []
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            devices.append({
                "index": i,
                "name": dev["name"],
                "channels": int(dev["max_input_channels"]),
                "samplerate": int(dev["default_samplerate"]),
            })
    return devices


def _resample_poly(audio: np.ndarray, src_sr: int, dst_sr: int = TARGET_SR) -> np.ndarray:
    """多相滤波重采样（比线性插值质量高，保留高频细节）。"""
    from scipy import signal
    if src_sr == dst_sr:
        return audio
    gcd = np.gcd(src_sr, dst_sr)
    up, down = dst_sr // gcd, src_sr // gcd
    return signal.resample_poly(audio, up, down).astype(np.float32)


class RecordingThread(QThread):
    """麦克风采集线程 — 优先以 16kHz 直采（CoreAudio 系统重采样），
    失败则回退到设备原生采样率 + scipy 多相滤波重采样。
    原生率回退时，按 ~0.5s 大块重采样，避免逐小块滤波的边界伪影。"""

    chunk_ready = Signal(np.ndarray)   # 16kHz float32 mono
    error = Signal(str)                # 流打开失败（两种采样率均不可用）

    def __init__(self, device_index, parent=None):
        super().__init__(parent)
        self.device_index = device_index
        self._running = False
        self._queue = queue.Queue()
        self.device_sr = TARGET_SR
        self._native_sr = None
        self._resample_buf = []        # 待重采样的原生样本缓冲
        self._resample_len = 0

    def _callback(self, indata, frames, time, status):
        if self._running:
            self._queue.put_nowait(indata[:, 0].copy().astype(np.float32))

    def run(self):
        self._running = True
        dev_info = sd.query_devices(self.device_index)
        self._native_sr = int(dev_info["default_samplerate"])
        self.device_sr = self._native_sr

        # 优先 16kHz 直采
        stream = None
        for sr in (TARGET_SR, self._native_sr):
            try:
                stream = sd.InputStream(
                    device=self.device_index,
                    channels=1,
                    samplerate=sr,
                    callback=self._callback,
                    blocksize=1600,
                )
                stream.start()
                self.device_sr = sr
                break
            except Exception:
                stream = None

        if stream is None:
            self.error.emit(f"无法打开设备 {dev_info['name']}（16kHz 与 {self._native_sr}Hz 均失败）")
            return

        block_threshold = int(self.device_sr * RESAMPLE_BLOCK_SECONDS)
        try:
            while self._running:
                try:
                    chunk = self._queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if self.device_sr != TARGET_SR:
                    self._resample_buf.append(chunk)
                    self._resample_len += len(chunk)
                    if self._resample_len >= block_threshold:
                        self._emit_resampled()
                else:
                    self.chunk_ready.emit(chunk)
        finally:
            stream.stop()
            stream.close()

    def _emit_resampled(self):
        if self._resample_len == 0:
            return
        audio = np.concatenate(self._resample_buf)
        self._resample_buf.clear()
        self._resample_len = 0
        self.chunk_ready.emit(_resample_poly(audio, self.device_sr, TARGET_SR))

    def stop(self):
        self._running = False
        # flush 残留样本（仅重采样回退路径才有）
        if self.device_sr != TARGET_SR and self._resample_len > 0:
            self._emit_resampled()
