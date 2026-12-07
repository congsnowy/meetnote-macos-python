"""麦克风采集线程。

- 优先 16kHz 直采（CoreAudio 系统重采样），失败回退设备原生率 + scipy 多相滤波；
  目标设备打不开时回退系统默认设备并上报。
- 采集到的音频按块写入 WAV（流式，内存里不留整段录音），同时发出 chunk_ready；
- PortAudio 状态（溢出/丢帧）、缓冲溢出都会以 warning 上报，不再静默吞掉。
"""

import queue
import threading
import time

import numpy as np
import sounddevice as sd
from PySide6.QtCore import QThread, Signal

TARGET_SR = 16000
# 重采样分块粒度：累积到 ~0.5s 原生样本再重采样，减少块边界滤波伪影
RESAMPLE_BLOCK_SECONDS = 0.5
QUEUE_MAX = 1024                 # 约 3 秒音频
WARN_INTERVAL_S = 1.0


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
    """麦克风采集线程：16kHz float32 mono → chunk_ready，并可同步落盘为 WAV。"""

    chunk_ready = Signal(np.ndarray)    # 16kHz float32 mono
    error = Signal(str)                 # 两种采样率、两种设备都打不开
    warning = Signal(str)               # 溢出/状态告警（已节流）
    device_fallback = Signal(str)       # 目标设备不可用，已回退系统默认（参数为设备名）

    def __init__(self, device_index, wav_path=None, parent=None):
        super().__init__(parent)
        self.device_index = device_index
        self.wav_path = wav_path
        self._stop = threading.Event()
        self._queue = queue.Queue(maxsize=QUEUE_MAX)
        self.device_sr = TARGET_SR
        self._native_sr = None
        self._resample_buf = []
        self._resample_len = 0
        self._dropped = 0
        self._wav = None
        self._wav_failed = False
        self._last_warn = 0.0

    # ----- 回调（PortAudio 线程）-----

    def _callback(self, indata, frames, time_info, status):
        if self._stop.is_set():
            return
        if status:
            self._warn(f"音频输入状态: {status}")
        chunk = indata[:, 0].copy().astype(np.float32)
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            self._dropped += 1
            if self._dropped in (1, 10) or self._dropped % 100 == 0:
                self._warn(f"采集缓冲溢出，已丢弃 {self._dropped} 块音频")

    def _warn(self, message: str):
        now = time.monotonic()
        if now - self._last_warn < WARN_INTERVAL_S:
            return
        self._last_warn = now
        self.warning.emit(message)

    # ----- 线程主体 -----

    def run(self):
        try:
            dev_info = sd.query_devices(self.device_index)
            device_name = dev_info["name"]
            self._native_sr = int(dev_info["default_samplerate"])
        except Exception as error:
            self.error.emit(f"读取设备信息失败: {error}")
            return

        stream = None
        last_error = None
        used_default = False
        attempts = [
            (self.device_index, TARGET_SR),
            (self.device_index, self._native_sr),
            (None, TARGET_SR),
            (None, self._native_sr),
        ]
        for device, samplerate in attempts:
            try:
                stream = sd.InputStream(
                    device=device,
                    channels=1,
                    samplerate=samplerate,
                    callback=self._callback,
                    blocksize=1600,
                )
                stream.start()
                self.device_sr = samplerate
                used_default = device is None and self.device_index is not None
                break
            except Exception as error:
                last_error = error
                stream = None

        if stream is None:
            self.error.emit(f"无法打开设备 {device_name}（16kHz 与 {self._native_sr}Hz 均失败）: {last_error}")
            return
        if self._stop.is_set():
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
            return
        if used_default:
            self.device_fallback.emit(device_name)

        self._open_wav()
        try:
            while not self._stop.is_set():
                try:
                    chunk = self._queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                self._consume(chunk)
            # 停止后把队列里剩下的音频与重采样缓冲全部结算
            self._drain_queue()
            self._flush_resample()
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
            self._close_wav()

    def _consume(self, chunk: np.ndarray):
        if self.device_sr != TARGET_SR:
            self._resample_buf.append(chunk)
            self._resample_len += len(chunk)
            if self._resample_len >= int(self.device_sr * RESAMPLE_BLOCK_SECONDS):
                self._flush_resample()
        else:
            self._deliver(chunk)

    def _drain_queue(self):
        while True:
            try:
                chunk = self._queue.get_nowait()
            except queue.Empty:
                return
            self._consume(chunk)

    def _flush_resample(self):
        if self._resample_len == 0:
            return
        audio = np.concatenate(self._resample_buf)
        self._resample_buf = []
        self._resample_len = 0
        self._deliver(_resample_poly(audio, self.device_sr, TARGET_SR))

    def _deliver(self, chunk: np.ndarray):
        if self._wav is not None:
            try:
                self._wav.write(chunk)
            except Exception as error:
                if not self._wav_failed:
                    self._wav_failed = True
                    self._warn(f"录音写入磁盘失败（转写继续）: {error}")
                self._close_wav()
        self.chunk_ready.emit(chunk)

    # ----- WAV 落盘 -----

    def _open_wav(self):
        if not self.wav_path:
            return
        try:
            import soundfile as sf
            self._wav = sf.SoundFile(
                self.wav_path, mode="w", samplerate=TARGET_SR,
                channels=1, subtype="PCM_16",
            )
        except Exception as error:
            self._wav = None
            self._warn(f"无法创建录音文件（转写继续）: {error}")

    def _close_wav(self):
        wav = self._wav
        self._wav = None
        if wav is not None:
            try:
                wav.close()
            except Exception:
                pass

    def stop(self):
        """请求停止；音频结算与文件关闭在工作线程内完成（调用方 wait 后即落盘）。"""
        self._stop.set()
