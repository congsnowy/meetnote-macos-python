import os
import numpy as np
import soundfile as sf
from scipy import signal
from pydub import AudioSegment

SUPPORTED_FORMATS = "音频文件 (*.wav *.mp3 *.m4a *.flac *.ogg *.aac *.wma)"


def read_audio_file(filepath: str, target_sr: int = 16000) -> np.ndarray:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"文件不存在: {filepath}")

    try:
        audio, sr = sf.read(filepath)
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)
    except Exception:
        audio_seg = AudioSegment.from_file(filepath)
        sr = audio_seg.frame_rate
        raw = np.array(audio_seg.get_array_of_samples(), dtype=np.float32) / 32768.0
        if audio_seg.channels > 1:
            raw = raw.reshape(-1, audio_seg.channels).mean(axis=1)
        audio = raw

    if sr != target_sr:
        # 多相滤波重采样（与 audio_capture 一致，非整数比率质量优于 FFT 重采样）
        gcd = np.gcd(sr, target_sr)
        audio = signal.resample_poly(audio, target_sr // gcd, sr // gcd)

    return audio.astype(np.float32)
