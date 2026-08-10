#!/usr/bin/env python3
"""完整测试：录音 + 重采样 + 新统一管道识别"""
import os
import sys
os.environ["MODELSCOPE_CACHE"] = os.path.join(os.path.dirname(__file__), "models")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["PYTORCH_MPS_ENABLE"] = "0"

import numpy as np
import sounddevice as sd
import soundfile as sf

recordings_dir = os.path.join(os.path.dirname(__file__), "recordings")
model_dir = os.path.join(os.path.dirname(__file__), "models")

# 1. 选麦克风（自动找第一个输入设备）
devices = sd.query_devices()
dev_idx = next(
    (i for i, d in enumerate(devices) if d["max_input_channels"] > 0 and "BlackHole" not in d["name"]),
    0,
)
dev_info = sd.query_devices(dev_idx)
device_sr = int(dev_info["default_samplerate"])
print(f"设备: [{dev_idx}] {dev_info['name']} @ {device_sr}Hz")

# 2. 录音
duration = 4
print(f"录音 {duration} 秒…")
rec = sd.rec(int(duration * device_sr), samplerate=device_sr, channels=1,
             dtype='float32', device=dev_idx)
sd.wait()
print(f"原始录音范围: [{rec.min():.4f}, {rec.max():.4f}]")
non_zero = (np.abs(rec) > 0.001).sum()
print(f"非零样本: {non_zero}/{len(rec)}")

if non_zero == 0:
    print("错误: 录音全零！")
    exit(1)

# 3. 重采样到 16kHz（多相滤波）
audio = rec[:, 0]
if device_sr != 16000:
    from scipy import signal
    audio = signal.resample_poly(audio, 16000, device_sr).astype(np.float32)
    print(f"重采样: {device_sr}Hz→16kHz, 长度 {len(rec)}→{len(audio)}")

# 4. 保存
save_path = os.path.join(recordings_dir, f"测试_{os.urandom(4).hex()}.wav")
sf.write(save_path, audio, 16000)
print(f"已保存: {save_path} ({os.path.getsize(save_path)} bytes)")

# 5. 新统一管道识别
print("\n加载模型中…")
sys.path.insert(0, os.path.dirname(__file__))
from funasr import AutoModel
from app.transcribe import transcribe_audio, apply_punctuation, clean_asr_text

vad = AutoModel(model="fsmn-vad", model_dir=model_dir, disable_update=True)
asr = AutoModel(
    model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    model_dir=model_dir,
    disable_update=True,
)
punc = AutoModel(model="ct-punc", model_dir=model_dir, disable_update=True)

print("识别中…")
_, full = transcribe_audio(asr, vad, audio, hotwords="")
text = apply_punctuation(punc, clean_asr_text(full))
print(f"\n识别结果: [{text}]")
if text:
    print("成功！")
else:
    print("无文本")
