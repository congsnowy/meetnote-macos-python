#!/usr/bin/env python3
"""离线测试：用新统一管道（fsmn-vad + SeACo + ct-punc）识别 recordings/ 下的音频"""
import sys
import os

os.environ["MODELSCOPE_CACHE"] = os.path.join(os.path.dirname(__file__), "models")
os.environ["PYTORCH_MPS_ENABLE"] = "0"

model_dir = os.path.join(os.path.dirname(__file__), "models")
recordings_dir = os.path.join(os.path.dirname(__file__), "recordings")

print(f"模型目录: {model_dir}")
print(f"录音目录: {recordings_dir}")

import glob
import soundfile as sf
wav_files = glob.glob(os.path.join(recordings_dir, "*.wav"))
if not wav_files:
    print("没有找到录音文件！")
    sys.exit(1)

print(f"找到 {len(wav_files)} 个录音文件")

sys.path.insert(0, os.path.dirname(__file__))
from funasr import AutoModel
from app.transcribe import transcribe_audio, apply_punctuation, clean_asr_text

print("加载模型中…")
vad = AutoModel(model="fsmn-vad", model_dir=model_dir, disable_update=True)
asr = AutoModel(
    model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    model_dir=model_dir,
    disable_update=True,
)
punc = AutoModel(model="ct-punc", model_dir=model_dir, disable_update=True)

for wav in sorted(wav_files):
    name = os.path.basename(wav)
    size = os.path.getsize(wav)
    audio, sr = sf.read(wav)
    if sr != 16000:
        from scipy import signal
        audio = signal.resample_poly(audio, 16000, sr).astype("float32")
    print(f"\n文件: {name} ({size} bytes)")
    results = transcribe_audio(asr, vad, audio, hotwords="")
    text = apply_punctuation(punc, "".join(item[0] for item in results))
    print(f"识别结果: [{text}]")
