"""说话人管理器 — 声纹识别 (CAM++)。

- 首次检测即分配新标签；同人阈 0.66，新人阈 0.36，中间灰色地带做非线性软更新；
- CAM++ 按需加载，加载失败降级为单一说话人；
- 模型调用与 ASR 共用 MODEL_LOCK，避免多线程同时进 pipeline；
- 显示名（Speaker0 → 张三）由调用方持久化，管理器只负责持有。
"""

import os
import threading

import numpy as np
from scipy import signal
from pathlib import Path

from . import paths
from .logger import logger
from .transcribe import MODEL_LOCK

MIN_EMBED_SECONDS = 0.5

# 高通滤波器系数按采样率缓存：每段都重算 butter 是纯浪费
_HIGHPASS_SOS = {}


def _highpass_sos(sr):
    sos = _HIGHPASS_SOS.get(sr)
    if sos is None:
        sos = signal.butter(4, 80, btype='highpass', fs=sr, output='sos')
        _HIGHPASS_SOS[sr] = sos
    return sos


def _pre_denoise_audio(audio_data, sr=16000):
    """音频预降噪：高通滤波 + 简易谱减法，提升混音场景区分度"""
    if len(audio_data) < sr * 0.1:
        return audio_data

    audio = np.asarray(audio_data, dtype=np.float32).copy()

    # 高通滤波：去除 80Hz 以下低频噪声
    audio = signal.sosfiltfilt(_highpass_sos(sr), audio)

    # 简易谱减法
    noise_samples = min(int(sr * 0.2), len(audio) // 4)
    if noise_samples > 0:
        noise_floor = np.mean(np.abs(audio[:noise_samples])) * 2.0
        mask = np.abs(audio) < noise_floor
        audio[mask] *= 0.3

    peak = np.max(np.abs(audio))
    if peak > 1.0:
        audio = audio / peak

    return audio.astype(np.float32)


class SpeakerManager:
    """说话人管理器 — 使用 CAM++ 声纹模型做说话人识别与追踪。"""

    SAME_THRESHOLD = 0.66
    NEW_THRESHOLD = 0.36

    def __init__(self, model_dir=None):
        self._pipeline = None
        self._model_dir = model_dir or paths.models_dir()
        # 档案/命名会被识别线程、文件线程与界面并发访问，统一用这把锁保护
        self._lock = threading.RLock()

        # 说话人档案
        self.profiles = []
        self._next_id = 0
        self._current_label = "Speaker0"
        self._display_names = {}

        # 候选新人暂存
        self._pending_new = None

    @property
    def current_label(self):
        return self._current_label

    @current_label.setter
    def current_label(self, value):
        self._current_label = value

    # ----- 模型加载（按需，调用 detect_speaker 前必须调用）-----

    def ensure_model(self):
        """按需加载 CAM++ 声纹模型；可重入，失败则保持降级模式。"""
        if self._pipeline is not None:
            return True
        with MODEL_LOCK:
            if self._pipeline is not None:
                return True
            try:
                from modelscope.pipelines import pipeline
                from modelscope.utils.constant import Tasks

                model_id = 'iic/speech_campplus_sv_zh-cn_16k-common'

                # 优先搜索项目本地缓存（下载中断会留下不完整目录，跳过 .___）
                search_dirs = [
                    Path(self._model_dir) / 'hub' / 'models' / 'iic' / 'speech_campplus_sv_zh-cn_16k-common',
                ]
                for path in Path(self._model_dir).rglob('speech_campplus_sv_zh-cn_16k-common'):
                    if path.is_dir() and '.___' not in str(path) and path not in search_dirs:
                        search_dirs.insert(0, path)

                local_path = None
                for path in search_dirs:
                    if path.is_dir() and '.___' not in str(path):
                        local_path = str(path)
                        break

                kwargs = dict(task=Tasks.speaker_verification)
                if local_path:
                    kwargs['model'] = local_path
                else:
                    kwargs['model'] = model_id
                    kwargs['model_revision'] = 'v1.0.0'

                self._pipeline = pipeline(**kwargs)
                return True
            except Exception as error:
                logger.warning("CAM++ 加载失败（声纹降级）: %s", error)
                self._pipeline = None
                return False

    @property
    def is_available(self):
        return self._pipeline is not None

    # ----- 声纹识别核心 -----

    def detect_speaker(self, audio_data):
        """对一段音频做说话人识别，返回说话人标签。

        降级模式（无 CAM++）：所有音频标记为 Speaker0。
        """
        min_duration = int(16000 * MIN_EMBED_SECONDS)
        if len(audio_data) < min_duration:
            audio_data = np.pad(audio_data, (0, min_duration - len(audio_data)))

        if self._pipeline is None:
            with self._lock:
                if not self.profiles:
                    self.profiles.append({
                        'embedding': np.zeros(192, dtype=np.float32),
                        'count': 1, 'label': 'Speaker0', 'quality': 0.0,
                    })
                return 'Speaker0'

        # CAM++ preprocess 直接接受 ndarray，无需写临时 wav
        try:
            audio_denoised = _pre_denoise_audio(audio_data, sr=16000)
            with MODEL_LOCK:
                result = self._pipeline([audio_denoised.astype(np.float32)], output_emb=True)
        except Exception:
            return self._current_label

        try:
            embedding = np.array(result['embs'][0])
        except (KeyError, IndexError, TypeError):
            return self._current_label

        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)

        # 推理由 MODEL_LOCK 串行化；档案的读改写必须自己串行，否则会互相覆盖
        with self._lock:
            return self._match_profile(embedding)

    def _match_profile(self, embedding):
        """把 embedding 并入/匹配已有档案（调用方必须持有 self._lock）。"""
        # 首个说话人
        if not self.profiles:
            self.profiles.append({
                'embedding': embedding.copy(),
                'count': 1, 'label': 'Speaker0', 'quality': 1.0,
            })
            return 'Speaker0'

        best_score = -1.0
        best_idx = -1
        for i, profile in enumerate(self.profiles):
            score = float(np.dot(profile['embedding'], embedding))
            if score > best_score:
                best_score = score
                best_idx = i

        # 同人（score >= 0.66）：加权平均更新声纹
        if best_score >= self.SAME_THRESHOLD:
            self._pending_new = None
            profile = self.profiles[best_idx]
            profile['embedding'] = (
                profile['embedding'] * profile['count'] + embedding
            ) / (profile['count'] + 1)
            profile['count'] += 1
            profile['quality'] = min(1.0, profile['count'] / 30.0)
            return profile['label']

        # 新人（score < 0.36）：第二次出现才建档，第一次先沿用当前标签
        if best_score < self.NEW_THRESHOLD:
            if self._pending_new is None:
                self._pending_new = {'count': 1, 'embeddings': [embedding.copy()]}
            else:
                self._pending_new['count'] += 1
                self._pending_new['embeddings'].append(embedding.copy())
                emb_list = self._pending_new['embeddings']
                avg_emb = np.mean(emb_list, axis=0)
                avg_emb = avg_emb / (np.linalg.norm(avg_emb) + 1e-8)
                self._next_id += 1
                label = f'Speaker{self._next_id}'
                self.profiles.append({
                    'embedding': avg_emb,
                    'count': len(emb_list),
                    'label': label,
                    'quality': 0.1,
                })
                self._pending_new = None
                return label
            return self.profiles[best_idx]['label']

        # 灰色地带 (0.36 ~ 0.66)：非线性软更新
        normalized = (best_score - self.NEW_THRESHOLD) / (self.SAME_THRESHOLD - self.NEW_THRESHOLD)
        if normalized < 0.30:
            weight = normalized * 0.20
        elif normalized < 0.65:
            weight = 0.06 + (normalized - 0.30) * 0.50
        else:
            weight = 0.235 + (normalized - 0.65) * 0.65
        profile = self.profiles[best_idx]
        total = profile['count'] + weight
        profile['embedding'] = (profile['embedding'] * profile['count'] + embedding * weight) / total
        profile['count'] += weight
        self._pending_new = None
        return profile['label']

    # ----- 说话人命名 -----

    def set_display_name(self, label, name):
        with self._lock:
            self._display_names[label] = name

    def get_display_name(self, label):
        with self._lock:
            return self._display_names.get(label, label)

    @property
    def display_names(self):
        with self._lock:
            return dict(self._display_names)

    def set_display_names(self, names):
        """载入持久化的显示名（Speaker0 → 张三）。"""
        if not isinstance(names, dict):
            return
        cleaned = {
            str(key): str(value) for key, value in names.items()
            if isinstance(key, str) and isinstance(value, str) and value.strip()
        }
        with self._lock:
            self._display_names = cleaned

    def profile_labels(self):
        """返回 [(label, 显示名), ...] 快照，供界面在识别线程运行时安全读取。"""
        with self._lock:
            return [
                (profile["label"], self._display_names.get(profile["label"], profile["label"]))
                for profile in self.profiles
            ]

    # ----- 状态管理 -----

    def reset(self):
        with self._lock:
            self.profiles.clear()
            self._next_id = 0
            self._current_label = 'Speaker0'
            self._display_names.clear()
            self._pending_new = None
