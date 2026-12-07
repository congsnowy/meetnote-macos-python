"""声纹管理器：档案匹配、命名快照与并发安全（不需要真模型）。"""

import threading
import unittest

import numpy as np

from app.speaker_manager import SpeakerManager


class _FakePipeline:
    """按顺序返回预设 embedding；用尽后重复最后一个。"""

    def __init__(self, vectors):
        self._vectors = [np.asarray(v, dtype=np.float32) for v in vectors]

    def __call__(self, audios, output_emb=True):
        vector = self._vectors.pop(0) if len(self._vectors) > 1 else self._vectors[0]
        return {"embs": [vector]}


def _unit(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.standard_normal(192)
    return vector / np.linalg.norm(vector)


def _audio(seconds: float = 1.0) -> np.ndarray:
    return np.zeros(int(16000 * seconds), dtype=np.float32)


class SpeakerManagerTest(unittest.TestCase):
    def _manager(self, pipeline):
        manager = SpeakerManager()
        manager._pipeline = pipeline
        return manager

    def test_same_voice_updates_one_profile(self):
        vector = _unit(1)
        manager = self._manager(_FakePipeline([vector, vector]))
        self.assertEqual(manager.detect_speaker(_audio()), "Speaker0")
        self.assertEqual(manager.detect_speaker(_audio()), "Speaker0")
        self.assertEqual(len(manager.profiles), 1)
        self.assertEqual(manager.profiles[0]["count"], 2)

    def test_new_voice_is_registered_on_second_occurrence(self):
        first, second = _unit(1), _unit(2)
        manager = self._manager(_FakePipeline([first, second, second]))
        self.assertEqual(manager.detect_speaker(_audio()), "Speaker0")
        # 第一次出现只记候选，先沿用当前标签
        self.assertEqual(manager.detect_speaker(_audio()), "Speaker0")
        self.assertEqual(manager.detect_speaker(_audio()), "Speaker1")
        self.assertEqual([p["label"] for p in manager.profiles], ["Speaker0", "Speaker1"])

    def test_concurrent_detection_keeps_profiles_consistent(self):
        manager = self._manager(_FakePipeline([_unit(3)]))
        errors = []

        def work():
            try:
                for _ in range(20):
                    manager.detect_speaker(_audio(0.5))
            except Exception as error:  # pragma: no cover - 失败时给出原因
                errors.append(error)

        threads = [threading.Thread(target=work) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual(errors, [])
        self.assertEqual([p["label"] for p in manager.profiles], ["Speaker0"])

    def test_profile_labels_is_a_snapshot(self):
        manager = self._manager(_FakePipeline([_unit(4)]))
        manager.detect_speaker(_audio())
        manager.set_display_name("Speaker0", "张三")
        snapshot = manager.profile_labels()
        self.assertEqual(snapshot, [("Speaker0", "张三")])
        manager.set_display_name("Speaker0", "李四")
        self.assertEqual(snapshot, [("Speaker0", "张三")])

    def test_reset_clears_profiles_and_names(self):
        manager = self._manager(_FakePipeline([_unit(5)]))
        manager.detect_speaker(_audio())
        manager.set_display_name("Speaker0", "张三")
        manager.reset()
        self.assertEqual(manager.profile_labels(), [])
        self.assertEqual(manager.display_names, {})
        self.assertEqual(manager.current_label, "Speaker0")


if __name__ == "__main__":
    unittest.main()
