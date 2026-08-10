"""拼音工具模块 — 关键词拼音纠错"""

import re
import threading

try:
    from pypinyin import lazy_pinyin, Style
except ImportError:
    lazy_pinyin = None
    Style = None


class PinyinCorrector:
    """拼音纠正器：用关键词的同音匹配替换 ASR 同音错误。

    逻辑：关键词→拼音，文本→逐字拼音，滑动窗口匹配→替换。
    例如：关键词"寅子"，ASR 输出"银子" → 拼音都是 yin+zi → 替换为"寅子"。

    线程安全：关键词集合会被主线程（关键词管理）与 ASR 提交线程（correct）并发访问，
    内部用 RLock 保护，避免 set 在遍历中修改导致崩溃。
    """

    def __init__(self):
        self.keywords = set()
        self._py_cache = {}
        self._char_py_cache = {}   # 单字拼音缓存，避免同段重复调 lazy_pinyin
        self._lock = threading.RLock()

    def snapshot(self):
        """返回关键词副本（供其他线程安全读取）。"""
        with self._lock:
            return list(self.keywords)

    def add_keyword(self, word: str):
        with self._lock:
            self.keywords.add(word)
            self._py_cache.pop(word, None)

    def remove_keyword(self, word: str):
        with self._lock:
            self.keywords.discard(word)
            self._py_cache.pop(word, None)

    def reset(self):
        with self._lock:
            self.keywords.clear()
            self._py_cache.clear()

    def _kw_pinyin(self, keyword: str):
        with self._lock:
            if keyword in self._py_cache:
                return self._py_cache[keyword]
            if lazy_pinyin is None:
                return None
            py = lazy_pinyin(keyword, style=Style.NORMAL)
            self._py_cache[keyword] = py
            return py

    def correct(self, text: str):
        """用关键词拼音匹配纠正同音错误。

        Returns:
            (corrected_text, [(原始词, 纠正词), ...])
        """
        with self._lock:
            return self._correct_locked(text)

    def _correct_locked(self, text: str):
        if not self.keywords or not text or lazy_pinyin is None:
            return text, []

        corrections = []

        # 提取中文字符位置及拼音（单字拼音走缓存，避免同段反复调 lazy_pinyin）
        char_info = []
        for i, ch in enumerate(text):
            if '\u4e00' <= ch <= '\u9fff':
                py = self._char_py_cache.get(ch)
                if py is None:
                    py = lazy_pinyin(ch, style=Style.NORMAL)[0]
                    self._char_py_cache[ch] = py
                char_info.append((i, ch, py))

        if not char_info:
            return text, []

        for keyword in sorted(self.keywords, key=len, reverse=True):
            kw_py = self._kw_pinyin(keyword)
            if not kw_py or len(kw_py) < 2:
                continue

            kw_len = len(kw_py)

            # 扫描同关键词所有位置（start 递增，替换后跳过已替换区间避免重叠）
            start = 0
            while start <= len(char_info) - kw_len:
                match = True
                for j in range(kw_len):
                    if char_info[start + j][2] != kw_py[j]:
                        match = False
                        break

                if not match:
                    start += 1
                    continue

                original = ''.join(char_info[start + k][1] for k in range(kw_len))
                if original == keyword:
                    start += kw_len
                    continue

                idx_start = char_info[start][0]
                idx_end = char_info[start + kw_len - 1][0]
                text = text[:idx_start] + keyword + text[idx_end + 1:]
                corrections.append((original, keyword))

                # 替换长度恒定（keyword 字数 == kw_len == 匹配字数），
                # 文本总长与各字符位置均不变，仅更新被替换位置字符（拼音不变），无需重建 char_info
                for k in range(kw_len):
                    old = char_info[start + k]
                    char_info[start + k] = (old[0], keyword[k], old[2])

                start += kw_len

        return text, corrections


def text_similarity(text1, text2):
    """计算两段文本的字符/拼音重叠度"""
    t1 = re.sub(r'[^\u4e00-\u9fff]', '', text1)
    t2 = re.sub(r'[^\u4e00-\u9fff]', '', text2)
    if not t1 or not t2 or len(t1) < 2 or len(t2) < 2:
        return 0.0
    chars1, chars2 = set(t1), set(t2)
    char_overlap = len(chars1 & chars2) / max(len(chars1), len(chars2))
    if lazy_pinyin is not None:
        py1 = lazy_pinyin(t1, style=Style.NORMAL)
        py2 = lazy_pinyin(t2, style=Style.NORMAL)
        py_set1, py_set2 = set(py1), set(py2)
        py_overlap = len(py_set1 & py_set2) / max(len(py_set1), len(py_set2)) if py_set1 and py_set2 else 0
    else:
        py_overlap = 0
    return max(char_overlap, py_overlap)
