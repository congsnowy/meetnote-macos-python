"""对话框 — 关键词管理 + 说话人命名。"""

from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)


class KeywordDialog(QDialog):
    """关键词管理：列表展示 + 添加/删除。关键词会同步到 SeACo 热词 + 拼音纠错。"""

    def __init__(self, keywords, parent=None):
        super().__init__(parent)
        self.setWindowTitle("关键词管理")
        self.resize(360, 400)
        self.keywords = sorted(keywords)

        layout = QVBoxLayout(self)
        hint = QLabel("关键词会作为识别热词（SeACo）并用于同音字纠错：")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.list_widget = QListWidget()
        self.list_widget.addItems(self.keywords)
        layout.addWidget(self.list_widget, stretch=1)

        btn_row = QHBoxLayout()
        self.btn_add = QPushButton("添加")
        self.btn_add.clicked.connect(self._add)
        self.btn_del = QPushButton("删除选中")
        self.btn_del.clicked.connect(self._delete)
        btn_row.addWidget(self.btn_add)
        btn_row.addWidget(self.btn_del)
        btn_row.addStretch()

        self.btn_clear = QPushButton("清空")
        self.btn_clear.clicked.connect(self._clear)
        btn_row.addWidget(self.btn_clear)
        layout.addLayout(btn_row)

    def _add(self):
        text, ok = QInputDialog.getText(self, "添加关键词", "输入关键词：")
        if ok and text.strip():
            self.keywords.append(text.strip())
            self._refresh()

    def _delete(self):
        row = self.list_widget.currentRow()
        if row >= 0 and 0 <= row < len(self.keywords):
            self.keywords.pop(row)
            self._refresh()

    def _clear(self):
        if QMessageBox.question(self, "清空", "确定清空所有关键词？") == QMessageBox.Yes:
            self.keywords.clear()
            self._refresh()

    def _refresh(self):
        self.keywords = sorted(self.keywords)
        self.list_widget.clear()
        self.list_widget.addItems(self.keywords)

    def result_keywords(self):
        return sorted(self.keywords)

    def done(self, result):
        # 无论用户怎么关闭，都保留当前列表（关键词管理即时生效）
        super().done(result)


class SpeakerRenameDialog(QDialog):
    """说话人命名：给当前会话的 SpeakerN 设置显示名。"""

    def __init__(self, speaker_manager, parent=None):
        super().__init__(parent)
        self.setWindowTitle("说话人命名")
        self.resize(360, 360)
        self._mgr = speaker_manager

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("点击说话人后输入名字（空则恢复默认）："))

        self.list_widget = QListWidget()
        self.list_widget.addItems(self._labels())
        self.list_widget.itemDoubleClicked.connect(self._rename)
        layout.addWidget(self.list_widget, stretch=1)

        row = QHBoxLayout()
        self.btn_rename = QPushButton("重命名选中")
        self.btn_rename.clicked.connect(self._rename)
        self.btn_reset = QPushButton("重置声纹")
        self.btn_reset.clicked.connect(self._reset_speakers)
        row.addWidget(self.btn_rename)
        row.addWidget(self.btn_reset)
        layout.addLayout(row)

    def _labels(self):
        out = []
        for p in self._mgr.profiles:
            label = p["label"]
            display = self._mgr.get_display_name(label)
            out.append(f"{label} — {display}" if display != label else label)
        return out

    def _rename(self):
        row = self.list_widget.currentRow()
        if row < 0 or not self._mgr.profiles:
            return
        label = self._mgr.profiles[row]["label"]
        name, ok = QInputDialog.getText(
            self, "重命名", f"{label} 的名字：",
            text=self._mgr.get_display_name(label),
        )
        if ok:
            self._mgr.set_display_name(label, name.strip() if name.strip() else label)
            self.list_widget.item(row).setText(
                f"{label} — {name.strip()}" if name.strip() else label
            )

    def _reset_speakers(self):
        if QMessageBox.question(self, "重置声纹", "确定重置所有说话人档案？") == QMessageBox.Yes:
            self._mgr.reset()
            self.list_widget.clear()
            self.list_widget.addItems(self._labels())
