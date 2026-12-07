"""对话框 — 关键词管理 / 说话人命名 / 会议纪要生成。"""

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from .minutes import (
    DEFAULT_PROVIDER,
    generate_minutes,
    key_source,
    list_models,
    model_label,
    provider_default_base_url,
    provider_hint,
    provider_ids,
    provider_label,
    provider_requires_key,
    suggested_models,
)

# 对话框关闭后仍在运行的后台线程：QThread 在运行中被销毁会让进程直接 abort，
# 因此统一放进模块级集合保活，线程结束后自行移除
_DETACHED_WORKERS = set()


def _track_worker(worker):
    _DETACHED_WORKERS.add(worker)
    worker.finished.connect(lambda w=worker: _DETACHED_WORKERS.discard(w))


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


class SpeakerRenameDialog(QDialog):
    """说话人命名：给当前的 SpeakerN 设置显示名（写回结果区由主窗口负责）。"""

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

        self.close_button = QPushButton("完成")
        self.close_button.clicked.connect(self.accept)
        layout.addWidget(self.close_button)

    def _labels(self):
        out = []
        for label, display in self._mgr.profile_labels():
            out.append(f"{label} — {display}" if display != label else label)
        return out

    def _rename(self):
        row = self.list_widget.currentRow()
        labels = self._mgr.profile_labels()
        if row < 0 or row >= len(labels):
            return
        label = labels[row][0]
        name, ok = QInputDialog.getText(
            self, "重命名", f"{label} 的名字：",
            text=self._mgr.get_display_name(label),
        )
        if ok:
            cleaned = name.strip()
            self._mgr.set_display_name(label, cleaned if cleaned else label)
            self._refresh_row(row)

    def _reset_speakers(self):
        if QMessageBox.question(self, "重置声纹", "确定重置所有说话人档案与命名？") == QMessageBox.Yes:
            self._mgr.reset()
            self.list_widget.clear()
            self.list_widget.addItems(self._labels())

    def _refresh_row(self, row):
        labels = self._mgr.profile_labels()
        if row < 0 or row >= len(labels):
            return
        label, display = labels[row]
        item = self.list_widget.item(row)
        if item is not None:
            item.setText(f"{label} — {display}" if display != label else label)


class _MinutesWorker(QThread):
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, llm, title, transcript, parent=None):
        super().__init__(parent)
        self._llm = llm
        self._title = title
        self._transcript = transcript

    def run(self):
        try:
            self.done.emit(generate_minutes(self._llm, self._title, self._transcript))
        except Exception as error:
            self.failed.emit(str(error))


class _ModelListWorker(QThread):
    """拉取提供商的模型列表（网络请求不阻塞界面）。"""

    done = Signal(list)
    failed = Signal(str)

    def __init__(self, llm, parent=None):
        super().__init__(parent)
        self._llm = dict(llm or {})

    def run(self):
        try:
            self.done.emit(list_models(self._llm))
        except Exception as error:
            self.failed.emit(str(error))


class MinutesDialog(QDialog):
    """会议纪要：选提供商/模型 + 生成 + 直接编辑。"""

    def __init__(self, title, transcript, llm, minutes="", parent=None):
        super().__init__(parent)
        self.setWindowTitle("会议纪要")
        self.resize(720, 620)
        self._transcript = transcript
        self._title = title
        self._llm = dict(llm or {})
        self._worker = None
        self._model_worker = None

        layout = QVBoxLayout(self)

        provider = self._llm.get("provider")
        if provider not in provider_ids():
            provider = DEFAULT_PROVIDER

        form = QFormLayout()

        self.combo_provider = QComboBox()
        for provider_id in provider_ids():
            self.combo_provider.addItem(provider_label(provider_id), provider_id)
        index = self.combo_provider.findData(provider)
        if index >= 0:
            self.combo_provider.setCurrentIndex(index)
        form.addRow("提供商", self.combo_provider)

        self.edit_base_url = QLineEdit(self._llm.get("base_url") or provider_default_base_url(provider))
        self.edit_base_url.setPlaceholderText("https://opencode.ai/zen/go/v1")
        form.addRow("接口地址", self.edit_base_url)

        model_row = QHBoxLayout()
        self.combo_model = QComboBox()
        self.combo_model.setEditable(True)
        self.combo_model.setMinimumWidth(260)
        model_row.addWidget(self.combo_model, stretch=1)
        self.btn_models = QPushButton("获取模型")
        self.btn_models.setObjectName("btnSecondary")
        self.btn_models.clicked.connect(self._fetch_models)
        model_row.addWidget(self.btn_models)
        form.addRow("模型", model_row)

        self.edit_api_key = QLineEdit(self._llm.get("api_key", ""))
        self.edit_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_api_key.setPlaceholderText("本机服务可留空")
        self.edit_api_key.textChanged.connect(self._refresh_key_hint)
        form.addRow("API Key", self.edit_api_key)
        layout.addLayout(form)

        self.key_hint = QLabel()
        self.key_hint.setWordWrap(True)
        self.key_hint.setStyleSheet("color: #636366; font-size: 12px;")
        layout.addWidget(self.key_hint)

        self.provider_hint = QLabel(provider_hint(provider))
        self.provider_hint.setWordWrap(True)
        self.provider_hint.setStyleSheet("color: #636366; font-size: 12px;")
        layout.addWidget(self.provider_hint)

        self.editor = QPlainTextEdit(minutes)
        self.editor.setPlaceholderText("点击「生成纪要」用模型起草，或直接在这里手写 Markdown。")
        layout.addWidget(self.editor, stretch=1)

        self.privacy = QLabel("纪要只保存在本机；使用远程接口时转写文本会发送到该服务。")
        self.privacy.setWordWrap(True)
        self.privacy.setStyleSheet("color: #8e8e93; font-size: 12px;")
        layout.addWidget(self.privacy)

        row = QHBoxLayout()
        self.btn_generate = QPushButton("生成纪要")
        self.btn_generate.clicked.connect(self._generate)
        row.addWidget(self.btn_generate)
        row.addStretch()
        self.btn_save = QPushButton("保存")
        self.btn_save.clicked.connect(self.accept)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setObjectName("btnSecondary")
        self.btn_cancel.clicked.connect(self.reject)
        row.addWidget(self.btn_cancel)
        row.addWidget(self.btn_save)
        layout.addLayout(row)

        self.combo_provider.currentIndexChanged.connect(self._on_provider_changed)
        self._fill_models(provider, initial=self._llm.get("model", ""))
        self._refresh_key_hint()

    # ----- 提供商 / 模型 -----

    def _current_provider(self) -> str:
        return self.combo_provider.currentData() or DEFAULT_PROVIDER

    def _on_provider_changed(self, _index):
        provider = self._current_provider()
        self.edit_base_url.setText(provider_default_base_url(provider))
        self.provider_hint.setText(provider_hint(provider))
        self.edit_api_key.setPlaceholderText(
            "需要 API Key" if provider_requires_key(provider) else "本机服务可留空"
        )
        self._fill_models(provider, initial="")
        self._refresh_key_hint()

    def _fill_models(self, provider: str, initial: str = ""):
        current = initial or self.combo_model.currentText().strip()
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        for model_id in suggested_models(provider):
            label = model_label(provider, model_id)
            self.combo_model.addItem(f"{model_id} · {label}" if label else model_id, model_id)
        self.combo_model.setCurrentIndex(-1)
        self.combo_model.setEditText(current)
        self.combo_model.blockSignals(False)

    def selected_model(self) -> str:
        data = self.combo_model.currentData()
        text = self.combo_model.currentText().strip()
        if data and text.split(" · ")[0] == data:
            return data
        # 用户在可编辑下拉框里手输时，文本本身就是模型名（去掉显示用的中文名）
        return text.split(" · ")[0].strip()

    def _fetch_models(self):
        if self._model_worker is not None and self._model_worker.isRunning():
            return
        self.btn_models.setEnabled(False)
        self.btn_models.setText("获取中…")
        self._model_worker = _ModelListWorker(self.llm_config())
        _track_worker(self._model_worker)
        self._model_worker.done.connect(self._on_models_ready)
        self._model_worker.failed.connect(self._on_models_failed)
        self._model_worker.start()

    def _on_models_ready(self, models):
        self.btn_models.setEnabled(True)
        self.btn_models.setText("获取模型")
        if not models:
            return
        provider = self._current_provider()
        current = self.selected_model()
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        for model_id in models:
            label = model_label(provider, model_id)
            self.combo_model.addItem(f"{model_id} · {label}" if label else model_id, model_id)
        self.combo_model.setEditText(current or (models[0] if models else ""))
        self.combo_model.blockSignals(False)

    def _on_models_failed(self, message):
        self.btn_models.setEnabled(True)
        self.btn_models.setText("获取模型")
        QMessageBox.warning(self, "获取模型失败", message)

    def _refresh_key_hint(self):
        provider = self._current_provider()
        if self.edit_api_key.text().strip():
            self.key_hint.setText("使用这里填写的 API Key。")
            return
        source = key_source({"provider": provider, "api_key": ""})
        if source.startswith("env:"):
            self.key_hint.setText(
                f"未填写 Key，将使用环境变量 {source.split(':', 1)[1]} 中的凭据。"
            )
        elif source == "opencode-cli":
            self.key_hint.setText("未填写 Key，将使用 opencode CLI 登录的凭据。")
        elif provider_requires_key(provider):
            self.key_hint.setText(
                "未检测到凭据：可直接填写，或设置环境变量 OPENCODE_API_KEY，"
                "或先在本机 `opencode auth login`。"
            )
        else:
            self.key_hint.setText("")

    # ----- 结果 -----

    def llm_config(self) -> dict:
        return {
            "enabled": True,
            "provider": self._current_provider(),
            "base_url": self.edit_base_url.text().strip(),
            "model": self.selected_model(),
            "api_key": self.edit_api_key.text().strip(),
            "timeout_s": 120,
        }

    def minutes_text(self) -> str:
        return self.editor.toPlainText().strip()

    # ----- 生成 -----

    def _generate(self):
        if self._worker is not None and self._worker.isRunning():
            return
        if not self._transcript.strip():
            QMessageBox.information(self, "提示", "当前没有转写内容可生成纪要")
            return
        self.btn_generate.setEnabled(False)
        self.btn_generate.setText("生成中…")
        self._worker = _MinutesWorker(self.llm_config(), self._title, self._transcript)
        _track_worker(self._worker)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_done(self, text):
        self.editor.setPlainText(text)
        self._reset_button()

    def _on_failed(self, message):
        self._reset_button()
        QMessageBox.warning(self, "生成失败", message)

    def _reset_button(self):
        self.btn_generate.setEnabled(True)
        self.btn_generate.setText("生成纪要")

    def closeEvent(self, event):
        # 后台线程不阻塞关闭：它们已由 _track_worker 脱离对话框生命周期，
        # 结果回来时若对话框已销毁，Qt 会自动断开信号
        event.accept()
