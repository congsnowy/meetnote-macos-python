"""MainWindow 的控件树与定时器构建。

只做装配：创建控件、设置布局与初始状态、连接用户动作；
业务状态与线程仍由 MainWindow 及其控制器持有。
"""

from PySide6.QtCore import QTimer

from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QStatusBar,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

UI_TICK_MS = 1000               # 录音计时刷新
RENDER_THROTTLE_MS = 250        # 结果区重绘节流
DEVICE_POLL_MS = 5000           # 设备列表轮询（只在空闲时真正刷新）
NOTICE_HIDE_MS = 12000


def build_ui(window):
    central = QWidget()
    window.setCentralWidget(central)
    layout = QVBoxLayout(central)
    layout.setContentsMargins(16, 12, 16, 8)
    layout.setSpacing(10)

    input_group = QGroupBox("音频输入")
    input_layout = QHBoxLayout(input_group)

    window.device_combo = QComboBox()
    window.device_combo.setMinimumWidth(260)
    input_layout.addWidget(window.device_combo)

    window.btn_record = QPushButton("开始录音")
    input_layout.addWidget(window.btn_record)

    window.btn_stop = QPushButton("停止")
    window.btn_stop.setObjectName("btnStop")
    window.btn_stop.setEnabled(False)
    input_layout.addWidget(window.btn_stop)

    window.btn_file = QPushButton("选择文件")
    window.btn_file.setObjectName("btnSecondary")
    input_layout.addWidget(window.btn_file)

    layout.addWidget(input_group)

    mode_row = QHBoxLayout()
    mode_row.addWidget(QLabel("模式:"))
    window.mode_combo = QComboBox()
    window.mode_combo.addItems(["实时识别", "仅录音", "录音结束后识别"])
    window.mode_combo.setMinimumWidth(160)
    mode_row.addWidget(window.mode_combo)
    mode_row.addStretch()

    mode_row.addWidget(QLabel("音量:"))
    window.level_bar = QProgressBar()
    window.level_bar.setRange(0, 100)
    window.level_bar.setValue(0)
    window.level_bar.setFixedWidth(90)
    window.level_bar.setTextVisible(False)
    mode_row.addWidget(window.level_bar)

    window.btn_cancel_asr = QPushButton("取消转写")
    window.btn_cancel_asr.setObjectName("btnSecondary")
    mode_row.addWidget(window.btn_cancel_asr)
    layout.addLayout(mode_row)

    window.stream_label = QLabel("· 等待语音")
    window.stream_label.setWordWrap(True)
    window.stream_label.setVisible(False)
    window.stream_label.setStyleSheet(
        "color: #007AFF; font-size: 13px; padding: 4px 8px; "
        "background: rgba(0,122,255,0.08); border-radius: 4px;"
    )
    layout.addWidget(window.stream_label)

    window.notice_label = QLabel()
    window.notice_label.setWordWrap(True)
    window.notice_label.setVisible(False)
    window.notice_label.setStyleSheet(
        "font-size: 12px; padding: 4px 8px; border-radius: 4px; "
        "background: rgba(0,0,0,0.04);"
    )
    layout.addWidget(window.notice_label)

    window.result_browser = QTextBrowser()
    window.result_browser.setPlaceholderText("识别结果将显示在这里…")
    window.result_browser.setOpenExternalLinks(False)
    layout.addWidget(window.result_browser, stretch=1)

    btn_layout = QHBoxLayout()
    window.btn_export_md = QPushButton("导出 Markdown")
    window.btn_export_md.setObjectName("btnSecondary")
    btn_layout.addWidget(window.btn_export_md)

    window.btn_export = QPushButton("导出 TXT")
    window.btn_export.setObjectName("btnSecondary")
    btn_layout.addWidget(window.btn_export)

    window.btn_copy = QPushButton("复制文本")
    window.btn_copy.setObjectName("btnSecondary")
    btn_layout.addWidget(window.btn_copy)

    window.btn_clear = QPushButton("清空结果")
    window.btn_clear.setObjectName("btnSecondary")
    btn_layout.addWidget(window.btn_clear)
    btn_layout.addStretch()
    layout.addLayout(btn_layout)

    tool_layout = QHBoxLayout()
    window.btn_keywords = QPushButton("关键词")
    window.btn_keywords.setObjectName("btnSecondary")
    tool_layout.addWidget(window.btn_keywords)

    window.btn_speakers = QPushButton("说话人")
    window.btn_speakers.setObjectName("btnSecondary")
    tool_layout.addWidget(window.btn_speakers)

    window.btn_minutes = QPushButton("生成纪要")
    window.btn_minutes.setObjectName("btnSecondary")
    tool_layout.addWidget(window.btn_minutes)

    tool_layout.addStretch()

    window.btn_open_recordings = QPushButton("录音文件夹")
    window.btn_open_recordings.setObjectName("btnSecondary")
    tool_layout.addWidget(window.btn_open_recordings)
    layout.addLayout(tool_layout)

    window.progress_bar = QProgressBar()
    window.progress_bar.setVisible(False)
    layout.addWidget(window.progress_bar)

    window.status_bar = QStatusBar()
    window.setStatusBar(window.status_bar)
    window.status_label = QLabel("就绪")
    window.status_bar.addWidget(window.status_label, 1)
    window.info_label = QLabel("")
    window.status_bar.addPermanentWidget(window.info_label)

    window.btn_record.clicked.connect(window._start_recording)
    window.btn_stop.clicked.connect(window._stop_recording)
    window.btn_file.clicked.connect(window._select_file)
    window.btn_cancel_asr.clicked.connect(window._cancel_transcription)
    window.btn_export_md.clicked.connect(window._export_markdown)
    window.btn_export.clicked.connect(window._export_txt)
    window.btn_copy.clicked.connect(window._copy_text)
    window.btn_clear.clicked.connect(window._clear_result)
    window.btn_keywords.clicked.connect(window._manage_keywords)
    window.btn_speakers.clicked.connect(window._manage_speakers)
    window.btn_minutes.clicked.connect(window._open_minutes)
    window.btn_open_recordings.clicked.connect(window._open_recordings_folder)

    window.mode_combo.setCurrentText(window.config.mode)
    window.mode_combo.currentTextChanged.connect(window._on_mode_changed)

    window._refresh_devices(force=True)
    if window.config.device_index is not None:
        index = window.device_combo.findData(window.config.device_index)
        if index >= 0:
            window.device_combo.setCurrentIndex(index)



def build_timers(window):
    window.ui_timer = QTimer(window)
    window.ui_timer.setInterval(UI_TICK_MS)
    window.ui_timer.timeout.connect(window._update_status)

    window.render_timer = QTimer(window)
    window.render_timer.setSingleShot(True)
    window.render_timer.setInterval(RENDER_THROTTLE_MS)
    window.render_timer.timeout.connect(window._render_transcript)

    window.notice_timer = QTimer(window)
    window.notice_timer.setSingleShot(True)
    window.notice_timer.setInterval(NOTICE_HIDE_MS)
    window.notice_timer.timeout.connect(window.notice_label.hide)

    window.device_timer = QTimer(window)
    window.device_timer.setInterval(DEVICE_POLL_MS)
    window.device_timer.timeout.connect(window._refresh_devices)
    window.device_timer.start()

