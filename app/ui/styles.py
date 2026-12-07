MAIN_STYLE = """
QMainWindow {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #f0f2f5, stop:1 #e8ecf0);
}
QGroupBox {
    font-size: 13px;
    font-weight: 500;
    border: 1px solid rgba(209, 209, 214, 0.5);
    border-radius: 10px;
    margin-top: 12px;
    padding-top: 18px;
    background: rgba(255, 255, 255, 0.45);
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 8px;
    color: #1c1c1e;
}
QPushButton {
    background-color: #007aff;
    color: white;
    border: none;
    border-radius: 6px;
    padding: 8px 18px;
    font-size: 13px;
    min-height: 20px;
}
QPushButton:hover {
    background-color: #0066d6;
}
QPushButton:pressed {
    background-color: #0055b3;
}
QPushButton:disabled {
    background-color: #c7c7cc;
    color: #8e8e93;
}
QPushButton#btnStop {
    background-color: #ff3b30;
}
QPushButton#btnStop:hover {
    background-color: #d63426;
}
QPushButton#btnStop:pressed {
    background-color: #b4281e;
}
QPushButton#btnSecondary {
    background: rgba(229, 229, 234, 0.7);
    color: #1c1c1e;
    border: 1px solid rgba(199, 199, 204, 0.3);
}
QPushButton#btnSecondary:hover {
    background: rgba(209, 209, 214, 0.85);
}
QPushButton#btnSecondary:pressed {
    background: rgba(190, 190, 195, 0.9);
}
QComboBox {
    padding: 6px 12px;
    border: 1px solid rgba(199, 199, 204, 0.6);
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.7);
    font-size: 13px;
    min-height: 20px;
}
QComboBox:hover {
    border-color: rgba(0, 122, 255, 0.5);
    background: rgba(255, 255, 255, 0.85);
}
QComboBox:focus {
    border-color: #007aff;
    background: rgba(255, 255, 255, 0.9);
}
QComboBox:on {
    background: rgba(255, 255, 255, 0.95);
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 28px;
    border: none;
    border-top-right-radius: 8px;
    border-bottom-right-radius: 8px;
    background: transparent;
}
QComboBox::down-arrow {
    width: 10px;
    height: 10px;
}
QComboBox QAbstractItemView {
    background: rgba(255, 255, 255, 0.95);
    border: 1px solid rgba(199, 199, 204, 0.6);
    border-radius: 8px;
    padding: 4px 0;
    outline: none;
}
QComboBox QAbstractItemView::item {
    padding: 6px 12px;
    min-height: 24px;
}
QComboBox QAbstractItemView::item:hover {
    background: rgba(0, 122, 255, 0.15);
    color: #1c1c1e;
}
QComboBox QAbstractItemView::item:selected {
    background: rgba(0, 122, 255, 0.2);
    color: #1c1c1e;
}
QTextBrowser {
    background: rgba(255, 255, 255, 0.75);
    border: 1px solid rgba(209, 209, 214, 0.5);
    border-radius: 10px;
    padding: 12px;
    font-size: 14px;
    font-family: "PingFang SC", "Helvetica Neue", "SF Pro Display", sans-serif;
    line-height: 1.6;
}
QTextBrowser:focus {
    border-color: rgba(0, 122, 255, 0.4);
}
QStatusBar {
    background: rgba(229, 229, 234, 0.6);
    border-top: 1px solid rgba(209, 209, 214, 0.4);
    font-size: 12px;
    color: #636366;
}
QProgressBar {
    border: 1px solid #d1d1d6;
    border-radius: 4px;
    text-align: center;
    height: 16px;
    background: #e5e5ea;
}
QProgressBar::chunk {
    background-color: #007aff;
    border-radius: 3px;
}
QPushButton#btnSecondary:disabled {
    background: rgba(229, 229, 234, 0.45);
    color: #aeaeb2;
    border: 1px solid rgba(199, 199, 204, 0.2);
}
"""
