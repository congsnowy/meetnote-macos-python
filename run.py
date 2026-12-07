#!/usr/bin/env python3
import sys
import os

# PyTorch MPS 与 Qt Metal 渲染冲突，强制使用 CPU
os.environ["PYTORCH_MPS_ENABLE"] = "0"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
os.environ["OMP_NUM_THREADS"] = "4"

sys.path.insert(0, os.path.dirname(__file__))

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QIcon
from PySide6.QtCore import QTimer
from app import paths
from app.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    paths.ensure_runtime_dirs()
    icon_path = os.path.join(paths.resource_dir(), "icon.svg")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    window = MainWindow()
    window.show()
    QTimer.singleShot(100, window.load_model)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
