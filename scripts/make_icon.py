#!/usr/bin/env python3
"""把 resources/icon.svg 渲染成 macOS 的 .icns（打包时用）。

不依赖外部工具：Qt 负责 SVG → PNG，sips/iconutil 负责多尺寸与 icns。
"""

import os
import shutil
import subprocess
import sys
import tempfile

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SVG = os.path.join(ROOT, "resources", "icon.svg")
OUT = os.path.join(ROOT, "build", "icon.icns")
SIZES = [16, 32, 64, 128, 256, 512, 1024]


def render_png(path: str, size: int) -> None:
    renderer = QSvgRenderer(QByteArray(open(SVG, "rb").read()))
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter)
    painter.end()
    image.save(path, "PNG")


def main() -> int:
    if not os.path.exists(SVG):
        print(f"缺少图标源文件: {SVG}", file=sys.stderr)
        return 1
    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        big = os.path.join(tmp, "icon_1024.png")
        render_png(big, 1024)

        iconset = os.path.join(tmp, "icon.iconset")
        os.makedirs(iconset)
        # iconutil 只认这些固定命名
        targets = [
            ("icon_16x16.png", 16), ("icon_16x16@2x.png", 32),
            ("icon_32x32.png", 32), ("icon_32x32@2x.png", 64),
            ("icon_128x128.png", 128), ("icon_128x128@2x.png", 256),
            ("icon_256x256.png", 256), ("icon_256x256@2x.png", 512),
            ("icon_512x512.png", 512), ("icon_512x512@2x.png", 1024),
        ]
        for name, size in targets:
            target = os.path.join(iconset, name)
            if size == 1024:
                shutil.copy(big, target)
            else:
                subprocess.run(["sips", "-z", str(size), str(size), big, "--out", target],
                               check=True, capture_output=True)
        subprocess.run(["iconutil", "-c", "icns", iconset, "-o", OUT], check=True)

    print(f"已生成 {OUT} ({os.path.getsize(OUT)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
