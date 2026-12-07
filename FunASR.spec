# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置 — macOS onedir 应用包（dist/FunASR.app）。

设计取舍：
  - onedir 而不是 onefile：torch / PySide6 解压到临时目录会拖慢启动，且体积翻倍；
  - 模型权重不打包（2GB+），首次运行下载到 ~/Library/Application Support/FunASR/models，
    或用环境变量 FUNASR_MODELS 指向已有的 modelscope 缓存；
  - 窗口模式（console=False），stdout 由运行期 hook 兜到 devnull，避免 tqdm 打印报错。
"""

import os

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = os.path.abspath(os.getcwd())

datas = [(os.path.join(ROOT, "resources", "icon.svg"), "resources")]

for package in ("funasr", "modelscope", "jieba", "soundfile", "sounddevice"):
    datas += collect_data_files(package, excludes=["**/tests/**", "**/test/**", "**/examples/**"])

# funasr 的 paraformer/seaco 用 @torch.jit.script，编译时要读源文件；冻结后模块只在
# PYZ 里没有 .py，torch 会报 "Expected a single top-level function"。把源码也带上。
# modelscope 的 AST 组件索引同样按 .py 扫描，一并带上让它正常建索引。
for package in ("funasr", "modelscope"):
    datas += collect_data_files(
        package,
        include_py_files=True,
        excludes=["**/tests/**", "**/test/**", "**/examples/**"],
    )

hiddenimports = []
for package in (
    "funasr",
    "modelscope.pipelines",
    "modelscope.models.audio",
    "modelscope.preprocessors",
    "modelscope.utils",
    "modelscope.hub",
    "sounddevice",
    "soundfile",
    "pydub",
    "pypinyin",
):
    hiddenimports += collect_submodules(
        package,
        filter=lambda name: ".tests" not in name and ".test" not in name,
    )

a = Analysis(
    [os.path.join(ROOT, "run.py")],
    pathex=[ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[os.path.join(ROOT, "packaging", "runtime_hook.py")],
    excludes=["tkinter", "PyQt5", "PyQt6", "IPython", "pytest"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FunASR",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="FunASR",
)

app = BUNDLE(
    coll,
    name="FunASR.app",
    icon=os.path.join(ROOT, "build", "icon.icns"),
    bundle_identifier="com.cong.funasr",
    version="1.0.0",
    info_plist={
        "CFBundleName": "FunASR",
        "CFBundleDisplayName": "FunASR 语音识别",
        "CFBundleShortVersionString": "1.0.0",
        "CFBundleVersion": "1",
        "NSHighResolutionCapable": True,
        "LSMinimumSystemVersion": "12.0",
        "LSApplicationCategoryType": "public.app-category.productivity",
        # 打包后访问麦克风必须有这条描述，否则系统直接拒绝采集
        "NSMicrophoneUsageDescription": "FunASR 需要访问麦克风，用于把会议语音实时转写成文字。",
        "NSHumanReadableCopyright": "MIT License",
    },
)
