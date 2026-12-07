#!/usr/bin/env bash
# 打包 macOS 应用：dist/FunASR.app（onedir，模型权重不打包）
set -euo pipefail
cd "$(dirname "$0")/.."

PY=".venv/bin/python"
# PyInstaller 默认把二进制缓存写到 ~/Library/Application Support/pyinstaller，
# 沙箱/受限环境写不进去；指到项目内，构建可重复且不留外部状态
export PYINSTALLER_CONFIG_DIR="$PWD/build/pyinstaller-config"

# PyInstaller 分析阶段会把 funasr/modelscope/torch 真导入一遍，峰值 8–12GB。
# 给一个地址空间上限：超了就让构建自己失败，而不是把整台机器拖进 swap。
if [ -z "${FUNASR_BUILD_NO_LIMIT:-}" ]; then
  ulimit -v $((8 * 1024 * 1024)) 2>/dev/null || true
  echo "==> 内存上限: 8GB（要解除请设置 FUNASR_BUILD_NO_LIMIT=1）"
fi
[ -x "$PY" ] || { echo "缺少 .venv，先按 README 建环境" >&2; exit 1; }

echo "==> 生成图标"
"$PY" scripts/make_icon.py

echo "==> PyInstaller 构建（首次约 3-8 分钟，峰值内存 8-12GB）"
echo "    建议先关掉浏览器等重进程；日志: build/pyinstaller.log"
mkdir -p build
"$PY" -m PyInstaller --noconfirm --clean --log-level WARN FunASR.spec \
  > build/pyinstaller.log 2>&1 || {
    echo "构建失败，最后 30 行日志：" >&2
    tail -30 build/pyinstaller.log >&2
    exit 1
  }

echo "==> Ad-hoc 签名（本地运行够用；分发需要开发者证书 + 公证）"
codesign --force --deep --sign - "dist/FunASR.app" >/dev/null 2>&1 || \
  echo "签名跳过（不影响本机运行）"

echo "==> 产物"
du -sh "dist/FunASR.app"
echo "启动：open 'dist/FunASR.app'"
