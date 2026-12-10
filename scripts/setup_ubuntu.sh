#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# > 1 )) || [[ ${1:-} != "" && ${1:-} != "--export" ]]; then
    echo "Хэрэглээ: bash scripts/setup_ubuntu.sh [--export]" >&2
    exit 2
fi
sudo apt-get update
sudo apt-get install -y git python3-venv python3-pip
if [[ ${1:-} == --export ]]; then
    venv=.venv-export
else
    sudo apt-get install -y libegl1 libgl1 libglib2.0-0t64 libdbus-1-3 \
        libxcb-cursor0 libxcb-xinerama0 libxkbcommon-x11-0 xwayland
    if ! sudo apt-get install -y --no-install-recommends \
            intel-opencl-icd libze-intel-gpu1 ocl-icd-libopencl1 libze1 clinfo; then
        echo "Графикийн драйвер суусангүй. OpenVINO CPU-ээр ажиллах боломжтой."
    fi
    venv=.venv
    if [[ -x .venv/bin/python ]] && .venv/bin/python -m pip show ultralytics >/dev/null 2>&1; then
        venv=.venv-desktop
        echo "Загвар хөрвүүлэх сантай .venv илэрлээ. Desktop орчныг $venv-д суулгана."
    fi
fi
if [[ ! -x "$venv/bin/python" ]]; then
    if python3.12 -c 'import ensurepip' 2>/dev/null; then
        python3.12 -m venv "$venv"
    else
        bootstrap="$(mktemp -d)"
        trap 'rm -rf "$bootstrap"' EXIT
        python3 -m venv "$bootstrap"
        "$bootstrap/bin/python" -m pip install uv
        "$bootstrap/bin/uv" venv --seed --python 3.12 "$venv"
    fi
fi
python="$venv/bin/python"
if [[ ${1:-} == --export ]]; then
    "$python" -c 'import sys; sys.exit(0 if sys.version_info[:2] in ((3, 12), (3, 13)) else "Загвар хөрвүүлэх орчинд Python 3.12 эсвэл 3.13 ашиглана уу.")'
    "$python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
    "$python" -m pip install --retries 10 --timeout 120 -e '.[export]'
else
    "$python" -m pip install --retries 10 --timeout 120 -e '.[desktop,dev]'
    "$python" - <<'PY' || {
from src.ui.desktop import opencv_distributions

raise SystemExit(set(opencv_distributions()) != {"opencv-python-headless"})
PY
        "$python" -m pip uninstall -y opencv-python opencv-python-headless \
            opencv-contrib-python opencv-contrib-python-headless
        "$python" -m pip install --no-deps --force-reinstall 'opencv-python-headless>=4.9,<5'
    }
    echo 'Төхөөрөмжийн эрх шаардлагатай бол sudo usermod -aG render,video,dialout "$USER" ажиллуулаад дахин нэвтэрнэ үү.'
fi
"$python" -m pip check
echo "Орчин бэлэн. source $venv/bin/activate ажиллуулна уу."
