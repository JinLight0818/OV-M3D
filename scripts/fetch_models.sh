#!/usr/bin/env bash
# Build the Core ML models on a Mac and compile them into .mlmodelc bundles.
# The large model files are git-ignored; this script is the fetch/build step.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
MODELS="$ROOT/OVM3DApp/Resources/Models"
PYTHON="${PYTHON:-python3}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Алдаа: Core ML загварыг зөвхөн macOS дээр бэлтгэнэ." >&2
  echo "Linux дээр swift test ажиллуулж, загварын файлуудыг git-д хийхгүй." >&2
  exit 2
fi

if [[ "${1:-}" == "--install" ]]; then
  echo "Python 3.12 export орчин үүсгэж байна…"
  "$PYTHON" -m venv .venv-ios
  .venv-ios/bin/python -m pip install --upgrade pip
  .venv-ios/bin/python -m pip install ultralytics coremltools torch transformers
  shift
fi

if [[ -x "$ROOT/.venv-ios/bin/python" ]]; then
  PYTHON="$ROOT/.venv-ios/bin/python"
fi

"$PYTHON" scripts/export_coreml.py --all "$@"

mkdir -p "$MODELS"
for name in OVM3DDetector DepthAnythingV2MetricIndoorSmall; do
  package="$MODELS/$name.mlpackage"
  compiled="$MODELS/$name.mlmodelc"
  if [[ -d "$package" ]]; then
    rm -rf "$compiled"
    echo "Compiling $name…"
    xcrun coremlcompiler compile "$package" "$MODELS"
  fi
  if [[ ! -d "$compiled" ]]; then
    echo "Алдаа: $compiled үүсээгүй." >&2
    exit 1
  fi
done

find "$MODELS" -maxdepth 1 -type f -name '*.labels.json' -print
du -sh "$MODELS"/*.mlmodelc 2>/dev/null || true
echo
echo "Загварууд бэлэн. xcodegen generate-ийг нэг удаа ажиллуулна."
echo "Загварын файлуудыг git-д commit хийхгүй (50 MB-аас том)."
