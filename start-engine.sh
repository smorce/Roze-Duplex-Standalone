#!/usr/bin/env bash
# ATD + Gemma / Magnitude + 常駐 TTS worker + 表示用 ASR を起動する。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${DUPLEX_PYTHON:-$HERE/.venv-engine/bin/python}"
if [[ ! -x "$PYTHON" && -x "$HOME/env2/work/aituber-fullduplex/.venv/bin/python" ]]; then
  # 実測済み環境がリポジトリ外にある構成（README の既存環境を使う場合）。
  PYTHON="$HOME/env2/work/aituber-fullduplex/.venv/bin/python"
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "engine 用 Python がありません: $PYTHON" >&2
  echo "README の engine 環境構築を行うか、DUPLEX_PYTHON を指定してください。" >&2
  exit 1
fi
cd "$HERE"
exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 FISH_ATD_FORCE_SDPA=1 \
  OMP_NUM_THREADS=14 MKL_NUM_THREADS=14 \
  "$PYTHON" "$HERE/duplex_engine.py" --config "$HERE/config.toml" "$@"
