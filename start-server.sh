#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${ROZE_PYTHON:-$HERE/.venv-server/bin/python}"
if [[ ! -x "$PYTHON" && -x "$HOME/env2/work/aituber-fullduplex/.venv-server/bin/python" ]]; then
  PYTHON="$HOME/env2/work/aituber-fullduplex/.venv-server/bin/python"
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "server 用 Python がありません: $PYTHON" >&2
  exit 1
fi
cd "$HERE"
exec "$PYTHON" "$HERE/server.py" --config "$HERE/config.toml" "$@"
