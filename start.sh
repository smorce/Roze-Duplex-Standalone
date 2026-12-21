#!/usr/bin/env bash
# Magnitude serve → duplex engine（音声 sidecar も子プロセスで起動）→ Web server。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$HERE/config.toml"
if [[ "${1:-}" == "--config" ]]; then
  [[ $# -ge 2 ]] || { echo "--config のあとにパスを指定してください。" >&2; exit 2; }
  CONFIG="$2"
  shift 2
fi
# engine 用 Python を解決して子スクリプトへ渡す。ROZE_PYTHON は server 用なので
# engine には使わない（依存が違う）。未指定時はリポジトリ内 .venv-engine、
# 次に実測済みのリポジトリ外環境（README 参照）を探す。
if [[ -z "${DUPLEX_PYTHON:-}" ]]; then
  if [[ -x "$HERE/.venv-engine/bin/python" ]]; then
    DUPLEX_PYTHON="$HERE/.venv-engine/bin/python"
  elif [[ -x "$HOME/env2/work/aituber-fullduplex/.venv/bin/python" ]]; then
    DUPLEX_PYTHON="$HOME/env2/work/aituber-fullduplex/.venv/bin/python"
  fi
fi
[[ -n "${DUPLEX_PYTHON:-}" ]] && export DUPLEX_PYTHON
PYTHON="${DUPLEX_PYTHON:-${ROZE_PYTHON:-$HERE/.venv-engine/bin/python}}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="$(command -v python3)"
fi
VALUES="$("$PYTHON" - "$CONFIG" <<'PY'
import sys
import tomllib
from pathlib import Path
full = tomllib.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
duplex = full.get('duplex', {})
magnitude = full.get('magnitude', {})
print('\t'.join([
    str(duplex.get('llm', 'magnitude')).strip().lower(),
    str(magnitude.get('base_url', 'http://127.0.0.1:10101')),
    str(duplex.get('engine_host', '127.0.0.1')),
    str(duplex.get('engine_port', 17965)),
]))
PY
)"
IFS=$'\t' read -r LLM BASE_URL ENGINE_HOST ENGINE_PORT <<< "$VALUES"

MAGNITUDE_PID=''
ENGINE_PID=''
SERVER_PID=''
cleanup() {
  trap - EXIT INT TERM
  for PID in "$SERVER_PID" "$ENGINE_PID" "$MAGNITUDE_PID"; do
    [[ -n "$PID" ]] && kill "$PID" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

if [[ "$LLM" == "magnitude" ]]; then
  if "$PYTHON" - "$BASE_URL" <<'PY'
import sys
import urllib.request
try:
    with urllib.request.urlopen(sys.argv[1].rstrip('/') + '/health', timeout=2) as response:
        raise SystemExit(0 if response.status == 200 else 1)
except Exception:
    raise SystemExit(1)
PY
  then
    echo "起動済みの Magnitude engine を使います: $BASE_URL"
  else
    "$HERE/start-magnitude.sh" --config "$CONFIG" &
    MAGNITUDE_PID=$!
  fi
  "$PYTHON" - "$BASE_URL" "$MAGNITUDE_PID" <<'PY'
import os
import sys
import time
import urllib.request
url = sys.argv[1].rstrip('/') + '/health'
pid = int(sys.argv[2]) if sys.argv[2] else None
deadline = time.monotonic() + 240
while time.monotonic() < deadline:
    if pid is not None:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            raise SystemExit('Magnitude engine が health 応答の前に終了しました。起動ログを確認してください。')
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            if response.status == 200:
                print('Magnitude engine ready: ' + url, flush=True)
                raise SystemExit(0)
    except Exception:
        pass
    time.sleep(1)
raise SystemExit('Magnitude engine が 240 秒以内に ready になりませんでした: ' + url)
PY
elif [[ "$LLM" != "transformers" ]]; then
  echo '[duplex] llm は "magnitude" か "transformers" を指定してください。' >&2
  exit 2
fi

"$HERE/start-engine.sh" --config "$CONFIG" &
ENGINE_PID=$!
"$PYTHON" - "$ENGINE_HOST" "$ENGINE_PORT" "$ENGINE_PID" <<'PY'
import os
import socket
import sys
import time
host, port, pid = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
deadline = time.monotonic() + 600
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        raise SystemExit('duplex engine が待受の前に終了しました。起動ログを確認してください。')
    try:
        with socket.create_connection((host, port), timeout=1):
            print('duplex engine ready: %s:%d' % (host, port), flush=True)
            raise SystemExit(0)
    except OSError:
        time.sleep(1)
raise SystemExit('duplex engine が 600 秒以内に ready になりませんでした。')
PY

"$HERE/start-server.sh" --config "$CONFIG" &
SERVER_PID=$!
echo "Roze Duplex Standalone: http://127.0.0.1:17963 (Ctrl+C で全プロセス停止)"
if [[ -n "$MAGNITUDE_PID" ]]; then
  wait -n "$MAGNITUDE_PID" "$ENGINE_PID" "$SERVER_PID" || true
else
  wait -n "$ENGINE_PID" "$SERVER_PID" || true
fi
