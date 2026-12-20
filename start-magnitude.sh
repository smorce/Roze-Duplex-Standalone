#!/usr/bin/env bash
# config.toml の [magnitude] にある fork + GGUF を CUDA で起動する。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$HERE/config.toml"
if [[ "${1:-}" == "--config" ]]; then
  [[ $# -ge 2 ]] || { echo "--config のあとにパスを指定してください。" >&2; exit 2; }
  CONFIG="$2"
  shift 2
fi
PYTHON="${DUPLEX_PYTHON:-${ROZE_PYTHON:-$HERE/.venv-engine/bin/python}}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="$(command -v python3)"
fi

VALUES="$("$PYTHON" - "$CONFIG" <<'PY'
import os
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

config_path = Path(sys.argv[1]).expanduser().resolve()
root = config_path.parent
config = tomllib.loads(config_path.read_text(encoding='utf-8')).get('magnitude', {})

def resolve(value):
    path = Path(os.path.expandvars(str(value))).expanduser()
    return str(path if path.is_absolute() else root / path)

url = urlsplit(str(config.get('base_url', 'http://127.0.0.1:10101')))
values = [
    os.environ.get('MAGNITUDE_ENGINE_BINARY') or resolve(config.get('engine_binary', 'magnitude-engine')),
    os.environ.get('MAGNITUDE_MODEL') or resolve(config.get('inference_model', '')),
    os.environ.get('MAGNITUDE_PROJECTOR') or resolve(config.get('inference_projector', '')),
    os.environ.get('MAGNITUDE_CACHE_DIR') or resolve(config.get('cache_dir', '~/.magnitude/cache/kernels')),
    url.hostname or '127.0.0.1',
    str(url.port or 10101),
    str(config.get('context_tokens', 8192)),
]
print('\t'.join(values))
PY
)"
IFS=$'\t' read -r BINARY MODEL PROJECTOR CACHE HOST PORT CONTEXT <<< "$VALUES"
if [[ ! -x "$BINARY" ]]; then
  echo "fork した magnitude-engine が実行できません: $BINARY" >&2
  echo "docs/magnitude.md の fork 適用・ビルドを行い、[magnitude] engine_binary を確認してください。" >&2
  exit 1
fi
for LABEL_PATH in "GGUF model:$MODEL" "projector:$PROJECTOR"; do
  LABEL="${LABEL_PATH%%:*}"
  PATH_VALUE="${LABEL_PATH#*:}"
  [[ -f "$PATH_VALUE" ]] || { echo "$LABEL がありません: $PATH_VALUE" >&2; exit 1; }
done
mkdir -p "$CACHE"
echo "Magnitude engine を起動します: http://$HOST:$PORT (CUDA, context=$CONTEXT)"
exec "$BINARY" --model "$MODEL" --projector "$PROJECTOR" \
  --host "$HOST" --port "$PORT" --device cuda \
  --cache-dir "$CACHE" --context-tokens "$CONTEXT" "$@"
