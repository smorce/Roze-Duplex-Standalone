$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root '.venv-server\Scripts\python.exe'
if (-not (Test-Path $Python)) {
    throw "server 用 Python がありません: $Python。README の環境構築を行ってください。"
}
Set-Location $Root
& $Python (Join-Path $Root 'server.py') --config (Join-Path $Root 'config.toml') @args
