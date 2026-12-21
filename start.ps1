# Roze Duplex Standalone を PowerShell からまとめて起動する。
# engine / Magnitude は WSL2 側で動くため、実体は WSL 内の ./start.sh を呼ぶ。
# 停止はこのターミナルで Ctrl+C を1回。
param(
    [string]$Distro = 'Ubuntu-24.04',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

# Windows パスを WSL パスへ変換する（wslpath が使えない場合は /mnt/<drive> 形式へ）。
$WslRoot = $null
try {
    $WslRoot = (& wsl.exe -d $Distro -- wslpath -a $Root 2>$null | Select-Object -First 1)
    if ($WslRoot) { $WslRoot = $WslRoot.Trim() }
} catch { }
if (-not $WslRoot) {
    if ($Root -match '^([A-Za-z]):\\(.*)$') {
        $WslRoot = '/mnt/' + $Matches[1].ToLower() + '/' + ($Matches[2] -replace '\\', '/')
    } else {
        throw "WSL パスへ変換できませんでした: $Root"
    }
}

# シングルクォートをエスケープして bash -lc へ渡す。
$Quoted = "'" + ($WslRoot -replace "'", "'\''") + "'"
$Command = "cd $Quoted && exec ./start.sh"

if ($DryRun) {
    Write-Host "wsl.exe -d $Distro -- bash -lc `"$Command`""
    exit 0
}

Write-Host "Roze Duplex Standalone を起動します（WSL: $Distro）"
Write-Host "ready になったらブラウザで http://127.0.0.1:17963 を開いてください。停止は Ctrl+C です。"
& wsl.exe -d $Distro -- bash -lc $Command
exit $LASTEXITCODE
