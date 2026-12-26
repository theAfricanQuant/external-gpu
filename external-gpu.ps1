<#
.SYNOPSIS
  Auto-detecting Windows wrapper for external-gpu.

.DESCRIPTION
  1. Prefers WSL2 (forwards directly to `external-gpu` inside WSL).
  2. Falls back to Git Bash if installed (warns clearly if `jq` is missing).
  3. Otherwise prints the single command to install WSL2 (`wsl --install`).

.EXAMPLE
  .\external-gpu.ps1 ensure auto
  .\external-gpu.ps1 status --json
  .\external-gpu.ps1 stop
#>

$ErrorActionPreference = "Stop"
$ForwardedArgs = $args

function Quote-BashArg {
  param([string]$Value)
  return "'" + ($Value -replace "'", "'`"'`"'") + "'"
}

$QuotedArgs = ($ForwardedArgs | ForEach-Object { Quote-BashArg $_ }) -join " "

# 1. Prefer WSL2 (cleanest experience on Windows)
$wslCmd = Get-Command wsl.exe -ErrorAction SilentlyContinue
if ($wslCmd) {
  $distros = (& wsl.exe -l -q 2>$null | Where-Object { $_.Trim() -ne "" })
  if ($distros) {
    & wsl.exe bash -lc "command -v external-gpu >/dev/null 2>&1" | Out-Null
    if ($LASTEXITCODE -eq 0) {
      & wsl.exe bash -lc "command -v colab >/dev/null 2>&1" | Out-Null
      if ($LASTEXITCODE -ne 0) {
        Write-Host "Missing 'colab' CLI inside WSL2. Install the Linux version inside WSL2 with:" -ForegroundColor Yellow
        Write-Host "  curl -LsSf https://astral.sh/uv/install.sh | sh && uv tool install google-colab-cli"
        Write-Host "  colab usage   # signs in with your Google/Colab account"
        exit 1
      }
      & wsl.exe bash -lc "external-gpu $QuotedArgs"
      exit $LASTEXITCODE
    }
    Write-Host "WSL2 is installed, but 'external-gpu' is not installed inside WSL yet." -ForegroundColor Yellow
    Write-Host "Run this once inside WSL (Ubuntu):"
    Write-Host "  sudo apt update && sudo apt install -y jq curl openssh-client"
    Write-Host "  curl -LsSf https://astral.sh/uv/install.sh | sh && uv tool install google-colab-cli"
    Write-Host "  colab usage   # signs in with your Google/Colab account"
    Write-Host "  git clone https://github.com/theAfricanQuant/external-gpu.git && cd external-gpu && ./install.sh"
    Write-Host "  ssh-keygen -t ed25519   # if ~/.ssh/id_ed25519.pub does not exist yet"
    exit 1
  }
}

# 2. Fallback to Git Bash
$gitBashPaths = @(
  "$env:ProgramFiles\Git\bin\bash.exe",
  "$env:ProgramFiles(x86)\Git\bin\bash.exe"
)
$gitBash = $gitBashPaths | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $gitBash) {
  $bashCmd = Get-Command bash.exe -ErrorAction SilentlyContinue
  if ($bashCmd -and ($bashCmd.Source -notmatch "System32\\bash\.exe")) {
    $gitBash = $bashCmd.Source
  }
}

if ($gitBash) {
  & $gitBash -lc "command -v jq >/dev/null 2>&1" | Out-Null
  if ($LASTEXITCODE -ne 0) {
    Write-Host "Missing required tool 'jq' in Git Bash. Install it with:" -ForegroundColor Yellow
    Write-Host "  winget install jqlang.jq"
    exit 1
  }
  & $gitBash -lc "command -v colab >/dev/null 2>&1" | Out-Null
  if ($LASTEXITCODE -ne 0) {
    Write-Host "Missing required tool 'colab' CLI. Install it in PowerShell with:" -ForegroundColor Yellow
    Write-Host "  winget install astral-sh.uv"
    Write-Host "  uv tool install google-colab-cli"
    Write-Host "  colab usage   # signs in with your Google/Colab account"
    exit 1
  }
  $scriptPath = (Join-Path $PSScriptRoot "external-gpu") -replace "\\", "/"
  $quotedScript = Quote-BashArg $scriptPath
  Write-Host "[external-gpu.ps1] Using Git Bash (WSL2 is recommended for reliable background cleanup)." -ForegroundColor DarkGray
  & $gitBash -lc "$quotedScript $QuotedArgs"
  exit $LASTEXITCODE
}

# 3. Neither WSL2 nor Git Bash found
Write-Host "Neither WSL2 nor Git Bash was detected on this Windows machine." -ForegroundColor Yellow
Write-Host "Recommended (one command, then reboot):"
Write-Host "  wsl --install"
Write-Host ""
Write-Host "After rebooting, run this inside Ubuntu:"
Write-Host "  sudo apt update && sudo apt install -y jq curl openssh-client"
Write-Host "  git clone https://github.com/theAfricanQuant/external-gpu.git && cd external-gpu && ./install.sh"
exit 1
