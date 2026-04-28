# Self-signed TLS for local nginx (same as generate_certs.sh). Requires OpenSSL on PATH.
# Git for Windows includes openssl.exe — or: choco install openssl / winget install OpenSSL
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$certs = Join-Path $root "nginx\certs"
New-Item -ItemType Directory -Force -Path $certs | Out-Null
$key = Join-Path $certs "server.key"
$crt = Join-Path $certs "server.crt"
$openssl = Get-Command openssl -ErrorAction SilentlyContinue
if (-not $openssl) {
    Write-Error "openssl not found. Install OpenSSL or run: bash scripts/generate_certs.sh from Git Bash."
}
& openssl req -x509 -nodes -days 365 -newkey rsa:2048 `
    -keyout $key -out $crt `
    -subj "/CN=localhost"
Write-Host "Wrote $crt and $key"
