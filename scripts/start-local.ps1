$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    if (-not $env:DJANGO_SECRET_KEY) {
        $env:DJANGO_SECRET_KEY = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
    }
    & .\.venv\Scripts\python -m scripts.local_samples
    if ($LASTEXITCODE -ne 0) {throw 'Could not prepare local validation samples.'}
    docker compose -p pneumoai-release -f compose.yaml -f compose.local.yaml up --build --wait --wait-timeout 240 -d
    if ($LASTEXITCODE -ne 0) {throw 'Local Compose startup failed.'}
    Write-Host 'Open http://127.0.0.1:8080/#gallery'
} finally {
    Pop-Location
}
