$ErrorActionPreference = 'Stop'
$target = Join-Path $PSScriptRoot '../data'
[IO.Directory]::CreateDirectory($target) | Out-Null
$archive = Join-Path $target 'chest-xray-v2.zip'
if (Test-Path $archive) { throw 'Archive already exists. Run the audit directly.' }
$partial = "$archive.part"
curl.exe --fail --location --retry 3 --silent --show-error --output $partial 'https://api.kaggle.com/v1/datasets/download/paultimothymooney/chest-xray-pneumonia?datasetVersionNumber=2'
if ($LASTEXITCODE) { throw 'Kaggle archive download failed.' }
Move-Item -LiteralPath $partial -Destination $archive
