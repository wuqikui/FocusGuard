# Restore only the public ONNX files. Never overwrite a local model.
[CmdletBinding()]
param([switch]$VerifyOnly)
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path $PSScriptRoot -Parent) 'models'
if (!$VerifyOnly) {
    New-Item -ItemType Directory -Path $root -Force | Out-Null
}
foreach ($entry in Import-Csv (Join-Path $PSScriptRoot 'weights.tsv') -Delimiter "`t") {
    if ($entry.name -notmatch '^[a-z0-9_-]+\.onnx$' -or $entry.url -notmatch '^https://(github.com|raw\.githubusercontent\.com|media\.githubusercontent\.com)/') {
        throw "Invalid model entry: $($entry.name)"
    }
    $dest = Join-Path $root $entry.name
    if (!(Test-Path -LiteralPath $dest)) {
        if ($VerifyOnly) { throw "Missing: $dest" }
        $temp = Join-Path $root ([IO.Path]::GetRandomFileName())
        try {
            Invoke-WebRequest -UseBasicParsing -Uri $entry.url -OutFile $temp
            if ((Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash -ne $entry.sha256) {
                throw "Unexpected download checksum: $($entry.name)"
            }
            Move-Item -LiteralPath $temp -Destination $dest
        } finally {
            if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp }
        }
    }
    if ((Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash -ne $entry.sha256) {
        throw "Unexpected local checksum. File unchanged: $dest"
    }
    Write-Output "Verified $($entry.name)"
}
