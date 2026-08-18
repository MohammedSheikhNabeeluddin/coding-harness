$ErrorActionPreference = "Stop"

$version = "1.5.3"
$sha256 = "a40b3e5359c2c131a868f0d632aa25cd2068c35d6faef5dec04f53ce864d733d"
$projectRoot = Split-Path -Parent $PSScriptRoot
$binRoot = Join-Path $projectRoot ".forge\bin"
$destination = Join-Path $binRoot "strix-$version"
$archive = Join-Path $binRoot "strix-$version-windows-x86_64.zip"
$url = "https://github.com/usestrix/strix/releases/download/v$version/strix-$version-windows-x86_64.zip"
$image = "ghcr.io/usestrix/strix-sandbox@sha256:f6906c3114e504fd1a218fcf028d7a0e46851118403a438b63956de6ea7c4331"

New-Item -ItemType Directory -Path $binRoot -Force | Out-Null
Invoke-WebRequest -Uri $url -OutFile $archive
$actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash.ToLowerInvariant()
if ($actual -ne $sha256) {
    Remove-Item -LiteralPath $archive -Force
    throw "Strix checksum mismatch. Expected $sha256, received $actual."
}

if (Test-Path -LiteralPath $destination) {
    Remove-Item -LiteralPath $destination -Recurse -Force
}
Expand-Archive -LiteralPath $archive -DestinationPath $destination -Force
Remove-Item -LiteralPath $archive -Force

$binary = Join-Path $destination "strix-$version-windows-x86_64.exe"
& $binary --version
docker info --format '{{.OSType}} {{.ServerVersion}}'
docker pull $image
Write-Output "Installed pinned Strix at $binary"
Write-Output "Pulled pinned Strix sandbox $image"
