# Download a prebuilt llama.cpp (Vulkan build: runs on NVIDIA/AMD/Intel GPUs, no CUDA install needed)
# into bin\llama.cpp. Pass -Build cuda-12.4 for the CUDA build (also downloads the CUDA runtime DLLs).
param([string]$Tag = "b11966", [string]$Build = "vulkan")

$ErrorActionPreference = "Stop"
$dest = Join-Path $PSScriptRoot "..\bin\llama.cpp"
New-Item -ItemType Directory -Force $dest | Out-Null
$base = "https://github.com/ggml-org/llama.cpp/releases/download/$Tag"
$zips = @("llama-$Tag-bin-win-$Build-x64.zip")
if ($Build -like "cuda-*") { $zips += "cudart-llama-bin-win-$Build-x64.zip" }
foreach ($zip in $zips) {
    $tmp = Join-Path $env:TEMP $zip
    Write-Host "Downloading $zip"
    Invoke-WebRequest "$base/$zip" -OutFile $tmp
    Expand-Archive $tmp -DestinationPath $dest -Force
    Remove-Item $tmp
}
& (Join-Path $dest "llama-server.exe") --list-devices
