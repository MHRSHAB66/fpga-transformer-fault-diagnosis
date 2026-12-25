# SP04 build driver (same steps as tools/build_raw_core.ps1, run inside the SP04 worktree on D:).
#   powershell -File hls/research/sp04_dsp/build_sp04.ps1 -Variant c3 -Source transformer_top_sp04_c3_k1.cpp -MaxDsp 210
# -MaxDsp -1 = no MAX_DSP on the transformer IP synthesis. -SynthOnly stops after synth_1
# (not used yet). Logs: tmp/sp04_<variant>_logs/. Vivado/HLS temp files on D:.
param([Parameter(Mandatory)][string]$Variant, [Parameter(Mandatory)][string]$Source, [int]$MaxDsp = 210)
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
$hls = "G:\Xilinx\Vitis_HLS\2020.2\bin\vitis_hls.bat"
$vivado = "G:\Xilinx\Vivado\2020.2\bin\vivado.bat"
$env:TEMP = "D:\sp04_dsp\temp"; $env:TMP = "D:\sp04_dsp\temp"
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
$logs = Join-Path $root "tmp\sp04_${Variant}_logs"
New-Item -ItemType Directory -Force $logs | Out-Null
Set-Location $root
"START $(Get-Date -Format o) variant=$Variant source=$Source maxdsp=$MaxDsp" | Out-File (Join-Path $logs "steps.txt")
& $hls -f hls/research/sp04_dsp/run_sp04_hls.tcl $Variant $Source 1 *> (Join-Path $logs "hls.log")
"HLS_DONE $(Get-Date -Format o)" | Out-File -Append (Join-Path $logs "steps.txt")
$ipdir = Join-Path $root ("sp04_$Variant\sol1\impl\ip")
$pack = Join-Path $ipdir "run_ippack.tcl"
(Get-Content $pack) -replace '^set Revision\s+"\d+"', 'set Revision    "1"' | Set-Content -Encoding ascii $pack
Set-Location $ipdir
& $vivado -notrace -mode batch -source run_ippack.tcl *> (Join-Path $logs "ippack.log")
if (-not (Test-Path (Join-Path $ipdir "xilinx_com_hls_transformer_top_1_0.zip"))) { throw "IP packaging failed" }
"IPPACK_DONE $(Get-Date -Format o)" | Out-File -Append (Join-Path $logs "steps.txt")
Remove-Item -Recurse -Force (Join-Path $root "tmp\v$Variant") -ErrorAction SilentlyContinue
$env:SP04_VARIANT = $Variant; $env:SP04_MAX_DSP = "$MaxDsp"
Set-Location $logs
& $vivado -mode batch -notrace -source (Join-Path $root "hls\research\sp04_dsp\run_sp04_system.tcl") *> (Join-Path $logs "vivado.log")
"VIVADO_DONE $(Get-Date -Format o)" | Out-File -Append (Join-Path $logs "steps.txt")
Set-Location $root
"BUILD_DONE"
