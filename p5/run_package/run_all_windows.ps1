# P5 run: environment report, smoke test, untrained Qwen3-8B (V1) and Qwen3-4B (V1, V2), the three P4 fine-tuned
# Qwen3-4B adapters (V2) on the P5 real-document items, zip of the results.
#   powershell -ExecutionPolicy Bypass -File .\run_all_windows.ps1
# Uses the Python environment C:\p2\.venv and the model cache C:\p2\hf_cache (the same as P2, P3 and P4) and the
# adapters saved by P4 in C:\p4\adapters\sft_s1 .. sft_s3 (a missing adapter is skipped, the other stages still run).
# Running it again continues where it stopped: items with a saved output are skipped.
# Rehearsal without models: powershell -ExecutionPolicy Bypass -File .\run_all_windows.ps1 -Backend mock
# This file is plain ASCII on purpose: Windows PowerShell 5.1 reads a script without BOM in the local code page.
param(
  [string]$Backend = "hf",
  [string]$Python = "",
  [string]$AdapterRoot = "C:\p4\adapters"
)

$ErrorActionPreference = "Continue"
Set-Location -LiteralPath $PSScriptRoot

$p2 = "C:\p2"
$py = ""
if ($Python -ne "") {
  $py = $Python
} elseif (Test-Path -LiteralPath (Join-Path $p2 ".venv\Scripts\python.exe")) {
  $py = Join-Path $p2 ".venv\Scripts\python.exe"
  $env:HF_HOME = Join-Path $p2 "hf_cache"
}
if ($py -eq "") {
  Write-Host "ERROR: the Python environment C:\p2\.venv\Scripts\python.exe was not found. Nothing was run."
  exit 1
}
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
Remove-Item Env:\P5_DATA_DIR -ErrorAction SilentlyContinue
Remove-Item Env:\P5_OUT_DIR -ErrorAction SilentlyContinue
try { [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false } catch { }

$res = Join-Path $PSScriptRoot "results"
New-Item -ItemType Directory -Force -Path $res | Out-Null
$transcriptOn = $false
try {
  Start-Transcript -Path (Join-Path $res ("transcript_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".txt")) -Append | Out-Null
  $transcriptOn = $true
} catch { Write-Host ("transcript not started: " + $_.Exception.Message) }

function Invoke-Stage([string]$Name, [string[]]$PyArgs) {
  Write-Host ""
  Write-Host ("=== START " + $Name + "  " + (Get-Date -Format "HH:mm:ss"))
  & $py @PyArgs
  Write-Host ("=== END   " + $Name + "  exit " + $LASTEXITCODE + "  " + (Get-Date -Format "HH:mm:ss"))
}

Write-Host ("python: " + $py + " ; HF_HOME: " + $env:HF_HOME + " ; backend: " + $Backend + " ; adapters: " + $AdapterRoot)
Invoke-Stage -Name "s0_env" -PyArgs @("scripts/env_report.py", "--adapter_root", $AdapterRoot)
Invoke-Stage -Name "s1_smoke_8b" -PyArgs @("scripts/run_infer.py", "--model", "qwen3_8b", "--items", "data/smoke_p5.jsonl", "--variants", "V1", "--limit", "2", "--backend", $Backend)
Invoke-Stage -Name "f1_base_8b_v1" -PyArgs @("scripts/run_infer.py", "--model", "qwen3_8b", "--items", "data/items_p5.jsonl", "--variants", "V1", "--backend", $Backend)
Invoke-Stage -Name "f2_base_4b_v1v2" -PyArgs @("scripts/run_infer.py", "--model", "qwen3_4b_2507", "--items", "data/items_p5.jsonl", "--variants", "V1,V2", "--backend", $Backend)
foreach ($s in 1, 2, 3) {
  $ad = Join-Path $AdapterRoot ("sft_s" + $s)
  $marker = "adapter_model.safetensors"
  if ($Backend -eq "mock") { $marker = "MOCK_ADAPTER.txt" }
  if (Test-Path -LiteralPath (Join-Path $ad $marker)) {
    Invoke-Stage -Name ("f3_sft_s" + $s) -PyArgs @("scripts/run_infer.py", "--model", "qwen3_4b_2507", "--items", "data/items_p5.jsonl", "--variants", "V2", "--adapter", $ad, "--backend", $Backend)
  } else {
    Write-Host ("=== SKIPPED f3_sft_s" + $s + " : adapter not found at " + $ad)
  }
}
Invoke-Stage -Name "pack" -PyArgs @("scripts/pack_p5.py")
if ($transcriptOn) { try { Stop-Transcript | Out-Null } catch { } }
