# P6 run: short reward learning (the GRPO step of the P4 reward check) with dynamic sampling, starting from the three P4
# fine-tuned adapters of Qwen3-4B, then greedy evaluation on the P6 format-test and on the P5 real-document items.
#   powershell -ExecutionPolicy Bypass -File .\run_all_windows.ps1
# Uses the Python environment C:\p2\.venv and the model cache C:\p2\hf_cache (the same as P2-P5) and the adapters saved by
# P4 in C:\p4\adapters\sft_s1 .. sft_s3. Nothing is downloaded.
# Order: environment report; smoke test (2 reward groups on the 2 longest prompts after one optimizer step, and 2 answers
# with the smoke adapter); then for every seed:
# format-test with the fine-tuned adapter (before), reward learning (at most 120 groups or 90 minutes), format-test and
# P5 items with the new adapter (after); zip of the results.
# If the smoke test fails, the long stages are not started (send the zip).
# Running it again continues where it stopped: finished stages are skipped, an unfinished reward run starts again.
# One seed only: -Seeds 1        Rehearsal without models: -Backend mock
# This file is plain ASCII on purpose: Windows PowerShell 5.1 reads a script without BOM in the local code page.
param(
  [string]$Backend = "hf",
  [string]$Python = "",
  [string]$AdapterRoot = "C:\p4\adapters",
  [string]$Seeds = "1,2,3"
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
Remove-Item Env:\P6_DATA_DIR -ErrorAction SilentlyContinue
Remove-Item Env:\P6_OUT_DIR -ErrorAction SilentlyContinue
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
  $env:P6_STAGE = $Name
  & $py @PyArgs
  Write-Host ("=== END   " + $Name + "  exit " + $LASTEXITCODE + "  " + (Get-Date -Format "HH:mm:ss"))
}
# The exit code of a stage is read from $LASTEXITCODE right after the call. The function gives back no value, so the
# output of Python goes to the console and the transcript as in P5.

$marker = "adapter_model.safetensors"
if ($Backend -eq "mock") { $marker = "MOCK_ADAPTER.txt" }
$smokeRoot = "results/smoke"
if ($Backend -ne "hf") { $smokeRoot = "results/" + $Backend + "/smoke" }

Write-Host ("python: " + $py + " ; HF_HOME: " + $env:HF_HOME + " ; backend: " + $Backend + " ; adapters: " + $AdapterRoot + " ; seeds: " + $Seeds)
Invoke-Stage -Name "s0_env" -PyArgs @("scripts/env_report.py", "--adapter_root", $AdapterRoot)

$smokeOk = $false
$sft1 = Join-Path $AdapterRoot "sft_s1"
if (Test-Path -LiteralPath (Join-Path $sft1 $marker)) {
  Invoke-Stage -Name "s1_smoke_grpo" -PyArgs @("scripts/grpo_p6.py", "--seed", "1", "--start_adapter", $sft1, "--limit", "2", "--max_groups", "2", "--memory_check", "--backend", $Backend)
  $c1 = $LASTEXITCODE
  $c2 = 1
  if ($c1 -eq 0) {
    Invoke-Stage -Name "s2_smoke_infer" -PyArgs @("scripts/run_infer.py", "--model", "qwen3_4b_2507", "--items", "data/items_p6_test.jsonl", "--variants", "V2", "--limit", "2", "--adapter", ($smokeRoot + "/adapters/grpo_smoke_s1"), "--run_tag", "smoke__grpo_s1", "--backend", $Backend)
    $c2 = $LASTEXITCODE
  }
  if (($c1 -eq 0) -and ($c2 -eq 0)) { $smokeOk = $true }
} else {
  Write-Host ("=== SKIPPED smoke test: adapter not found at " + $sft1)
}

if ($smokeOk) {
  foreach ($s in ($Seeds -split ",")) {
    $s = $s.Trim()
    if ($s -eq "") { continue }
    $sft = Join-Path $AdapterRoot ("sft_s" + $s)
    if (-not (Test-Path -LiteralPath (Join-Path $sft $marker))) {
      Write-Host ("=== SKIPPED seed " + $s + " : adapter not found at " + $sft)
      continue
    }
    $out = "adapters/grpo_s" + $s
    if ($Backend -ne "hf") { $out = "adapters/" + $Backend + "_grpo_s" + $s }
    Invoke-Stage -Name ("b" + $s + "_before_test") -PyArgs @("scripts/run_infer.py", "--model", "qwen3_4b_2507", "--items", "data/items_p6_test.jsonl", "--variants", "V2", "--adapter", $sft, "--run_tag", ("p6test__sft_s" + $s), "--backend", $Backend)
    Invoke-Stage -Name ("g" + $s + "_grpo") -PyArgs @("scripts/grpo_p6.py", "--seed", $s, "--start_adapter", $sft, "--out", $out, "--backend", $Backend)
    if (Test-Path -LiteralPath (Join-Path $out $marker)) {
      Invoke-Stage -Name ("a" + $s + "_after_test") -PyArgs @("scripts/run_infer.py", "--model", "qwen3_4b_2507", "--items", "data/items_p6_test.jsonl", "--variants", "V2", "--adapter", $out, "--run_tag", ("p6test__grpo_s" + $s), "--backend", $Backend)
      Invoke-Stage -Name ("a" + $s + "_after_p5") -PyArgs @("scripts/run_infer.py", "--model", "qwen3_4b_2507", "--items", "data/items_p5.jsonl", "--variants", "V2", "--adapter", $out, "--run_tag", ("p5__grpo_s" + $s), "--backend", $Backend)
    } else {
      Write-Host ("=== SKIPPED after-evaluation of seed " + $s + " : the reward-learned adapter was not saved (see results/logs)")
    }
  }
} else {
  Write-Host "=== STOP: the smoke test did not pass; the long stages were not started. Send the zip made below."
}

Invoke-Stage -Name "pack" -PyArgs @("scripts/pack_p6.py")
if ($transcriptOn) { try { Stop-Transcript | Out-Null } catch { } }
