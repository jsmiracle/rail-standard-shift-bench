# P7 run: client project documents on top of the national standards table. Untrained Qwen3-8B (V1C, V1) and Qwen3-4B
# (V2C), supervised QLoRA fine-tuning of Qwen3-4B on the P7 training rows (seeds 1-3, each followed by its evaluation)
# and, optional and last, the three P4 fine-tuned adapters; zip of the results.
#   powershell -ExecutionPolicy Bypass -File .\run_all_windows.ps1
# Uses the Python environment C:\p2\.venv and the model cache C:\p2\hf_cache (the same as P2-P6); the optional last
# stage uses the adapters saved by P4 in C:\p4\adapters\sft_s1 .. sft_s3 (a missing one is skipped). Nothing is downloaded.
# Order: s0_env (environment report and the plan with expected times);
#   smoke test: s1_smoke_sft = two optimizer steps on the eight longest training rows (the longest row gets a backward
#   pass after the first optimizer step; the registered max_length is checked on every training row), then
#   s1_smoke_8b = Qwen3-8B on the longest V1C prompt. If the smoke test fails, no later stage runs (send the zip);
#   b1 Qwen3-8B V1C main test; b2 Qwen3-8B V1 main test; b3 Qwen3-4B V2C main and secondary test;
#   for every seed: t<seed> fine-tuning, e<seed> its adapter V2C main and secondary test;
#   for every seed: p<seed> P4 adapter V2C main test (optional, last); pack.
# Running it again continues where it stopped: finished stages are skipped, an unfinished fine-tuning continues from its
# last checkpoint (every 50 optimizer steps), answers already saved are kept.
# Seeds in parts: -Seeds 1 , then -Seeds "2,3"     Without the optional last stage: -NoP4     Rehearsal: -Backend mock
# This file is plain ASCII on purpose: Windows PowerShell 5.1 reads a script without BOM in the local code page.
param(
  [string]$Backend = "hf",
  [string]$Python = "",
  [string]$P4AdapterRoot = "C:\p4\adapters",
  [string]$Seeds = "1,2,3",
  [switch]$NoP4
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
Remove-Item Env:\P7_DATA_DIR -ErrorAction SilentlyContinue
Remove-Item Env:\P7_OUT_DIR -ErrorAction SilentlyContinue
Remove-Item Env:\P7_DEV_MOCK_FAIL -ErrorAction SilentlyContinue
try { [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false } catch { }

$res = Join-Path $PSScriptRoot "results"
New-Item -ItemType Directory -Force -Path $res | Out-Null
$logDir = "results/logs"
$adp = "adapters"
$marker = "adapter_model.safetensors"
if ($Backend -ne "hf") {
  $logDir = "results/" + $Backend + "/logs"
  $adp = "adapters/" + $Backend
}
if ($Backend -eq "mock") { $marker = "MOCK_ADAPTER.txt" }
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$transcriptOn = $false
try {
  Start-Transcript -Path (Join-Path $res ("transcript_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".txt")) -Append | Out-Null
  $transcriptOn = $true
} catch { Write-Host ("transcript not started: " + $_.Exception.Message) }

function Invoke-Stage([string]$Name, [string[]]$PyArgs) {
  Write-Host ""
  Write-Host ("=== START " + $Name + "  " + (Get-Date -Format "HH:mm:ss"))
  $env:P7_STAGE = $Name
  $env:P7_LOG_FILE = Join-Path $logDir ($Name + ".log")
  $global:LASTEXITCODE = -1
  & $py @PyArgs
  Write-Host ("=== END   " + $Name + "  exit " + $LASTEXITCODE + "  " + (Get-Date -Format "HH:mm:ss"))
}
# The exit code of a stage is read from $LASTEXITCODE right after the call (set to -1 first, so that a Python that could
# not be started never leaves the code of the stage before). The function gives back no value, so the output of Python
# goes to the console and the transcript as in P5 and P6. Every stage also writes results\logs\<stage>.log .

# The full runs need P7_COMMIT.txt (first line = the 40-character hash of the pre-registration commit). Without it only
# the environment report and the smoke test run; scripts/common.py refuses a full run on its own as well.
$commitOk = $true
if ($Backend -eq "hf") {
  $commitOk = $false
  $commitFile = Join-Path $PSScriptRoot "P7_COMMIT.txt"
  if (Test-Path -LiteralPath $commitFile) {
    $firstLine = [string](Get-Content -LiteralPath $commitFile -TotalCount 1)
    if ($firstLine -cmatch "^\s*[0-9a-f]{40}(\s|\z)") { $commitOk = $true }
  }
}
$p4Word = "yes"
if ($NoP4) { $p4Word = "no" }

Write-Host ("python: " + $py + " ; HF_HOME: " + $env:HF_HOME + " ; backend: " + $Backend + " ; seeds: " + $Seeds + " ; P4 adapters: " + $P4AdapterRoot + " ; optional last stage: " + $p4Word)
Write-Host "Do not close this window. The plan with the expected time of every stage is printed below (about 4 hours in total)."
Invoke-Stage -Name "s0_env" -PyArgs @("scripts/env_report.py", "--adapter_root", $P4AdapterRoot, "--seeds", $Seeds, "--p4", $p4Word, "--backend", $Backend)

$smokeOk = $false
Invoke-Stage -Name "s1_smoke_sft" -PyArgs @("scripts/train_sft.py", "--seed", "0", "--train", "data/smoke_p7.jsonl", "--limit", "8", "--max_steps", "2", "--probe_file", "data/train_p7.jsonl", "--out", ($adp + "/smoke"), "--backend", $Backend)
$c1 = $LASTEXITCODE
$c2 = 1
if ($c1 -eq 0) {
  Invoke-Stage -Name "s1_smoke_8b" -PyArgs @("scripts/run_infer.py", "--model", "qwen3_8b", "--items", "data/smoke_p7.jsonl", "--variants", "V1C", "--limit", "1", "--run_tag", "smoke__qwen3_8b", "--backend", $Backend)
  $c2 = $LASTEXITCODE
}
if (($c1 -eq 0) -and ($c2 -eq 0)) { $smokeOk = $true }

$go = $false
if (-not $smokeOk) {
  Write-Host ""
  Write-Host "=== STOP: the smoke test did not pass; the long stages were not started. Send the zip made below."
} elseif (-not $commitOk) {
  Write-Host ""
  Write-Host "=== STOP: P7_COMMIT.txt is missing or its first line is not a 40-character commit hash; the long stages were not started."
  Write-Host "    Unpack the package again into a new folder (README_RU.md)."
} else {
  $go = $true
}

if ($go) {
  Invoke-Stage -Name "b1_base_8b_v1c" -PyArgs @("scripts/run_infer.py", "--model", "qwen3_8b", "--items", "data/items_p7_main.jsonl", "--variants", "V1C", "--run_tag", "qwen3_8b__base", "--backend", $Backend)
  Invoke-Stage -Name "b2_base_8b_v1" -PyArgs @("scripts/run_infer.py", "--model", "qwen3_8b", "--items", "data/items_p7_main.jsonl", "--variants", "V1", "--run_tag", "qwen3_8b__base", "--backend", $Backend)
  Invoke-Stage -Name "b3_base_4b_v2c" -PyArgs @("scripts/run_infer.py", "--model", "qwen3_4b_2507", "--items", "data/items_p7_main.jsonl,data/items_p7_sub.jsonl", "--variants", "V2C", "--run_tag", "qwen3_4b_2507__base", "--backend", $Backend)
  foreach ($s in ($Seeds -split ",")) {
    $s = $s.Trim()
    if ($s -eq "") { continue }
    $out = $adp + "/sft_s" + $s
    Invoke-Stage -Name ("t" + $s + "_sft") -PyArgs @("scripts/train_sft.py", "--seed", $s, "--out", $out, "--backend", $Backend)
    if (Test-Path -LiteralPath (Join-Path $out $marker)) {
      Invoke-Stage -Name ("e" + $s + "_eval_v2c") -PyArgs @("scripts/run_infer.py", "--model", "qwen3_4b_2507", "--items", "data/items_p7_main.jsonl,data/items_p7_sub.jsonl", "--variants", "V2C", "--adapter", $out, "--run_tag", ("qwen3_4b_2507__sft_s" + $s), "--backend", $Backend)
    } else {
      Write-Host ("=== SKIPPED e" + $s + "_eval_v2c : the fine-tuned adapter of seed " + $s + " was not saved (see results\logs)")
    }
  }
  if ($NoP4) {
    Write-Host ""
    Write-Host "=== SKIPPED the optional last stage (P4 adapters): -NoP4 was given"
  } else {
    foreach ($s in ($Seeds -split ",")) {
      $s = $s.Trim()
      if ($s -eq "") { continue }
      $p4 = Join-Path $P4AdapterRoot ("sft_s" + $s)
      if (Test-Path -LiteralPath (Join-Path $p4 $marker)) {
        Invoke-Stage -Name ("p" + $s + "_p4adapter_v2c") -PyArgs @("scripts/run_infer.py", "--model", "qwen3_4b_2507", "--items", "data/items_p7_main.jsonl", "--variants", "V2C", "--adapter", $p4, "--run_tag", ("qwen3_4b_2507__p4sft_s" + $s), "--backend", $Backend)
      } else {
        Write-Host ("=== SKIPPED p" + $s + "_p4adapter_v2c : P4 adapter not found at " + $p4 + " (optional stage)")
      }
    }
  }
}

Invoke-Stage -Name "pack" -PyArgs @("scripts/pack_p7.py")
if ($transcriptOn) { try { Stop-Transcript | Out-Null } catch { } }
