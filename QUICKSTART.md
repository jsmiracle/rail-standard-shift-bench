# Quick start

[한국어](QUICKSTART.ko.md) · [README](README.md)

## 1. Recompute the published numbers (no GPU, under a minute)

You only need Python 3.9 or newer (standard library only).

```bash
git clone https://github.com/jsmiracle/rail-standard-shift-bench.git
cd rail-standard-shift-bench
python checker/reproduce.py          # P3, last line: RESULT: REPRODUCED
python p4/checker/reproduce_p4.py    # P4
python p5/checker/reproduce_p5.py    # P5
python p6/checker/reproduce_p6.py    # P6
```

Exit code 0 from all four means every number in the READMEs and result summaries comes back from the published per-item records.

## 2. Score your own model on the P3 benchmark

1. Give the prompts in `data/items.jsonl` to your model (90 items × prompts V0 and V1).
2. Write one line per item to `outputs/raw/<model name>/V1.jsonl`: `{"item_id": "P3-C-R-06-01-250b", "output": "<model answer>"}`
3. Score: `python checker/score.py --raw outputs/raw --out my_scores.json`

## 3. Re-run the published model runs (NVIDIA GPU needed)

Install the PyTorch build for your CUDA version first, then `pip install -r run/requirements.txt`. The first run downloads the models from Hugging Face (internet needed).

- **P3**: `python run/run_models.py --model qwen3_8b` (or `qwen3_4b_2507`, `qwen35_2b`), then score as in step 2.3.
- **P4–P6** (Windows; about 1–4 hours on an 8 GB laptop GPU): run the PowerShell script in each folder's `run_package`.

```powershell
cd p4\run_package
powershell -ExecutionPolicy Bypass -File .\run_all_windows.ps1 -Python C:\path\to\python.exe
```

- Add `-Backend mock` to check the order of the stages in a few minutes without any model.
- P5 and P6 need the fine-tuned adapters made by P4 (`-AdapterRoot <adapter folder>`).
- At the end a results zip appears in the same folder. Unzip it and score it with that folder's scorer (the command is in the Usage lines at the top of `pN/checker/score_pN.py`).

Different hardware or library versions can change the models' answer text. Model revisions and generation settings are fixed in each package's `config/`.
