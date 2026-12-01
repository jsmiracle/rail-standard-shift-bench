# Quick start

[한국어](QUICKSTART.ko.md) · [README](README.md)

## 1. Recompute the published numbers (no GPU, under a minute)

You only need Python 3.9 or newer (standard library only). On macOS and Linux the command may be `python3` instead of `python`.

```bash
git clone https://github.com/jsmiracle/rail-standard-shift-bench.git
cd rail-standard-shift-bench
python checker/reproduce.py          # P3, last line: RESULT: REPRODUCED
python p4/checker/reproduce_p4.py    # P4
python p5/checker/reproduce_p5.py    # P5
python p6/checker/reproduce_p6.py    # P6
python p7/checker/reproduce_p7.py    # P7
```

Exit code 0 means that everything the script compares came back from the published per-item records. What is compared differs by script:

- **P3**: every gold verdict and, for each published run, every verdict, count, bootstrap interval and the fixed wording stored in `results/scores_p3.json`.
- **P4**: the unsafe-pass counts by group and the supervised-learning comparison (untrained model against the three seeds) stored in `p4/results/scores_p4.json`.
- **P5, P6, P7**: every summary and reading stored in the score file, and every line with a number in the results summary and in both READMEs of the folder.

Values that need the raw model outputs are not recomputed, because the raw outputs are not published: the step from the text of a model's answer to its compiled limit value, the edition labels in the P5 summary, the split of the equal-reward groups in the P6 summary, and the answers and reasons of the adviser in the P7 summary.

## 2. Score your own model on the P3 benchmark

1. Give the prompts in `data/items.jsonl` to your model (90 items × prompts V0 and V1).
2. Write one line per item to `outputs/raw/<model name>/V1.jsonl`: `{"item_id": "P3-C-R-06-01-250b", "output": "<model answer>"}`
3. Score: `python checker/score.py --raw outputs/raw --out my_scores.json`

## 3. Re-run the published model runs (NVIDIA GPU needed)

Install the PyTorch build for your CUDA version first, then `pip install -r run/requirements.txt`. The first run downloads the models from Hugging Face (internet needed).

- **P3**: `python run/run_models.py --model qwen3_8b` (or `qwen3_4b_2507`, `qwen35_2b`), then score as in step 2.3.
- **P4–P7** (Windows): run the PowerShell script in each folder's `run_package`. Time of the published runs on an 8 GB laptop GPU, model download not included: P4 about 7 to 10 hours, P5 about 40 minutes, P6 about 3 hours 30 minutes, P7 about 4 hours 30 minutes (about 3 hours 50 minutes without its optional last stage).

```powershell
cd p4\run_package
powershell -ExecutionPolicy Bypass -File .\run_all_windows.ps1 -Python C:\path\to\python.exe

cd ..\..\p7\run_package      # P7; -NoP4 leaves out the optional last stage
powershell -ExecutionPolicy Bypass -File .\run_all_windows.ps1 -Python C:\path\to\python.exe -NoP4
```

- Add `-Backend mock` for a rehearsal: it checks the order of the stages in a few minutes without any model.
- P5 and P6 need the fine-tuned adapters made by P4 (`-AdapterRoot <adapter folder>`). P7 uses them only in its optional last stage (`-P4AdapterRoot <adapter folder>`; `-NoP4` leaves that stage out).
- For the rehearsal with `-Backend mock`, P5 and P6 need the adapter folder made by the P4 rehearsal: `-AdapterRoot <repo>\p4\run_package\adapters\mock`.
- At the end a results zip appears in the same folder. Unzip it and score it with that folder's scorer (the command is in the Usage lines at the top of `pN/checker/score_pN.py`; for P7 use the command in `p7/README.md`, which names the gold file).
- The run packages print their closing summary in Russian (`ГОТОВО` means done). They also mention a run guide `README_RU.md`, which is not published, and ask to send the archive to the Mac; both can be ignored.
- P7: three sentences are masked in the published data files (see `p7/README.md`), so a run with them is not byte-identical to the registered run.

Different hardware or library versions can change the models' answer text. Model revisions and generation settings are fixed in each package's `config/`.
