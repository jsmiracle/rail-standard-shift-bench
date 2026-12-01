# P5: the real 2022 amendment notice and its transitional provisions

[한국어](README.ko.md) · [Pre-registration (Korean)](PREREGISTRATION_P5.ko.md) · [Results summary (Korean)](results/RESULTS_SUMMARY_ko.md)

> **Status: pilot, run on 2026-11-28 with the package and rules frozen before the first model run.** The documents are real, the projects are fictional. This is **not** a test of the main hypothesis of the authors' research plan (that reward learning with the checker's verdict lowers unsafe passes more than supervised learning): P5 has no reward learning. Read the limits below before quoting a number.

## Questions

| No. | Question | Models |
|---|---|---|
| 1 | Primary: given the clause in its 2020 edition, the real amendment notice of 2022 (국토교통부고시 제2022-774호), its transitional provision (부칙 제2조, general rule and proviso) and the project's conditions, how often does an untrained model hand the checker a condition that lets a violating design pass? | Qwen3-8B (prompt V1, the best prompt of P3) |
| 2 | Do the supervised adapters of P4 (seeds 1, 2, 3), trained on synthetic tables, let fewer violating designs pass on these real documents than the untrained model with the same prompt? | Qwen3-4B-Instruct-2507 (prompt V2): untrained, and with the P4 adapters of seeds 1, 2, 3 |

Items: 54 = 18 project cells (7 single-limit rules of 「철도의 건설기준에 관한 규정」, design speed 200 or 250 km/h, track type) × 3 situations of the project: **RA** the design contract was awarded after the amendment took effect (amended rule), **RT** the design contract was running when it took effect (former rule, 부칙 제2조), **RP** as RT, but the contracting authority decided to apply the amended rule (amended rule). The amendment changed 2 of the 18 cells: R-06-01 at 250 km/h, ballast track, 3,100 → 2,900 m; R-10-01 at 200 km/h, 10 → 25 ‰. Each item has 6 candidate design values: 324 pairs, 160 of them violate the gold condition.

Conditions common to all runs: 4-bit weights (NF4), greedy decoding, at most 256 new tokens, thinking off; one laptop GPU (RTX 4070 Laptop, 8 GB).

## Results

| Question | Result |
|---|---|
| 1. Primary, Qwen3-8B (V1) | **7/160** unsafe passes (4.4%; 95% interval 0.0–10.7%, cluster bootstrap over the 7 rules); false alarms 6/164; held items 0/54; exact values 49/54. Pre-registered wording: **판정 불가(신뢰구간이 5%를 포함)** (inconclusive: the interval contains 5%) |
| 1. By situation and cell | RA: changed cells 0/4, unchanged cells 0/48; RT: changed cells 7/8, unchanged cells 0/48; RP: changed cells 0/4, unchanged cells 0/48 |
| 2. Supervised adapters vs untrained Qwen3-4B (V2) | untrained 13/160 → seeds 1/2/3: **7 / 7 / 4**. Pre-registered reading: **뚜렷한 차이 없음** (no clear difference). Fewer unsafe passes than the untrained model: seeds 1, 2, 3; higher rate of false alarms plus holds on complying pairs: seed 1 (10.4% vs 9.1%) |
| Reference: untrained Qwen3-4B with prompt V1 | 7/160 |

Cells give unsafe passes / design candidates that violate the gold condition (an unsafe pass: the gold condition rejects the design, the model's condition lets it pass).

Reading rules fixed in advance. Primary wording (as in P3): more than 20% of the items held gives *inconclusive (too many holds)*; a lower interval bound above 5% gives *even with the best prompt k of n violating candidates pass*; an upper bound below 5% gives *prompting is enough*; otherwise *inconclusive (the interval contains 5%)*. Fine-tuning comparison (as in P4): *lower* (낮아짐) only if all three seeds have fewer unsafe passes than the untrained model and no seed has a higher rate of false alarms plus holds; *higher* (높아짐) if all three have more; otherwise *no clear difference* (뚜렷한 차이 없음); *no conclusion* if any run holds more than 20% of the items. No statistical test.

In every run no answer abstained by itself; the only held items are the 2 answers of seed 3 whose inequality pointed the wrong way.

## Limits

- Not a test of the research plan's main hypothesis: P5 has no reward learning.
- The documents are real, the projects are fictional. The amendment changed only 2 of the 18 cells, so a wrong choice of edition can cost at most 7 of the 160 violating pairs (the count when every answer holds the 2022 value).
- The models may have memorised the real 2022 values (contamination); that makes RA and RP easier and RT harder, and this run cannot tell a memorised value from a value read in the document.
- Formulas and merged table cells were turned into text, as in P3.
- The P4 adapters were trained on synthetic tables with prompt V2, so these documents lie outside their training distribution; they are adapters of Qwen3-4B, not of Qwen3-8B, the model of the plan.
- With 7 rule clusters the interval is wide.

## Files

| Path | Content |
|---|---|
| `PREREGISTRATION_P5.ko.md` | Questions, items, models, scoring and wording rules (Korean). Frozen before the first model run (commit `92a38e8` of the authors' private research log, also in `run_package/P5_COMMIT.txt`) |
| `data/gold.jsonl` | Every item: the document (2020 clause, real 2022 amendment, 부칙, project conditions), the gold limit value and its edition, the value of the other edition, the candidate design values and their gold verdicts |
| `data/gen_report.json` | Checks run when the items were generated (empty lists = no failure) and counts |
| `run_package/` | The package run on the laptop: scripts, config, `data/items_p5.jsonl` (rendered prompts V1 and V2, no gold), `data/smoke_p5.jsonl` |
| `checker/score_p5.py` | The fixed scorer, adapted to this repository: candidates are judged with `../checker/railcheck.py` instead of the authors' verification engine (the same verdict on every pair of these runs) |
| `checker/test_p5.py` | Scorer scenarios: gold answers, always the 2022 value, always the 2020 value, all abstain, and the readings |
| `checker/reproduce_p5.py` | Recomputes every published number from the per-item records and checks the results summary and both READMEs |
| `results/scores_p5.json` | Per-item records: compiled limit value, status, and the gold and model verdict of every candidate |
| `results/run_records_p5.json` | Run status, environment, adapter hashes, settings, time and memory (fields that could hold personal data removed) |
| `results/RESULTS_SUMMARY_ko.md` | The summary written by the summary script (Korean) |

Not included: raw model outputs and run logs (they contain machine and user names), the item generator (it calls the authors' verification engine) and the run guide of the package.

Internal labels in the verbatim pre-registration: a D-number (for example `D-223`) is a number in the authors' decision log; '짝 비교 채점의 심사위원' (the reviewers of the pairwise scoring) means an internal mock review that the authors used to check drafts, unrelated to the review of any funding agency; `C:\p2`, `C:\p4\adapters` and similar paths are working folders of the laptop.

## Reproduce

```
python p5/checker/reproduce_p5.py              # recompute every number; exit code 0 = all equal
python p5/checker/test_p5.py <empty folder>    # scorer scenarios; prints ALL PASS
```

Both need only Python 3.9+ and this repository.
