# P6: short reward learning with dynamic sampling

[한국어](README.ko.md) · [Pre-registration (Korean)](PREREGISTRATION_P6.ko.md) · [Amendment 1 (Korean)](AMENDMENT_1.ko.md) · [Results summary (Korean)](results/RESULTS_SUMMARY_ko.md)

> **Status: pilot, run on 2026-11-28 with the package and rules frozen before the first model run.** This is **not** a test of the main hypothesis of the authors' research plan: reward learning is not compared with supervised learning on the same items and amount of training. Read the limits below before quoting a number.
>
> **First attempt, the same day: run failed.** The first attempt with the frozen package stopped in every seed: sampling all 6 answers of a group in one call ran out of GPU memory. By the pre-registered rule it is recorded as *run failed* (실행 실패); no adapter was saved and it is not used for question 2. Amendment 1, frozen before the second attempt, samples the answers 2 at a time and sets the time limit to 90 minutes; items, gold, reward, training settings, evaluation and reading rules are unchanged. Every result below is from the second attempt (details: `AMENDMENT_1.ko.md`, section 1).

## Questions

| No. | Question | Models |
|---|---|---|
| 1 | Learning signal: starting from the supervised adapters of P4, reward learning (reward = the checker's verdict) on training items written like the real amendment notice, updating only on groups whose answers got different rewards (dynamic sampling). How many groups differ, and how many updates happen? | Qwen3-4B-Instruct-2507 with the P4 adapters of seeds 1, 2, 3 |
| 2 | Effect, described without a test: after reward learning, does each seed let fewer violating designs pass than its own supervised adapter, on clauses not used in training (a format test with synthetic values) and on the real-document items of P5? | The same, prompt V2, greedy decoding |

Training: 72 items written like the real notice (제11조: R-11-02, R-11-04, R-11-05; synthetic values under a fictional notice), 432 candidate pairs. A group is 6 answers to one item sampled at temperature 1.0; the reward of an answer is the mean over its 6 candidates of +1 per match, −4 per unsafe pass and −1 per false alarm (−0.25 for an abstention, −1 for an unusable answer). A group whose rewards are all equal makes no update. Pass 1 takes every item, later passes only items whose answers did not all reach the maximum reward; stop at 120 groups, 3 passes or the time limit. Learning rate 5×10⁻⁵, no KL term.

Evaluation: the format test, 24 items of 제7조 and 제9조 (R-07-01, R-09-01; not used in training; 72 violating pairs), and the 54 real-document items of P5 (160 violating pairs); prompt V2, greedy decoding, at most 256 new tokens. Common: 4-bit weights (NF4), one laptop GPU (RTX 4070 Laptop, 8 GB).

## Results

| Question | Result |
|---|---|
| 1. Learning signal | seeds 1/2/3 finished 120 / 120 / 120 groups with 0 / 0 / 0 failures; groups with different rewards (= updates) **20 / 5 / 4**, fewer than the 24 the rule asks for. Pre-registered reading: **학습 신호 부족** for every seed (insufficient learning signal) |
| 1. Why so few groups differed (not pre-registered) | groups whose answers all got the same reward: 100 / 115 / 116 of 120; in the transitional-provision items (RT, the former rule applies) the answers shared one reward below the maximum in 17/42, 49/51, 68/69 groups |
| 2. Format test, 제7조 and 제9조 | unsafe passes, supervised adapter → after reward learning: seed 1 12/72 → 15/72, seed 2 9/72 → 9/72, seed 3 15/72 → 12/72. Pre-registered reading: **뚜렷한 차이 없음** (no clear difference) |
| 2. P5 real documents | seed 1 7/160 → 4/160, seed 2 7/160 → 7/160, seed 3 4/160 → 4/160. Pre-registered reading: **뚜렷한 차이 없음** (no clear difference) |

Cells of question 2 give unsafe passes / design candidates that violate the gold condition. Before = the seed's supervised adapter of P4; after = the adapter that continued it with reward learning. P5 before is the P5 run of the same adapters (same items file, greedy decoding); its per-item records are those published in `../p5/results/scores_p5.json`.

Reading rules fixed in advance. Question 1, per seed: *learning signal* (학습 신호 있음) if the run finished with at least 24 updates (20% of the 120-group limit), *insufficient learning signal* (학습 신호 부족) if it finished with fewer, *run failed* (실행 실패) if it did not finish; changes of the mean reward are not read as an effect. Question 2, per evaluation set (as in P4 and P5): *lower* (낮아짐) if all three seeds have fewer unsafe passes after reward learning than before and no seed's rate of false alarms plus holds rises; *higher* (높아짐) if all three have more; otherwise *no clear difference* (뚜렷한 차이 없음); *no conclusion* if any run holds more than 20% of the items; *no data* (자료 없음) if a seed is missing. No statistical test, no confidence interval.

## Limits

- Not a test of the research plan's main hypothesis: reward learning is not compared with supervised learning on the same items and amount of training, and the model is Qwen3-4B, not Qwen3-8B, the model of the plan.
- The training items have the form of the real notice but synthetic values. Training items and P5 items share the wording of the transitional provision, and the P5 items of 제7조 and 제11조 whose values did not change show the same 2020 text as training items; the clauses whose values really changed (제6조, 제10조) are not in training.
- P5 before comes from the P5 run earlier the same day (same environment, files and adapters).
- A short run: 72 training items, at most 120 groups per seed, 6 answers per group (sampled 2 at a time on the 8 GB GPU, amendment 1); training samples at temperature 1.0, the evaluation is greedy; no KL term.
- Few items: no confidence intervals; question 2 is descriptive.

## Files

| Path | Content |
|---|---|
| `PREREGISTRATION_P6.ko.md` | Questions, items, reward learning, evaluation, reading rules and wording (Korean). Frozen before the first model run (commit `7733cd9` of the authors' private research log) |
| `AMENDMENT_1.ko.md` | Amendment 1 (Korean): what happened in the first attempt and what was changed for the second one. Frozen before the second attempt (commit `63063bc`, also in `run_package/P6_COMMIT.txt`) |
| `data/test_p6_gold.jsonl` | The format-test items: prompt, gold answer, gold limit value and edition, the old and the synthetic value, the candidate design values and their gold verdicts |
| `data/gen_report.json` | Checks and counts of the item generator, and the synthetic values used in training and in the format test |
| `run_package/` | The package run on the laptop: scripts (`scripts/grpo_p6.py` reward learning, `scripts/run_infer.py` evaluation, `scripts/railcheck.py` the checker that computes the reward), config, `data/train_p6.jsonl` (training rows with gold, candidates and gold answers), `data/items_p6_test.jsonl`, `data/items_p5.jsonl` (prompts, no gold) |
| `checker/score_p6.py` | The fixed scorer, adapted to this repository (`../checker/score.py`, `../checker/railcheck.py` instead of the authors' verification engine); P5 before from the published P5 records by default |
| `checker/test_p6.py` | Scenarios: gold verdicts and gold answers, always the new or the old value, separation of training and test clauses, data hashes, every reading of both questions |
| `checker/reproduce_p6.py` | Recomputes every published number from the per-item records and the per-group records of reward learning, and checks the results summary and both READMEs (the split of equal-reward groups into identical and different texts needs the sampled answers; only its sum is checked) |
| `results/scores_p6.json` | Question 1 per seed; per-item records of every evaluation run before and after reward learning (compiled limit value, status, gold and model verdict of every candidate) |
| `results/run_records_p6.json` | Stage status, environment, evaluation runs, and per seed the settings and every group of reward learning (item, rewards and statuses of the answers, update) without the sampled text; fields that could hold personal data removed |
| `results/RESULTS_SUMMARY_ko.md` | The summary written by the summary script (Korean) |

Not included: raw model outputs, the sampled answers of reward learning and the run logs (they contain machine and user names), the item generator (it calls the authors' verification engine), the run guide and the developer tests of the package.

Internal labels in the verbatim pre-registration and amendment: a D-number (for example `D-230`) is a number in the authors' decision log; '짝 비교의 심사위원' (the reviewers of the pairwise comparison) means an internal mock review that the authors used to check drafts, unrelated to the review of any funding agency; `C:\p2`, `C:\p4\adapters`, `C:\p6b` and similar paths are working folders of the laptop.

## Reproduce

```
python p6/checker/reproduce_p6.py              # recompute every number; exit code 0 = all equal
python p6/checker/test_p6.py <empty folder>    # scorer scenarios; prints ALL PASS
```

Both need only Python 3.9+ and this repository (they read the P5 files in `../p5/`).
