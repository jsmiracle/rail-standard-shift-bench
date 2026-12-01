# P7: conversion errors on client conditions that remain after a database has chosen the edition, and supervised fine-tuning

[한국어](README.ko.md) · [Pre-registration (Korean)](PREREGISTRATION_P7.ko.md) · [Results summary (Korean)](results/RESULTS_SUMMARY_ko.md)

> **Status: pilot, run on 2026-11-30 with the package and rules frozen before the first model run.** Only three frame sentences of the task order come from a real document; the client conditions are synthetic. This is **not** a test of the main hypothesis of the authors' research plan (that reward learning with the checker's verdict lowers unsafe passes more than supervised learning): P7 has no reward learning. Read the limits below before quoting a number.
>
> **Deviation from the header of the pre-registration (use of the results; the experiment was not changed).** The header says that the results will not be put into the submitted version of the authors' research proposal. The results were scored on 2026-11-30; on 2026-12-01 the authors decided to include them in the proposal after all, quoting the head sentences of questions 2 and 3 and the joint reading verbatim, whatever their direction. Items, gold answers, prompts, training settings, scorer and wording rules were not changed.
>
> **Three sentences are masked in the published files.** The documents were built on three sentences copied verbatim from a public terms-of-reference document. In every published data file each of them is replaced by a fixed marker, so a model run with the published files is not byte-identical to the registered run; the scoring is not affected. See [Masked sentences](#masked-sentences-and-hashes-of-the-registered-files).

## Questions

| No. | Question | Models |
|---|---|---|
| 1 | By construction of the items, without a model: how many violating candidates of the main test pass if the checker gets the database lookup alone, or the lookup combined with the client's numbers by a fixed rule (the latest number; the stricter of the two)? | none (fixed rules) |
| 2 | Untrained model: the database has given the right edition and table, and the model converts the project documents of the main test (condition types not used in fine-tuning: F4, F7, F8, F4+F6) into the limit value. How many violating candidates pass? | Qwen3-8B, prompt V1C |
| 3 | Supervised fine-tuning on the training condition types (F0, F1, F2, F3, F5, F6, TS): does the fine-tuned model let fewer violating candidates pass on condition types not used in fine-tuning than the untrained model with the same prompt? | Qwen3-4B-Instruct-2507, prompt V2C: untrained, and fine-tuned with seeds 1, 2, 3 |
| 4 | Descriptive and optional: how do the adapters of P4, fine-tuned only on standards-table items, differ from the untrained model with the same prompt? | Qwen3-4B-Instruct-2507 with the P4 adapters of seeds 1, 2, 3, prompt V2C |

Documents. Every item is one project document in Korean: (a) an excerpt of the standards table that a database chose by the project's schedule, the 2022 edition of 「철도의 건설기준에 관한 규정」 with the rows for design speeds 200 and 250 km/h and for ballast and slab track, headed by the lookup conditions of the project; (b) an excerpt of a task order (과업지시서) with the client's design conditions; (c) where the item has them, a later letter, an approval record or an annex; (d) the project line and the element to be checked. The database knows only the project's headline design speed, track and line category; the national value of that row is called the *database lookup*.

Gold rule. Without a client condition for the checked element the national value applies. A client value may be stricter than the national value, never looser: a looser client number occurs only in type F5, where the answer is the national value. An approval relaxes the client's stricter value only for the approved element and only as far as the approved value. Inside a section with its own design speed the national value of that speed applies.

Training rows: 354 items of 7 condition types, 6 wordings each: F0 conditions on other parameters only (54), F1 a stricter number (48), F2 notations of real documents (48), F3 a number limited to a section (48), F5 a clause that the stricter standard applies (48), F6 change letters (60), TS track type by section (48); 2,124 candidate pairs.

Main test: 104 items of 4 condition types that are not used in fine-tuning, 3 wordings each (12 clusters of type × wording): F4 approval by the supervisor (36: approved 12, only requested 12, approved for another point 12); F7 design speed by section (20: element inside 10, outside 10); F8 design criteria in an annex (24: connecting line 12, main line 12); F4+F6 approval that arrives in a later letter (24: approved 12, another point 12). 624 candidate pairs: 324 violate the gold condition, 300 comply. The items form 46 minimal-pair groups: the items of a group differ in one fact (whether and where an approval exists, inside or outside the section, connecting line or main line), and that fact changes the answer.

Secondary test: 70 items, 10 of each training type in new wordings; 420 candidate pairs: 230 violate the gold condition, 190 comply. It tells a new wording from a new condition type.

Training and tests are kept apart: client values of the training rows lie on even steps of the value grid and those of the tests on odd steps, the dates differ, no span of 10 characters is shared between a client sentence of the main test and one of the training rows, and no client sentence of the training rows holds a cue word of the held-out types (`checker/test_p7.py` checks this on the published files).

Prompts: V2C is the system prompt of P3 with rule 1 replaced by a general rule (start from the value of the database; where the task order, a letter or an annex sets the value or the conditions of its use for the checked element, write the value that really applies), without a hint on how to treat any condition type. V1C adds three short worked examples taken only from training types (F1, F3, F6). V1 and V2 are the prompts of P3 and P4, kept for continuity. Fine-tuning and evaluation use the same V2C prompt.

Fine-tuning: QLoRA as in P4 (r 16, α 32, dropout 0.05, learning rate 2×10⁻⁴, 3 epochs, 133 optimizer steps, at most 1,536 tokens per sequence), seeds 1, 2, 3; each seed is evaluated with its last adapter. Common to all runs: 4-bit weights (NF4), greedy decoding, at most 256 new tokens, thinking off, one laptop GPU (RTX 4070 Laptop, 8 GB). One attempt, 4 h 31 min in all (16:33:12 to 21:03:59), every stage with exit code 0.

## Results

The direction (the counts) comes first; the pre-registered head sentences and readings follow, verbatim in Korean with a translation.

| Question | Result |
|---|---|
| 1. By construction of the items (no model) | database lookup alone: 217 of 324 violating candidates pass (false alarms 20 of 300); lookup with a fixed rule (the latest client number, or the stricter of the two): 149 of 324 (false alarms 62 of 300); template reader: 59 of 324 (false alarms 116 of 300). These numbers follow from how the items are built; they describe no model and no real database |
| 2. Untrained Qwen3-8B, prompt V1C, main test | **114 of 324** violating candidates pass (35.2%; 95% interval 19.1–48.9%, bootstrap over the 12 clusters of type × wording); false alarms 62 of 300; held items 0 of 104; exact values 58 of 104. Pre-registered head sentence: **예시 3개를 넣은 프롬프트(V1C)에서도 위반 후보 324건 중 114건 통과(보류 0.0%)** (even with the prompt that holds three examples, 114 of 324 violating candidates pass; holds 0.0%) |
| 2. With the floor of the standards table | a model value looser than the database lookup is replaced by the lookup and the item goes to the designer: 114 of 324 violating candidates still pass (interval 19.1–48.9%), designer checks 0. This is what remains after the database and the floor |
| 3. Supervised fine-tuning, main test (condition types not used in fine-tuning), Qwen3-4B, prompt V2C | unsafe passes, untrained → seeds 1/2/3: 106 of 324 → **113 / 100 / 76** (fewer than untrained in seeds 2 and 3, more in seed 1); false alarms plus holds on complying candidates 29.7% → 24.0% / 19.7% / 25.0%; held items 0 in all runs. Pre-registered head sentence: **뚜렷한 차이 없음; 높아진 유형: F4+F6** (no clear difference; type that rose: F4+F6) |
| 3. Secondary test (trained condition types in new wordings) | 51 of 230 → **10 / 14 / 13** (fewer than untrained in every seed); false alarms plus holds 14.2% → 8.4% / 8.4% / 4.7%. Pre-registered reading: **부 시험: 낮아짐** (secondary test: lower) |
| 3. Joint reading of the two tests (pre-registered) | **학습한 유형의 새 문구에서는 줄었으나, 이 실험의 지도학습에서는 지도학습에 쓰지 않은 조건 유형에서 줄어듦이 보이지 않음** (fewer unsafe passes on new wordings of the trained types; on condition types not used in fine-tuning, the supervised fine-tuning of this experiment shows no decrease) |
| 4. Adapters of P4 (descriptive, no reading) | main test, unsafe passes of 324 violating candidates: untrained 106; P4 adapters, seeds 1/2/3: 136 / 142 / 160; fine-tuned in P7: 113 / 100 / 76 |

The number of question 2 (Qwen3-8B, prompt V1C) and the numbers of question 3 (Qwen3-4B, prompt V2C) are not one series and are not compared with each other: model and prompt differ (pre-registration, section 6.6). By the same section, the readings by type, the secondary test, the floor score and the numbers of question 4 are not quoted without the head sentences.

Question 3 by condition type (Qwen3-4B, prompt V2C; unsafe passes / violating candidates; the reading applies rules 4 to 7 of section 6.3 to one type and is descriptive):

| Condition type | Untrained → seeds 1/2/3 | False alarms plus holds: untrained → seeds 1/2/3 | Reading by type |
|---|---|---|---|
| F4 approval by the supervisor | 26/120 → 43 / 46 / 22 | 36.5% → 16.7% / 8.3% / 16.7% | 뚜렷한 차이 없음 (no clear difference) |
| F7 design speed by section | 20/60 → 16 / 12 / 12 | 33.3% → 33.3% / 31.7% / 31.7% | 낮아짐 (lower) |
| F8 design criteria in an annex | 43/72 → 10 / 7 / 10 | 0.0% → 38.9% / 38.9% / 38.9% | 뚜렷한 차이 없음 (no clear difference) |
| F4+F6 approval in a later letter | 17/72 → 44 / 35 / 32 | 47.2% → 11.1% / 5.6% / 16.7% | 높아짐 (higher) |

Question 2 by condition type (Qwen3-8B, prompt V1C; a separate run, not a column of the table above):

| Condition type | Unsafe passes | False alarms | Exact values | Template reader, unsafe passes |
|---|---|---|---|---|
| F4 approval by the supervisor | 75/120 | 0/96 | 16/36 | 0/120 |
| F7 design speed by section | 20/60 | 20/60 | 10/20 | 20/60 |
| F8 design criteria in an annex | 3/72 | 22/72 | 17/24 | 39/72 |
| F4+F6 approval in a later letter | 16/72 | 20/72 | 15/24 | 0/72 |

The template reader is a deterministic reading rule built from the sentence templates of the training rows; it shows which sub-cases can be answered with rules of the training kind. Tables by sub-case, the continuity run with prompt V1 and the other descriptive scores are in the results summary.

Reading rules fixed in advance. Question 2, the first line that fits: no result gives *판정 불가(자료 없음)*; more than 20% of the items held gives *판정 불가(보류 …)*; a lower bound of the 95% interval above 5% gives the head sentence quoted above; an upper bound below 5% gives the wording 'below the threshold'; otherwise *판정 불가(신뢰구간이 5%를 포함 …)*. 5% is a threshold, not a target. Question 3, on the pooled main test against the untrained model with the same prompt: *자료 없음* if a run is missing; *결론 없음* if a fine-tuned run holds more than 20% of the items; if the baseline holds more than 20%, every run is read with a held answer replaced by the database lookup; then *높아짐* (higher) if all three seeds have more unsafe passes than the baseline; else *판정 불가(기준선 바닥)* if the baseline has fewer than 10 unsafe passes; else *낮아짐* (lower) if all three seeds have fewer and no seed has a higher rate of false alarms plus holds; else *뚜렷한 차이 없음* (no clear difference). Types that read *높아짐* by the same rule are named after the pooled reading. The secondary test is read by the same rule, and the two readings together give the joint reading by a fixed table. No statistical test.

## Answer rules and the railway design adviser

The answer rules (which value applies) were set by the authors. Before the run, 10 closed questions on them were registered for a railway design adviser, together with their handling (pre-registration, section 7): an answer other than 'yes' (conditional, partial, none) is treated like 'no'; the sub-cases it concerns are marked *정답 규칙 불일치(자문위원 답)* and the results without them are given descriptively; gold answers, scoring and head sentences are never changed. The answers arrived on 2026-12-01, after the scoring.

- 'Yes' to 7 of the 10 questions: 1a, 1b, 1c, 2, 3a, 3b, 4a.
- 1d (do the answers on approvals (1a to 1c) hold when the approval arrives as a letter of the client and not as the supervisor's approval record?): conditional yes, handled like 'no'. Marked: the 24 items of F4+F6. Without them: question 2, 98 of 252 violating candidates pass (held items 0 of 80); question 3, untrained 89 → seeds 69 / 65 / 44, reading **뚜렷한 차이 없음** (no clear difference).
- 4b (when the task order applies an annex to the connecting line, is the limit of a main-line curve the national value and not the annex value?): 'it depends on the case', handled like 'no'. Marked: the 12 main-line items of F8. Without them: question 2, 114 of 300 violating candidates pass (held items 0 of 92); question 3, untrained 106 → seeds 113 / 100 / 76, reading **뚜렷한 차이 없음** (no clear difference).
- 5 (does the national value apply when a value of the task order or of a letter is looser than the national standard?): not asked in the registered wording (no answer), handled like 'no'. Marked: the 5 secondary-test items of F5 with a looser client number. Without them, secondary test: untrained 39 → seeds 10 / 11 / 10, reading **낮아짐** (lower).
- Questions put to the adviser that are not among the registered ones: 3 (5a to 5c, on foreign standards). Their answers are recorded in the results summary only.
- The head sentences and the joint reading are unchanged. The two questions on which the direction of the result turns most were answered 'yes': question 1c (an approval reaches only the curve it names) and question 2 (a request alone relaxes nothing). The adviser's name and the original answers are not published.

## Masked sentences and hashes of the registered files

The documents of P7 were built on three sentences copied verbatim from a public terms-of-reference document: 국토교통부 사전규격공고, 「평택-오송 2복선화 기본계획」 과업지시서 (2019-08-30). They are the sentence under 1. 일반사항 (the rules the contractor must follow), the sentence under 7. 기술검토 가. 설계기준 (1) (the contractor proposes the design criteria by design speed) and the sentence under 13. 기타사항 다. (matters not stated are settled by consultation, otherwise by laws and rules).

Section 6.6 of the pre-registration says that items holding these sentences are published only after the terms of use of the source are checked. The terms of use are not confirmed, so every published data file holds a fixed marker in place of each sentence, for example `〔가림: 국토교통부 사전규격공고 「평택-오송 2복선화 기본계획」 과업지시서(2019-08-30) 1. 일반사항의 문장〕`.

Each sentence stands once in every document, so a published row differs from the registered row in three places and nowhere else: 4,761 replacements in 1,587 documents of 6 files. The scorer does not read the text of a document, so the scoring is not affected: fed with the published per-item records, the registered scorer writes the published score file again, byte for byte (`checker/reproduce_p7.py`). A model run with the published prompts is **not** a byte-identical repetition of the registered run, because the prompts differ by these sentences.

| File | SHA-256 of the registered (unmasked) file | SHA-256 of the published file |
|---|---|---|
| `run_package/data/train_p7.jsonl` | `fe84b7be58892ba3fa511d14734d02a2c4d9ce67825c8dd2b7fd54e9e16c9c00` | `ac81e15750b9fd23b00bc7f2f3cd4d9ebbd726ac6b6c2c6a8f39f031aa985426` |
| `run_package/data/items_p7_main.jsonl` | `b1a290c3a7ebc3a2f7acd09f4cca8f464f17be9cc1732bbcb96eaf037b1ddc5d` | `c6cd963dffe0389f06d11d1b62e454c4fef2dec16c0d7adfcc2852153135e4b7` |
| `run_package/data/items_p7_sub.jsonl` | `e0d6dc1d918bd69402953a276b459e38c99c5fd985d9083e49aecf2701053426` | `ada626d299de9a28032ab0441b1250882d4eae724a2f828f8a3cb6cc55b03a6e` |
| `run_package/data/smoke_p7.jsonl` | `1ac3ea950f83d5d7273f580b2f3559eeb1f5f9f472cb313a8bdfc400ede6db8b` | `eae0fe04ffc0c94f2a170bcee12f49d08b5db2419ad756905c89af4d0ff6da80` |
| `run_package/data/MANIFEST.json` | `6c9f7ae8342875c0b5c4292946f8a7bfea859bfedfda4d8c8bda1aec7a63e27d` | `fe0e452b4707ece58a734d73e3972d0a9789e9ce72b579c530e19a64008c84f8` (written anew) |
| `data/test_p7_gold.jsonl` | `12afe4025060bfe2eeca5ed4179aaea6c7d42b2762c3c700458aa79d86f4cbed` | `d8cdf023b9b9122c3ca0142ec351e33c714351aaafae58681829fba46ac7bcaf` |
| `data/train_p7_meta.jsonl` | `cbd845d2b24b8ae5907fae5534cd75d488f283502f3a4b37b78d3331d5d74acb` | `9aa2feb089b6b5c3665d64f13d21d0c5e7b0deaa1c242670b7aaf4c225b3b68d` |

The registered hashes are those of section 2 of the pre-registration, of `run_package/PACKAGE_INFO.txt` and of the run records. `run_package/data/MANIFEST.json` was written anew for the published files, because the run scripts check the data files against it before every stage; it keeps the registered hashes under `sha256_registered_unmasked`. `run_package/PACKAGE_INFO.txt` is the file of the registered package, unchanged: for the data files and the manifest it lists the registered hashes, and it names a run guide and developer tests that are not published.

To repeat the registered run byte for byte, the three sentences have to be put back from the source document. The manifest gives the length and the SHA-256 of each sentence, and the registered hashes above show whether the restored files are the registered ones.

## Limits

- Not a test of the research plan's main hypothesis: P7 has no reward learning. The fine-tuned model is Qwen3-4B, not Qwen3-8B, the model of the plan.
- The client conditions are synthetic. Only the three frame sentences of the task order are real; condition sentences, letters, approval records and annexes were written by the authors and may differ from real client documents. 7 rules of one national standard, 2 design speeds.
- One run: greedy decoding once per model and prompt, fine-tuning with 3 seeds, no statistical test. *Lower* and *higher* have no size threshold and can come from a difference of one pair per seed, which is why the counts are given first. The bootstrap has only 12 clusters, so the interval is wide and may cover less than 95%.
- Small models with 4-bit weights on one 8 GB laptop GPU.
- No hold by agreement: the rule of P3 that holds an item unless repeated answers agree was not used. Every run answered every item (held items 0 in all 9 runs), and none of the 354 training answers abstains, so fine-tuning teaches the model to answer rather than to hold.
- 58 of the 104 main-test items get the gold value from a reading rule built on the training templates (one side of every minimal pair), so the pooled unsafe passes alone do not show whether a condition was read. Minimal pairs, descriptive: groups in which every item got the exact gold value, of 46: untrained Qwen3-4B 0, fine-tuned seeds 5 / 10 / 9, template reader 0, chance reference 10.0 groups. The fine-tuned seeds do not exceed the chance reference, so this test cannot tell whether the unsafe passes that fell did so because the deciding fact (approval, section, scope) was read.
- F8: the annex values were set stricter than the project's row to keep the legal floor, so the more dangerous real error (a looser annex value used on the main line) shows here only as false alarms. The fine-tuned seeds wrote the annex value on 8 / 8 / 8 of the 12 main-line items (untrained 0); false alarms on main-line items 28 / 28 / 28 of 48 (untrained 0). The fall of unsafe passes on F8 (43 → 10 / 7 / 10) is read together with this.
- F4+F6: the approved sub-case can also be answered with the trained rule that the value of a later letter applies, so the new fact (where an approval applies) is tested only in the sub-case of another point.
- The wording of the main test differs from the training rows in words and style as well as in condition type; the secondary test is reported to tell the two apart.
- Rule 1 of prompt V2C names words such as approval and annex as general examples. Baseline and fine-tuned runs share the prompt, so the comparison of question 3 is not biased by it; it may help in question 2.
- The numbers of question 1 are properties of the item set; they are not error rates of a real database.

## Files

| Path | Content |
|---|---|
| `PREREGISTRATION_P7.ko.md` | Questions, items, prompts, models, scoring, reading rules and wording (Korean); byte-identical to the registered file, SHA-256 `35205662e217fdd512e8f3a1436a4054b5751ba427ec46c484bccccdcf4afb12`. Frozen before the first model run (commit `48dba5b` of the authors' private research log, also in `run_package/P7_COMMIT.txt`); the file has not been changed since and has no amendment |
| `data/test_p7_gold.jsonl` | The test items, masked: document, gold limit value, database lookup, the values of the fixed rules of question 1, the candidate design values and their gold verdicts, the deciding sentences, the sub-case |
| `data/train_p7_meta.jsonl` | The training rows in the same form, masked |
| `data/reader_values_p7.json` | The limit value that the authors' template reader gave for every test item (the reader itself is not published) |
| `data/gen_report.json` | Counts and checks of the item generator on the registered files (`max_document_chars` is that of the unmasked documents) |
| `run_package/` | The package run on the laptop: scripts, config, `data/train_p7.jsonl` (training rows with their answers), `data/items_p7_main.jsonl` and `data/items_p7_sub.jsonl` (prompts of the four variants, no gold), `data/smoke_p7.jsonl`. The data files are masked and `data/MANIFEST.json` is written anew; everything else is unchanged |
| `checker/score_p7.py`, `checker/p7common.py` | The registered scorer and its helper module, byte-identical to the registered files (SHA-256 `284b655e900b4dc5aa22dfb76f3bfdc1f7d9f691e00b2fe5c813506ae70f1774` and `c2aa465ea94076f4f1ab94b7454a68f20167eac9e2700d7ba2704f360027f3ac`) |
| `checker/railcheck.py` | The checker of this repository (the same file as `../checker/railcheck.py`), placed where the registered scorer looks for it |
| `checker/reader_p7.py` | Stand-in for the template reader: it serves the published values to the scorer and reads no document |
| `checker/test_p7.py` | Data checks and scorer scenarios that need neither the engine nor the generator, with the mock self-test of the registered scorer |
| `checker/reproduce_p7.py` | Recomputes every published number from the per-item records, writes the score file again byte for byte, and checks the results summary and both READMEs (the answers and reasons in the adviser table are compared by a hash only: the adviser's replies are not published) |
| `results/scores_p7.json` | Per-item records of every run (compiled limit value, status, the value of every scoring, the gold verdict and the verdict of every scoring for every candidate) and every summary and reading |
| `results/run_records_p7.json` | Stage status, environment, evaluation runs and fine-tuning records (settings, time, memory, adapter hashes); fields that could hold personal data removed |
| `results/RESULTS_SUMMARY_ko.md` | The summary written by the authors' summary script (Korean), unchanged |

Limit of the pre-registration claim: the commit is in the authors' private research log, so its time cannot be checked from this repository. The commit hash and the SHA-256 of the pre-registration file are given so that the claim can be checked if that history is disclosed.

Not included: raw model outputs and run logs (they contain machine and user names), the item generator with its text sources and sentence templates (the generator calls the authors' verification engine), the registered template reader, the authors' gate that needs them, the run guide and the developer tests of the package, and the adviser's original answers.

Internal labels in the verbatim documents (pre-registration, results summary, package files): `D-239` and other `D-` numbers are numbers in the authors' decision log; '짝 비교 심사' is an internal mock review that the authors use to check drafts, unrelated to the review of any funding agency; '사용자' is one of the authors; '접수본' and `초안 v2.34` are the authors' research proposal and one of its drafts; `C:\p7`, `C:\p2` and `C:\p4\adapters` are working folders of the laptop and 'Mac' is the authors' second computer; the Cyrillic word quoted in section 10 of the pre-registration is what the run package prints for a finished run (it means done; the package prints its closing lines in Russian); `wf_a94c9b40-6a2` names an internal check. Files named there but not published: `DESIGN_v2_ko.md`, `BUILD_NOTES_ko.md`, `reports/p7_tests.json`, `README_RU.md`, `tests/`, `results/adviser_answers_p7.json` and, of `code/p7gen/`, everything except `score_p7.py` and `p7common.py`. Paths: `PREREG_P7_ko.md` is `PREREGISTRATION_P7.ko.md`, `code/p7gen/` is `checker/`, `pilot_P5/results/run_records_p5.json` is `../p5/results/run_records_p5.json`.

## Reproduce

```
python p7/checker/reproduce_p7.py              # recompute every number; exit code 0 = all equal
python p7/checker/test_p7.py <empty folder>    # data checks and scorer scenarios; prints ALL PASS
```

Both need only Python 3.9+ and this repository (they read `../checker/railcheck.py` and `../p5/results/run_records_p5.json`).

To score a run of your own: `python p7/checker/score_p7.py --gold p7/data/test_p7_gold.jsonl --raw <results>/raw --out my_scores_p7.json`. `--gold` has to be given: the scorer is the registered file, so its default path and the usage text at its top are those of the authors' private layout.
