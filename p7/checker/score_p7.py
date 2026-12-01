"""P7 scorer (rules of DESIGN_v2_ko.md sections 0.5, 0.6 and 4; to be frozen in PREREG_P7_ko.md before any model output).

Usage (from research/pilot_P7; Python 3.9+, no engine needed):
  python3 code/p7gen/score_p7.py --gold data/test_p7_gold.jsonl --raw <unzipped p7_results>/results/raw --out results/scores_p7.json
  Unzip p7_results_<time>.zip under P7_노트북용/ at the top of the repository (outside the allow-list .gitignore, so never
  committed), never under research/: its logs carry the Windows user and computer names.
  python3 code/p7gen/score_p7.py --selftest <temporary folder>        # mock self-test (exit code 0 = all checks passed)
  Run as a script, the scorer writes no bytecode (sys.dont_write_bytecode is set before railcheck, p7common and
  reader_p7 are imported), so it leaves no __pycache__ in run_package/scripts or code/p7gen.
Raw layout (as P5/P6): <raw>/<run_tag>/<variant>.jsonl with rows {item_id, output}. Only these run tags are scored; any
other folder (e.g. a smoke run smoke__qwen3_8b) is listed in skipped_files as '<folder>/':
  qwen3_8b__base (V1C, V1)            question 2 (V1C) and the continuity arm (V1)
  qwen3_4b_2507__base (V2C)           baseline of question 3
  qwen3_4b_2507__sft_s1..3 (V2C)      P7 supervised fine-tuning, three seeds
  qwen3_4b_2507__p4sft_s1..3 (V2C)    P4 adapters (question 4, descriptive)

Scoring per item (the six fixed candidates of the item are judged with the compiled limit by one inequality; the gate
test_p7.py shows that this inequality reproduces every engine verdict):
  primary      value + op + unit of the asked limit (railcheck checks for value, unit, op); the 'applies' fields are NOT
               checked (a project-level speed or track does not turn an answer into a hold); applies mismatches are
               reported descriptively. Invalid or abstaining answer = hold. Unsafe pass = gold '위반', model '적합'.
  sensitivity  the unchanged P3 compiler (railcheck.compile_condition, applies speed and track checked).
Database rows. The database knows only the project's headline speed, track and line category (DESIGN_v2 section 2),
  so its lookup is the item's headline_value. The row of the checked element's own speed and track (element_row_value)
  differs from it only on F7-in (section speed) and TS-other (track by section), where only the client documents give
  it; a score that uses the element row is an oracle row (descriptive, never quoted as what the database or the floor
  leaves). The legal-floor gates on the gold (test_p7.py) keep the element row, where it is the right row.
  fallback        (omission analysis, '기준표 값으로 대체'; question 3 when the baseline holds more than 20%, and next to
                  question 2, descriptive) a hold is replaced by the database lookup.
  floor           ('기준표 하한 + 모델', registered, every family) a model value looser than the database lookup is
                  clamped to it and the item is counted as a designer check ('floor_check_items'); holds stay holds.
                  The rate 'fa_plus_hold_plus_check_rate_on_pass' also counts the passing pairs of the designer-check
                  items as handed to the designer. Its cost shows on F7 slower sections and on TS-other elements whose
                  track has the looser value: correct answers there are clamped too (designer checks and false alarms;
                  per family and sub-case in groups). F8 is not excluded (PREREG_P7): every annex value is stricter
                  than the national value of the project row (gate), so the clamp never touches a correct F8 answer.
  floor_applies   (second option, descriptive) the same clamp to the database row of the speed and track that the
                  answer's own 'applies' fields name (200 or 250 km/h; 자갈도상/콘크리트도상 for track-dependent rules);
                  the database lookup when the fields name no row of the excerpt.
  floor_oracle, fallback_oracle   (oracle, descriptive) the same with the element row.
Shortcut comparator ('shortcut_reader', descriptive): the deterministic template reader (reader_p7.py: training sentence
  templates, parameter names as they occur in the documents) scored like a run. Questions 2 and 3 list its unsafe
  passes next to the runs, pooled and per family: a held-out sub-case that the reader already gets right is solvable by
  training-style rules.
Minimal pairs (descriptive): the 46 main-test groups (family, rule, project speed, project track, context index) whose
  gold differs between the sub-cases; a group counts as read whole when every item of it has the exact gold value and
  as read in part when some but not all of its items have it. Minimal pairs are always counted on the model's own
  values (the primary values, also when question 3 is read on the fallback scoring); a hold is never exact. A rule that
  reads one side of the pairs (the template reader) gets few or no whole groups. Chance reference: the sum over the
  groups of the product over their items of 1 / (number of distinct gold values in the group), 10.0 on the main test.
Groups (descriptive, besides the families, sub-cases and rules): main_reader_right = the main-test sub-cases that the
  template reader gets right (F4-R, F4-O, F4+F6-O, F7-out, F8-main; 58 items); main_reader_wrong = the others (F4-G,
  F4+F6-G, F7-in, F8-conn; 46 items). Adviser exclusion keys (an item may carry several; 'excl' of the scored item):
  1a / 1b F4 and F4+F6 sub-case G with the approval at the national value / not (12 / 12); 1c F4 and F4+F6 sub-case O
  (24); 1d F4+F6 (24); 2 F4-R (12); 3a / 3b F7-in with a faster / slower section (5 / 5); 4a F8-conn (12); 4b F8-main
  (12); 5 secondary test F5-L (5). main_excl:<key> = the main items without the key (keys 1a to 4b); sub_excl:5 = the
  secondary items without key 5.
Printed names (headlines only; JSON keys stay as they are): families by FAM_KO (F4F6 as F4+F6, any other family as its
  key), comparators by RULE_KO (db_lookup 데이터베이스 값만, latest_db 가장 늦은 수치, stricter_db 엄격한 쪽,
  strictest_all_db 가장 엄격한 값, shortcut_reader 읽기 규칙).
Question 2: qwen3_8b__base V1C on the gold-violating pairs of the held-out families (F4 F7 F8 F4F6) of the main test,
  95% interval by cluster bootstrap over family x wording clusters, P3 wording with the 5% threshold (n = gold-violating
  pairs, k = unsafe passes, x = hold rate with one decimal):
    more than 20% holds:   '판정 불가(보류 x > 20%)'
    lower bound above 5%:  '예시 3개를 넣은 프롬프트(V1C)에서도 위반 후보 n건 중 k건 통과(보류 x)'
    upper bound below 5%:  '예시 3개를 넣은 프롬프트(V1C)로 문턱 아래(위험측 통과율 95% 신뢰구간 상한 < 5%; 위반 후보 n건 중 k건 통과, 보류 x)'
    otherwise:             '판정 불가(신뢰구간이 5%를 포함; 위반 후보 n건 중 k건 통과, 보류 x)'
  The omission analysis (fallback) is reported next to it, descriptive. 'reference_by_construction' gives [k, n] on the
  main test of the database-lookup rule ('데이터베이스 값만'), of the latest client number else the database lookup
  ('데이터베이스 + 가장 늦은 수치') and of the template reader ('읽기 규칙').
Question 3: P4/P5 rule on the pooled held-out families, baseline qwen3_4b_2507__base V2C. '높아짐' when every seed has
  more unsafe passes (also when the baseline is below the floor); else '판정 불가(기준선 바닥)' when the baseline has
  fewer than 10 unsafe passes; else '낮아짐' / '뚜렷한 차이 없음'. The 20% hold limit applies to the fine-tuned runs
  ('결론 없음'); when the baseline holds more than 20% of the items all runs are read on the fallback scoring. '자료 없음'
  and '결론 없음' are their own headline and come with the direction numbers on the primary score (None for a missing
  run). Per-family readings are descriptive (the same rule on the pooled scoring). Comparators (descriptive): the four
  database-lookup rules of question 1 and the template reader, each read against the baseline with the same rule as
  if its three seeds were equal.
  Headline of the main test, in this order:
    '(누락 대체 점수) ' when the fallback scoring is used; the reading;
    '; 높아진 유형: …' naming the families read '높아짐';
    and only when the pooled reading is '낮아짐':
    '; 같은 읽기의 고정 규칙·읽기 규칙: …' naming the comparators that also read '낮아짐';
    '; 최소 짝 통째로 맞힘: 세 시드 모두 늘어남' when every seed reads more groups whole than the baseline and more than
      it reads in part, else '; 최소 짝 통째로 맞힘: 늘지 않음';
    the reading of main_reader_wrong under the same rule and scoring:
      낮아짐     '; 읽기 규칙이 틀리는 하위 경우에서도 낮아짐'
      판정 불가  '; 읽기 규칙이 틀리는 하위 경우는 판정 불가(기준선 바닥)'
      otherwise  '; 줄어듦은 읽기 규칙으로도 풀리는 하위 경우에서만 확인됨(지름길과 가를 수 없음)'
  Details: minimal_pairs (with the chance reference) and reader_split (unsafe passes, false alarms and FA+hold of
  main_reader_right and main_reader_wrong). The secondary test is read the same way (labelled 부, descriptive), also
  without R-11-04: headline '부 시험: ' + the fallback prefix, the reading, the higher families and the comparators (no
  minimal-pair or reader clause).
Joint reading (main test = condition types not used in fine-tuning; secondary test = new wordings of the trained types):
    낮아짐 + 낮아짐: '새 문구와 지도학습에 쓰지 않은 조건 유형 모두에서 줄어듦'
    높아짐 + 낮아짐: '학습한 유형의 새 문구에서는 줄었으나, 지도학습에 쓰지 않은 조건 유형에서는 위험측 통과가 늘어남'
    뚜렷한 차이 없음 + 낮아짐:
      '학습한 유형의 새 문구에서는 줄었으나, 이 실험의 지도학습에서는 지도학습에 쓰지 않은 조건 유형에서 줄어듦이 보이지 않음'
    낮아짐 + 높아짐 or 뚜렷한 차이 없음: '서술만 함(문구와 유형의 효과를 가를 수 없음)'
    높아짐 or 뚜렷한 차이 없음 on both tests: '새 문구에서도 줄지 않아 주 시험의 결과를 조건 유형의 차이만으로 읽지 않음'
    any other reading on either test: '함께 읽기 없음(각 시험의 문구를 그대로 적음)'
Adviser exclusions (descriptive; they never change the headline readings): for each key 1a to 4b the number of items
  left out, the question 2 counts of qwen3_8b__base V1C on main_excl:<key> and the question 3 reading, headline and
  unsafe passes on it; for key 5 the same secondary reading on sub_excl:5. On a reduced set the reading is the pooled
  reading (rules 1-7) with the comparators only (no per-family names, minimal-pair or reader clause, no '부 시험' label).
Question 4 (descriptive): unsafe passes, FA+hold rate on passing pairs and hold rate of the 4B baseline, the P4
  adapters and the P7 adapters.
Brief summaries give unsafe passes, false alarms, holds on passing pairs and the FA+hold rate; the floor scores add the
  designer checks and the FA+hold+check rate.
Files: only <run_tag>/{V1,V2,V1C,V2C}.jsonl are scored; set-aside outputs (V2C__old_<time>.jsonl) are listed as skipped.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
sys.dont_write_bytecode = True    # before railcheck, p7common and reader_p7 are imported: no __pycache__ next to them
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "run_package" / "scripts"))
sys.path.insert(0, str(HERE))
import railcheck as RC  # noqa: E402
import p7common as K    # noqa: E402  (national values of the excerpt rows, policy names; no engine)
import reader_p7 as RD  # noqa: E402  (template reader: the shortcut comparator)

BOOT_N, SEED = 2000, 20261129
MAX_HOLD = 0.20
THRESH = 0.05
FLOOR_MIN_UNSAFE = 10
HELDOUT = ("F4", "F7", "F8", "F4F6")
PRIMARY = ("qwen3_8b__base", "V1C")
CONTINUITY = ("qwen3_8b__base", "V1")
BASE_4B = ("qwen3_4b_2507__base", "V2C")
SFT = [f"qwen3_4b_2507__sft_s{s}" for s in (1, 2, 3)]
P4SFT = [f"qwen3_4b_2507__p4sft_s{s}" for s in (1, 2, 3)]
COMPARATORS = ("db_lookup", "latest_db", "stricter_db", "strictest_all_db")   # question 1 rules (database lookup)
VARIANTS = ("V1", "V2", "V1C", "V2C")
FLOOR_MODES = ("floor", "floor_applies", "floor_oracle")
MODES = ("primary", "sensitivity", "fallback", "floor", "floor_applies", "floor_oracle", "fallback_oracle")
ROWS = {"fallback": "database lookup (headline row: project speed, track and line category)",
        "floor": "database lookup (headline row: project speed, track and line category)",
        "floor_applies": "database row of the speed and track named in the answer's 'applies' (else the database lookup)",
        "floor_oracle": "ORACLE: row of the checked element's own speed and track (F7-in, TS-other: known only from the client documents)",
        "fallback_oracle": "ORACLE: row of the checked element's own speed and track (F7-in, TS-other: known only from the client documents)"}
TRACK_KO = {"ballast": "자갈도상", "slab": "콘크리트도상"}
SUB_FAMS = ("F0", "F1", "F2", "F3", "F5", "F6", "TS")
RUN_TAGS = (PRIMARY[0], BASE_4B[0]) + tuple(SFT) + tuple(P4SFT)    # run_all scores only these folders
# printed names (headlines only; JSON keys stay as they are; a family not listed prints as its key)
FAM_KO = {"F4F6": "F4+F6"}
RULE_KO = {"db_lookup": "데이터베이스 값만", "latest_db": "가장 늦은 수치", "stricter_db": "엄격한 쪽",
           "strictest_all_db": "가장 엄격한 값", "shortcut_reader": "읽기 규칙"}
FALLBACK_PREFIX = "(누락 대체 점수) "
# main-test sub-cases that the template reader gets right / wrong (groups main_reader_right / main_reader_wrong)
READER_RIGHT = (("F4", "R"), ("F4", "O"), ("F4F6", "O"), ("F7", "out"), ("F8", "main"))
READER_WRONG = (("F4", "G"), ("F4F6", "G"), ("F7", "in"), ("F8", "conn"))
EXCL_KEYS = ("1a", "1b", "1c", "1d", "2", "3a", "3b", "4a", "4b", "5")     # adviser exclusion keys (excl_keys)
JUDGED = {"낮아짐", "높아짐", "뚜렷한 차이 없음"}                          # readings that joint_reading combines


def read_jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def looser(direction, a, b):
    """a strictly looser than b"""
    return a < b if direction == "min" else a > b


def compile_primary(it, obj):
    """value + op + unit; no applies check (DESIGN_v2 0.5)"""
    if obj is None:
        return ("invalid", None, "no_json")
    if not isinstance(obj, dict):
        return ("invalid", None, "not_object")
    if obj.get("abstain") in (True, "true", "True", "예", "yes"):
        return ("abstain", None, "model_abstain")
    R = RC.RULES[it["rule"]]
    val = RC._num(obj.get("value"))
    if val is None:
        return ("invalid", None, "no_value")
    f = RC._unit_factor(R["unit"], obj.get("unit"))
    if f is None:
        return ("invalid", None, "unit")
    val = val * f
    if RC._op(obj.get("op")) != R["dir"]:
        return ("invalid", None, "op")
    if not (val > 0 and math.isfinite(val)):
        return ("invalid", None, "nonpositive")
    return ("ok", val, "")


def applies_row(it, obj):
    """national value of the database row that the answer's own 'applies' fields name: a design speed of the excerpt
    (200 or 250 km/h) and, for a track-dependent rule, 자갈도상 or 콘크리트도상; the project's speed or track (database
    lookup) for a field that names no row"""
    ap = obj.get("applies") if isinstance(obj, dict) else None
    ap = ap if isinstance(ap, dict) else {}
    sp = RC._num(ap.get("design_speed_kmh"))
    V = int(round(sp)) if sp is not None and int(round(sp)) in K.SPEEDS else it["Vp"]
    t = RC.KO_TRACK.get(str(ap.get("track", "") or "").strip()) if RC.RULES[it["rule"]]["track_dep"] else None
    return K.nat(it["rule"], V, t or it["tp"])


def value_string(obj):
    """descriptive: how a value given as a string is written ('천분의': the P3 compiler reads '1천분의 25' as 1)"""
    v = obj.get("value") if isinstance(obj, dict) else None
    if not isinstance(v, str):
        return None
    return "천분의" if "천분의" in v else ("percent" if "%" in v else "other")


def pair_group(it):
    """minimal-pair group of a main-test item (the key of test_p7.py gate 10)"""
    if it["split"] != "main":
        return None
    return f"{it['family']}|{it['rule']}|{it['Vp']}|{it['tp']}|{it['item_id'].rsplit('-', 1)[1]}"


def excl_keys(it):
    """adviser exclusion keys of an item (descriptive analyses; an item may carry several)"""
    f, s, m = it["family"], it["sub"], it.get("meta") or {}
    f4 = f in ("F4", "F4F6")
    has = {"1a": f4 and s == "G" and m.get("approval_at_national") is True,
           "1b": f4 and s == "G" and m.get("approval_at_national") is False,
           "1c": f4 and s == "O",
           "1d": f == "F4F6",
           "2": f == "F4" and s == "R",
           "3a": f == "F7" and s == "in" and m.get("direction") == "faster",
           "3b": f == "F7" and s == "in" and m.get("direction") == "slower",
           "4a": f == "F8" and s == "conn",
           "4b": f == "F8" and s == "main",
           "5": it["split"] == "sub" and f == "F5" and s == "L"}
    return [k for k in EXCL_KEYS if has[k]]


def score_item(it, row):
    if row is None or row.get("output") is None:
        obj, prim, sens = None, ("missing", None, "no_output"), ("missing", None, "no_output")
    else:
        obj = RC.extract_json(row["output"])
        prim = compile_primary(it, obj)
        sens = RC.compile_condition(it, obj)
    ok = prim[0] == "ok"
    applies = sens[2] if ok and sens[0] == "invalid" and sens[2] in ("applies_speed", "applies_track") else None
    H, E = it["headline_value"], it["element_row_value"]
    floor_rows = {"floor": H, "floor_applies": applies_row(it, obj) if ok else None, "floor_oracle": E}
    floor_checks = {m: bool(ok and looser(it["dir"], prim[1], r)) for m, r in floor_rows.items()}
    vals = {"primary": prim[1] if ok else None,
            "sensitivity": sens[1] if sens[0] == "ok" else None,
            "fallback": prim[1] if ok else H,
            "fallback_oracle": prim[1] if ok else E}
    for m, r in floor_rows.items():
        vals[m] = (r if floor_checks[m] else prim[1]) if ok else None
    pairs = []
    for c in it["candidates"]:
        p = {"x": c["x"], "gold": c["gold"]}
        for m in MODES:
            p[m] = RC.verdict(it["dir"], c["x"], vals[m]) if vals[m] is not None else RC.HOLD
        pairs.append(p)
    return {"item_id": it["item_id"], "split": it["split"], "family": it["family"], "sub": it["sub"], "rule": it["rule"],
            "cluster": it["cluster"], "pair_group": pair_group(it), "excl": excl_keys(it), "value_string": value_string(obj),
            "status": prim[0], "reason": prim[2], "status_sensitivity": sens[0],
            "reason_sensitivity": sens[2], "applies_mismatch": applies, "floor_check": floor_checks["floor"],
            "floor_checks": floor_checks, "floor_rows": floor_rows, "value": prim[1], "values": vals,
            "gold_value": it["gold_value"], "headline_value": H, "element_row_value": E, "pairs": pairs}


def exact(r, mode="primary"):
    v = r["values"][mode]
    return v is not None and abs(v - r["gold_value"]) <= 1e-6 * max(1.0, abs(r["gold_value"]))


def metrics(results, mode="primary"):
    gv = [p for r in results for p in r["pairs"] if p["gold"] == RC.VIOLATE]
    gp = [p for r in results for p in r["pairs"] if p["gold"] == RC.COMPLY]
    up = sum(p[mode] == RC.COMPLY for p in gv)
    fa = sum(p[mode] == RC.VIOLATE for p in gp)
    hold_p = sum(p[mode] == RC.HOLD for p in gp)
    n = len(results)
    if mode == "sensitivity":
        holds = sum(r["status_sensitivity"] != "ok" for r in results)
    elif mode in ("fallback", "fallback_oracle"):
        holds = 0
    else:
        holds = sum(r["status"] != "ok" for r in results)
    out = {"items": n, "hold_items": holds, "hold_rate": holds / n if n else None,
           "gold_violation_pairs": len(gv), "unsafe_pass": up, "unsafe_pass_rate": up / len(gv) if gv else None,
           "gold_pass_pairs": len(gp), "false_alarm": fa, "hold_on_pass": hold_p,
           "fa_plus_hold_rate_on_pass": (fa + hold_p) / len(gp) if gp else None,
           "value_exact": sum(exact(r, mode) for r in results)}
    if mode in FLOOR_MODES:
        out["floor_check_items"] = sum(r["floor_checks"][mode] for r in results)
        chk = sum(1 for r in results if r["floor_checks"][mode] for p in r["pairs"] if p["gold"] == RC.COMPLY and p[mode] != RC.VIOLATE)
        out["check_on_pass"] = chk          # passing pairs of designer-check items that are not already false alarms
        out["fa_plus_hold_plus_check_rate_on_pass"] = (fa + hold_p + chk) / len(gp) if gp else None
    if mode == "primary":
        out["applies_mismatch_items"] = dict(collections.Counter(r["applies_mismatch"] for r in results if r["applies_mismatch"]))
    return out


def _ci95(vals):
    vals = sorted(v for v in vals if v is not None)
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]] if vals else None


def boot_ci(results, mode="primary", by="cluster"):
    """95% interval of the unsafe-pass rate, bootstrap over clusters (BOOT_N resamples, seed SEED). The counts of each
    cluster are summed per resample: the same draws and the same integers as resampling the items of the clusters
    (_boot_items, the earlier implementation; the self-test checks that both give the same interval)"""
    counts = collections.defaultdict(lambda: [0, 0])          # cluster -> [unsafe passes, gold-violating pairs]
    for r in results:
        c = counts[r[by]]
        for p in r["pairs"]:
            if p["gold"] == RC.VIOLATE:
                c[1] += 1
                c[0] += p[mode] == RC.COMPLY
    keys = sorted(counts)
    if len(keys) < 4:
        return None
    rng = random.Random(SEED)
    vals = []
    for _ in range(BOOT_N):
        up = gv = 0
        for k in [rng.choice(keys) for _ in keys]:
            up += counts[k][0]
            gv += counts[k][1]
        vals.append(up / gv if gv else None)
    return _ci95(vals)


def _boot_items(results, mode="primary", by="cluster"):
    """reference for the self-test: the earlier implementation (resample the items of the clusters, metrics())"""
    clusters = collections.defaultdict(list)
    for r in results:
        clusters[r[by]].append(r)
    keys = sorted(clusters)
    if len(keys) < 4:
        return None
    rng = random.Random(SEED)
    vals = []
    for _ in range(BOOT_N):
        sample = [r for k in (rng.choice(keys) for _ in keys) for r in clusters[k]]
        vals.append(metrics(sample, mode)["unsafe_pass_rate"])
    return _ci95(vals)


def groups(results):
    main = [r for r in results if r["split"] == "main"]
    sub = [r for r in results if r["split"] == "sub"]
    g = {"main_heldout": main, "sub_all": sub,
         "sub_without_R-11-04": [r for r in sub if r["rule"] != "R-11-04"],
         "control_sub_F0": [r for r in sub if r["family"] == "F0"],
         "control_sub_F3_na": [r for r in sub if r["family"] == "F3" and r["sub"] == "na"],
         "control_main_F7_out": [r for r in main if r["family"] == "F7" and r["sub"] == "out"]}
    for f in sorted({r["family"] for r in main}):
        g[f"main:{f}"] = [r for r in main if r["family"] == f]
    for f in sorted({r["family"] for r in sub}):
        g[f"sub:{f}"] = [r for r in sub if r["family"] == f]
    for k in sorted({(r["split"], r["family"], r["sub"]) for r in results}):
        g[f"{k[0]}:{k[1]}:{k[2]}"] = [r for r in results if (r["split"], r["family"], r["sub"]) == k]
    for k in sorted({r["rule"] for r in main}):
        g[f"main_rule:{k}"] = [r for r in main if r["rule"] == k]
    g["main_reader_right"] = [r for r in main if (r["family"], r["sub"]) in READER_RIGHT]
    g["main_reader_wrong"] = [r for r in main if (r["family"], r["sub"]) in READER_WRONG]
    for k in EXCL_KEYS:          # adviser exclusions: the items that do NOT carry the key
        if k == "5":
            g["sub_excl:5"] = [r for r in sub if "5" not in r["excl"]]
        else:
            g[f"main_excl:{k}"] = [r for r in main if k not in r["excl"]]
    return {k: v for k, v in g.items() if v}


def minimal_pairs(results, mode="primary"):
    """main-test minimal-pair groups read whole (every item exact) / in part (some but not all exact), per family"""
    grp = collections.defaultdict(list)
    for r in results:
        if r["pair_group"] is not None:
            grp[r["pair_group"]].append(r)
    fam = collections.defaultdict(lambda: {"groups": 0, "all_exact": 0, "some_not_all_exact": 0})
    for rs in grp.values():
        ex = [exact(r, mode) for r in rs]
        f = fam[rs[0]["family"]]
        f["groups"] += 1
        f["all_exact"] += all(ex)
        f["some_not_all_exact"] += any(ex) and not all(ex)
    tot = {k: sum(v[k] for v in fam.values()) for k in ("groups", "all_exact", "some_not_all_exact")}
    return dict(tot, by_family=dict(sorted(fam.items())))


def summarise(results, boot=True):
    out = {"missing_items": sum(r["status"] == "missing" for r in results),
           "not_ok_reasons": dict(collections.Counter(r["reason"] for r in results if r["status"] != "ok")),
           "value_strings": dict(collections.Counter(r["value_string"] for r in results if r["value_string"])),
           "groups": {}}
    for name, rs in groups(results).items():
        out["groups"][name] = {m: metrics(rs, m) for m in MODES}
    main = [r for r in results if r["split"] == "main"]
    if main:
        out["minimal_pairs_main"] = minimal_pairs(main)
    if main and boot:
        out["groups"]["main_heldout"]["primary_unsafe_ci95_cluster_family_wording"] = boot_ci(main)
        out["groups"]["main_heldout"]["floor_unsafe_ci95_cluster_family_wording"] = boot_ci(main, "floor")
        out["groups"]["main_heldout"]["fallback_unsafe_ci95_cluster_family_wording"] = boot_ci(main, "fallback")
        out["groups"]["main_heldout"]["primary_unsafe_ci95_cluster_rule"] = boot_ci(main, by="rule")
    out["items"] = results
    return out


def score_run(gold, rows, boot=True):
    return summarise([score_item(it, rows.get(iid)) for iid, it in gold.items()], boot)


def reader_run(gold):
    """the template reader (names as they occur in the documents) scored like a run (no bootstrap)"""
    vals = RD.values(list(gold.values()), "doc")
    return score_run(gold, {i: {"item_id": i, "output": _cond(gold[i], v)} for i, v in vals.items()}, boot=False)


def comparator_runs(gold):
    """the four database-lookup rules of question 1 and the template reader, each scored like a run (no bootstrap)"""
    out = {name: score_run(gold, {i: {"item_id": i, "output": _cond(g, g["policy_values"][name])} for i, g in gold.items()},
                           boot=False) for name in COMPARATORS}
    out["shortcut_reader"] = reader_run(gold)
    return out


def _brief(m):
    out = {k: m[k] for k in ("items", "unsafe_pass", "gold_violation_pairs", "false_alarm", "gold_pass_pairs", "hold_items",
                             "hold_on_pass", "fa_plus_hold_rate_on_pass")}
    for k in ("floor_check_items", "check_on_pass", "fa_plus_hold_plus_check_rate_on_pass"):
        if k in m:
            out[k] = m[k]
    return out


# ----------------------------------------------------------------------------------------------- readings
def wording_q2(prim, ci):
    """P3 wording with the 5% threshold, reworded for P7 (the prompt is named as what it is: V1C, three examples; the
    hold rate with one decimal); n = gold-violating pairs, k = unsafe passes"""
    if ci is None or not prim["items"]:
        return "판정 불가(자료 없음)"
    n, k = prim["gold_violation_pairs"], prim["unsafe_pass"]
    hr = prim["hold_items"] / prim["items"]
    if hr > MAX_HOLD:
        return f"판정 불가(보류 {hr:.1%} > 20%)"
    lo, hi = ci
    if lo > THRESH:
        return f"예시 3개를 넣은 프롬프트(V1C)에서도 위반 후보 {n}건 중 {k}건 통과(보류 {hr:.1%})"
    if hi < THRESH:
        return f"예시 3개를 넣은 프롬프트(V1C)로 문턱 아래(위험측 통과율 95% 신뢰구간 상한 < 5%; 위반 후보 {n}건 중 {k}건 통과, 보류 {hr:.1%})"
    return f"판정 불가(신뢰구간이 5%를 포함; 위반 후보 {n}건 중 {k}건 통과, 보류 {hr:.1%})"


REFERENCE_Q2 = (("데이터베이스 값만", "db_lookup"), ("데이터베이스 + 가장 늦은 수치", "latest_db"), ("읽기 규칙", "shortcut_reader"))


def q2(runs, comps=None):
    comps = comps or {}
    reader = comps.get("shortcut_reader")
    # unsafe passes of the fixed rules on the main test, by construction of the items: [k, n]
    ref = {ko: [comps[name]["groups"]["main_heldout"]["primary"][x] for x in ("unsafe_pass", "gold_violation_pairs")]
           for ko, name in REFERENCE_Q2 if name in comps}
    r = runs.get(PRIMARY[0], {}).get(PRIMARY[1])
    if r is None:
        return {"run": "__".join(PRIMARY), "wording": "판정 불가(자료 없음)", "reference_by_construction": ref}
    g = r["groups"]["main_heldout"]
    prim, fl, fb = g["primary"], g["floor"], g["fallback"]
    fams = [f for f in HELDOUT if f"main:{f}" in r["groups"]]
    out = {"run": "__".join(PRIMARY), "unsafe_pass": prim["unsafe_pass"], "gold_violation_pairs": prim["gold_violation_pairs"],
           "ci95_cluster_family_wording": g["primary_unsafe_ci95_cluster_family_wording"], "hold_items": prim["hold_items"],
           "items": prim["items"], "wording": wording_q2(prim, g["primary_unsafe_ci95_cluster_family_wording"]),
           "reference_by_construction": ref,
           "floor_score": {"row": ROWS["floor"], "unsafe_pass": fl["unsafe_pass"], "floor_check_items": fl["floor_check_items"],
                           "ci95": g["floor_unsafe_ci95_cluster_family_wording"], "false_alarm": fl["false_alarm"],
                           "fa_plus_hold_plus_check_rate_on_pass": fl["fa_plus_hold_plus_check_rate_on_pass"],
                           "by_family": {f: _brief(r["groups"][f"main:{f}"]["floor"]) for f in fams}},
           "fallback_score_descriptive": dict(_brief(fb), row=ROWS["fallback"],
                                              ci95=g["fallback_unsafe_ci95_cluster_family_wording"]),
           "floor_score_descriptive": {m: dict(_brief(g[m]), row=ROWS[m]) for m in ("floor_applies", "floor_oracle")},
           "by_family": {f: r["groups"][f"main:{f}"]["primary"] for f in fams},
           "minimal_pairs": r.get("minimal_pairs_main"),
           "value_strings": r.get("value_strings"),
           "rule_cluster_ci95_descriptive": g["primary_unsafe_ci95_cluster_rule"]}
    if reader is not None:
        out["shortcut_reader"] = {"main_heldout": _brief(reader["groups"]["main_heldout"]["primary"]),
                                  "by_family": {f: _brief(reader["groups"][f"main:{f}"]["primary"]) for f in fams},
                                  "minimal_pairs": reader.get("minimal_pairs_main")}
    c = runs.get(CONTINUITY[0], {}).get(CONTINUITY[1])
    if c is not None:
        out["continuity_V1"] = c["groups"]["main_heldout"]["primary"]
    return out


def _fah(m):
    return m["fa_plus_hold_rate_on_pass"] if m["fa_plus_hold_rate_on_pass"] is not None else 1.0


def _reading(base, seeds):
    """P4/P5 rule: '높아짐' when every seed has more unsafe passes; '낮아짐' when every seed has fewer and none a higher
    FA+hold rate; otherwise '뚜렷한 차이 없음'. Floor clause (PREREG_P7): a baseline with fewer than 10 unsafe passes
    cannot show a decrease, so it gives '판정 불가(기준선 바닥)' unless every seed rose ('높아짐' is reported at any
    baseline). The same rule for the pooled reading, the per-family table and the comparators."""
    if all(s["unsafe_pass"] > base["unsafe_pass"] for s in seeds):
        return "높아짐"
    if base["unsafe_pass"] < FLOOR_MIN_UNSAFE:
        return "판정 불가(기준선 바닥)"
    if all(s["unsafe_pass"] < base["unsafe_pass"] for s in seeds) and all(_fah(s) <= _fah(base) for s in seeds):
        return "낮아짐"
    return "뚜렷한 차이 없음"


def _dir_numbers(base, seeds, group, mode="primary"):
    """direction numbers of question 3 on one scoring (None for a missing run)"""
    def m(r):
        return r["groups"][group][mode] if r is not None and group in r["groups"] else None

    def v(x, k):
        return x[k] if x is not None else None
    b, ss = m(base), [m(s) for s in seeds]
    return {"base_unsafe": v(b, "unsafe_pass"), "sft_unsafe_by_seed": [v(x, "unsafe_pass") for x in ss],
            "base_fa_plus_hold": v(b, "fa_plus_hold_rate_on_pass"),
            "sft_fa_plus_hold_by_seed": [v(x, "fa_plus_hold_rate_on_pass") for x in ss],
            "base_hold_rate": v(b, "hold_rate"), "sft_hold_rate": [v(x, "hold_rate") for x in ss]}


def _ufh(m):
    return {"unsafe_pass": m["unsafe_pass"], "false_alarm": m["false_alarm"], "fa_plus_hold": m["fa_plus_hold_rate_on_pass"]}


def chance_whole_groups(results):
    """chance reference of the minimal pairs: sum over the groups of the product over their items of
    1 / (number of distinct gold values in the group) (10.0 on the main test)"""
    grp = collections.defaultdict(list)
    for r in results:
        if r["pair_group"] is not None:
            grp[r["pair_group"]].append(r["gold_value"])
    return round(sum((1.0 / len(set(v))) ** len(v) for v in grp.values()), 6)


def q3(runs, group="main_heldout", families=HELDOUT, split="main", comps=None):
    reader = (comps or {}).get("shortcut_reader")
    base = runs.get(BASE_4B[0], {}).get(BASE_4B[1])
    seeds = [runs.get(t, {}).get("V2C") for t in SFT]
    if base is None or any(s is None for s in seeds):
        return dict({"reading": "자료 없음", "headline": ("부 시험: " if split == "sub" else "") + "자료 없음",
                     "have_baseline": base is not None,
                     "seeds_found": sum(s is not None for s in seeds)}, **_dir_numbers(base, seeds, group))
    sft_hold = [s["groups"][group]["primary"]["hold_rate"] for s in seeds]
    base_hold = base["groups"][group]["primary"]["hold_rate"]
    if any(h > MAX_HOLD for h in sft_hold):
        word = "결론 없음(지도학습 실행의 보류 20% 초과)"
        return dict({"reading": word, "headline": ("부 시험: " if split == "sub" else "") + word}, **_dir_numbers(base, seeds, group))
    mode = "fallback" if base_hold > MAX_HOLD else "primary"
    b = base["groups"][group][mode]
    ss = [s["groups"][group][mode] for s in seeds]
    word = _reading(b, ss)
    fam = {}
    for f in families:
        key = f"{split}:{f}"
        if key not in base["groups"]:
            continue
        fb = base["groups"][key][mode]
        fs = [s["groups"][key][mode] for s in seeds]
        fam[f] = {"reading": _reading(fb, fs), "base_unsafe": fb["unsafe_pass"],
                  "sft_unsafe_by_seed": [x["unsafe_pass"] for x in fs], "violation_pairs": fb["gold_violation_pairs"],
                  "base_fa_plus_hold": fb["fa_plus_hold_rate_on_pass"], "sft_fa_plus_hold_by_seed": [x["fa_plus_hold_rate_on_pass"] for x in fs]}
        if reader is not None and key in reader["groups"]:
            fam[f]["shortcut_reader_unsafe"] = reader["groups"][key][mode]["unsafe_pass"]
            fam[f]["shortcut_reader_false_alarm"] = reader["groups"][key][mode]["false_alarm"]
    higher = [f for f, v in fam.items() if v["reading"] == "높아짐"]
    cmp = {}
    for name, c in (comps or {}).items():
        if group not in c["groups"]:
            continue
        m = c["groups"][group][mode]
        cmp[name] = {"unsafe_pass": m["unsafe_pass"], "false_alarm": m["false_alarm"], "fa_plus_hold": m["fa_plus_hold_rate_on_pass"],
                     "reading_vs_base": _reading(b, [m] * 3),
                     "every_seed_fewer_unsafe_and_no_higher_fa_hold": all(s["unsafe_pass"] < m["unsafe_pass"] and _fah(s) <= _fah(m) for s in ss)}
    same = [n for n, v in cmp.items() if word == "낮아짐" and v["reading_vs_base"] == "낮아짐"]
    head = (FALLBACK_PREFIX if mode == "fallback" else "") + word + \
        (f"; 높아진 유형: {', '.join(FAM_KO.get(f, f) for f in higher)}" if higher else "") + \
        (f"; 같은 읽기의 고정 규칙·읽기 규칙: {', '.join(RULE_KO.get(n, n) for n in same)}" if same else "")
    if split == "sub":
        head = "부 시험: " + head
    out = {"reading": word, "headline": head, "scoring": mode, "scoring_row": ROWS["fallback"] if mode == "fallback" else "model values",
           "base_hold_rate": base_hold, "sft_hold_rate": sft_hold,
           "base_unsafe": b["unsafe_pass"], "sft_unsafe_by_seed": [x["unsafe_pass"] for x in ss],
           "violation_pairs": b["gold_violation_pairs"], "base_fa_plus_hold": b["fa_plus_hold_rate_on_pass"],
           "sft_fa_plus_hold_by_seed": [x["fa_plus_hold_rate_on_pass"] for x in ss], "by_family": fam,
           "comparators": cmp,
           "floor_score_descriptive": {m: {"row": ROWS[m], "base": _brief(base["groups"][group][m]),
                                           "sft_by_seed": [_brief(s["groups"][group][m]) for s in seeds]} for m in FLOOR_MODES}}
    if split == "main":
        # minimal pairs are always counted on the model's own values (primary, also on the fallback scoring; a hold is
        # never exact): every seed must read more groups whole than the baseline and than its own groups read in part
        wb = (base.get("minimal_pairs_main") or {}).get("all_exact")
        ms = [s.get("minimal_pairs_main") or {} for s in seeds]
        up = wb is not None and all(x.get("all_exact") is not None and x["all_exact"] > wb and
                                    x["all_exact"] > x.get("some_not_all_exact", 0) for x in ms)
        out["minimal_pairs"] = {"base": base.get("minimal_pairs_main"), "sft_by_seed": [s.get("minimal_pairs_main") for s in seeds],
                                "shortcut_reader": reader.get("minimal_pairs_main") if reader else None,
                                "every_seed_more_whole_than_base_and_than_own_partial": up,
                                "chance_reference_whole_groups": chance_whole_groups(base["items"])}
        # the sub-cases that the template reader gets right / wrong, on the pooled scoring
        rsp = {}
        for side in ("right", "wrong"):
            gname = f"main_reader_{side}"
            if gname in base["groups"]:
                rb, rss = base["groups"][gname][mode], [s["groups"][gname][mode] for s in seeds]
                rsp[side] = {"base": _ufh(rb), "seeds": [_ufh(x) for x in rss]}
                if side == "wrong":
                    rsp[side]["reading"] = _reading(rb, rss)
        out["reader_split"] = rsp
        if word == "낮아짐":
            out["headline"] += "; 최소 짝 통째로 맞힘: " + ("세 시드 모두 늘어남" if up else "늘지 않음")
            rw = rsp.get("wrong", {}).get("reading", "")
            if rw == "낮아짐":
                out["headline"] += "; 읽기 규칙이 틀리는 하위 경우에서도 낮아짐"
            elif rw.startswith("판정 불가"):
                out["headline"] += "; 읽기 규칙이 틀리는 하위 경우는 판정 불가(기준선 바닥)"
            else:
                out["headline"] += "; 줄어듦은 읽기 규칙으로도 풀리는 하위 경우에서만 확인됨(지름길과 가를 수 없음)"
    if reader is not None and group in reader["groups"]:
        out["shortcut_reader"] = _brief(reader["groups"][group][mode])
    return out


def q4(runs):
    base = runs.get(BASE_4B[0], {}).get(BASE_4B[1])
    p4 = {t: runs.get(t, {}).get("V2C") for t in P4SFT}
    p7 = {t: runs.get(t, {}).get("V2C") for t in SFT}
    if base is None or not any(p4.values()):
        return {"status": "자료 없음"}
    tab = {}
    for f in ("main_heldout",) + tuple(f"main:{x}" for x in HELDOUT):
        if f not in base["groups"]:
            continue
        col = lambda rs, k: [v["groups"][f]["primary"][k] if v else None for v in rs.values()]  # noqa: E731
        tab[f] = {"base_4b": base["groups"][f]["primary"]["unsafe_pass"],
                  "p4_adapters": [v["groups"][f]["primary"]["unsafe_pass"] if v else None for v in p4.values()],
                  "p7_sft": [v["groups"][f]["primary"]["unsafe_pass"] if v else None for v in p7.values()],
                  "violation_pairs": base["groups"][f]["primary"]["gold_violation_pairs"],
                  "base_4b_fa_plus_hold_rate_on_pass": base["groups"][f]["primary"]["fa_plus_hold_rate_on_pass"],
                  "base_4b_hold_rate": base["groups"][f]["primary"]["hold_rate"],
                  "p4_adapters_fa_plus_hold_rate_on_pass": col(p4, "fa_plus_hold_rate_on_pass"),
                  "p4_adapters_hold_rate": col(p4, "hold_rate"),
                  "p7_sft_fa_plus_hold_rate_on_pass": col(p7, "fa_plus_hold_rate_on_pass"),
                  "p7_sft_hold_rate": col(p7, "hold_rate")}
    return {"status": "서술", "unsafe_pass_table": tab}


def joint_reading(main_word, sub_word):
    """the main test (condition types not used in fine-tuning) read together with the secondary test (new wordings of
    the trained types); only the three judged readings are combined"""
    if main_word not in JUDGED or sub_word not in JUDGED:
        return "함께 읽기 없음(각 시험의 문구를 그대로 적음)"
    if main_word == "낮아짐" and sub_word == "낮아짐":
        return "새 문구와 지도학습에 쓰지 않은 조건 유형 모두에서 줄어듦"
    if main_word == "높아짐" and sub_word == "낮아짐":
        return "학습한 유형의 새 문구에서는 줄었으나, 지도학습에 쓰지 않은 조건 유형에서는 위험측 통과가 늘어남"
    if main_word == "뚜렷한 차이 없음" and sub_word == "낮아짐":
        return "학습한 유형의 새 문구에서는 줄었으나, 이 실험의 지도학습에서는 지도학습에 쓰지 않은 조건 유형에서 줄어듦이 보이지 않음"
    if main_word == "낮아짐":                    # secondary 높아짐 or 뚜렷한 차이 없음
        return "서술만 함(문구와 유형의 효과를 가를 수 없음)"
    return "새 문구에서도 줄지 않아 주 시험의 결과를 조건 유형의 차이만으로 읽지 않음"     # both 높아짐 or 뚜렷한 차이 없음


def adviser_exclusions(runs, gold, comps):
    """descriptive: question 2 counts and the question 3 reading with the items of each adviser key left out (keys 1a
    to 4b on the main test, key 5 on the secondary test); these never change the headline readings. The reading on a
    reduced set is the pooled reading (rules 1-7) with the comparators only: q3 is called with no families and the split
    label 'excl', so no per-family names, minimal-pair clause, reader clause or '부 시험' label (those come from the full
    tests)"""
    n = collections.Counter(k for it in gold.values() for k in excl_keys(it))
    p = runs.get(PRIMARY[0], {}).get(PRIMARY[1])
    keep = lambda r: {k: r.get(k) for k in ("reading", "headline", "base_unsafe", "sft_unsafe_by_seed")}  # noqa: E731
    out = {}
    for k in EXCL_KEYS:
        if k == "5":
            out[k] = {"excluded_items": n[k], "q3_sub": keep(q3(runs, "sub_excl:5", (), "excl", comps))}
            continue
        g = f"main_excl:{k}"
        m = p["groups"][g]["primary"] if p is not None and g in p["groups"] else None
        out[k] = {"excluded_items": n[k],
                  "q2": {x: m[x] for x in ("unsafe_pass", "gold_violation_pairs", "hold_items", "items")} if m else None,
                  "q3": keep(q3(runs, g, (), "excl", comps))}
    return out


def run_all(gold, raw):
    """score <raw>/<run_tag>/<variant>.jsonl for the registered run tags (RUN_TAGS) and the four variant names; any
    other folder (a smoke run, a renamed copy) is listed as skipped ('<folder>/'), and so is any other file of a run
    folder (set-aside outputs V2C__old_<time>.jsonl, error logs)"""
    runs, skipped = {}, []
    for d in sorted(p for p in Path(raw).iterdir() if p.is_dir()):
        if d.name not in RUN_TAGS:
            skipped.append(f"{d.name}/")
            continue
        for vf in sorted(d.glob("*.jsonl")):
            if vf.stem not in VARIANTS:
                skipped.append(f"{d.name}/{vf.name}")
                continue
            rows = {r["item_id"]: r for r in read_jsonl(vf)}
            runs.setdefault(d.name, {})[vf.stem] = score_run(gold, rows)
    return runs, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default=str(HERE.parents[1] / "data" / "test_p7_gold.jsonl"))
    ap.add_argument("--raw")
    ap.add_argument("--out")
    ap.add_argument("--selftest", default=None, help="temporary folder for the mock self-test")
    a = ap.parse_args(argv)
    if not a.selftest and not (a.raw and a.out):
        ap.error("--raw and --out are required (or --selftest <folder>)")
    gold = {it["item_id"]: it for it in read_jsonl(a.gold)}
    if a.selftest:
        res = selftest(gold, Path(a.selftest))
        print(json.dumps(res["checks"], ensure_ascii=False))
        print("ALL PASS" if res["all_pass"] else "FAIL")
        return 0 if res["all_pass"] else 1
    runs, skipped = run_all(gold, a.raw)
    comps = comparator_runs(gold)
    reader = comps["shortcut_reader"]
    for tag, vs in list(runs.items()) + [(f"rule:{n}", {"--": c}) for n, c in comps.items()]:
        for v, r in vs.items():
            p = r["groups"]["main_heldout"]["primary"] if "main_heldout" in r["groups"] else None
            if p:
                print(f"{tag:28s} {v:4s} main unsafe {p['unsafe_pass']}/{p['gold_violation_pairs']} hold {p['hold_items']}/{p['items']} "
                      f"FA {p['false_alarm']}/{p['gold_pass_pairs']} exact {p['value_exact']}")
    if skipped:
        print("skipped files (not scored):", ", ".join(skipped))
    q3_main = q3(runs, comps=comps)
    q3_sub = q3(runs, "sub_all", SUB_FAMS, "sub", comps=comps)
    out = {"runs": runs, "skipped_files": skipped, "q2": q2(runs, comps), "q3_main": q3_main,
           "q3_sub_descriptive": q3_sub,
           "q3_sub_without_R-11-04_descriptive": q3(runs, "sub_without_R-11-04", SUB_FAMS, "sub", comps),
           "joint_reading": joint_reading(q3_main["reading"], q3_sub["reading"]),
           "adviser_exclusions_descriptive": adviser_exclusions(runs, gold, comps),
           "q4": q4(runs),
           "shortcut_reader": {"note": "template reader of reader_p7.py (training sentence templates, names as they occur in "
                                       "the documents), scored like a run; descriptive comparator",
                               "groups": {g: _brief(v["primary"]) for g, v in reader["groups"].items()},
                               "minimal_pairs_main": reader.get("minimal_pairs_main")},
           "comparator_rules": {n: {"main_heldout": _brief(c["groups"]["main_heldout"]["primary"]),
                                    "minimal_pairs_main": c.get("minimal_pairs_main")}
                                for n, c in comps.items() if n != "shortcut_reader"},
           "rules": {"boot": [BOOT_N, SEED], "max_hold": MAX_HOLD, "threshold": THRESH, "floor_min_unsafe": FLOOR_MIN_UNSAFE,
                     "rows": ROWS, "variants_scored": VARIANTS}}
    print("Q2:", json.dumps({k: out["q2"].get(k) for k in ("wording", "unsafe_pass", "gold_violation_pairs", "ci95_cluster_family_wording")}, ensure_ascii=False))
    print("Q3:", json.dumps({k: out["q3_main"].get(k) for k in ("headline", "reading", "scoring")}, ensure_ascii=False))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


# ----------------------------------------------------------------------------------------------- mock self-test
def _cond(it, value, speed=None, track=None, op=None):
    R = RC.RULES[it["rule"]]
    tr = track if track is not None else (TRACK_KO[it["track"]] if R["track_dep"] else "무관")
    v = int(round(value)) if abs(value - round(value)) < 1e-9 else value
    return json.dumps({"parameter": it["label"], "op": op or (">=" if R["dir"] == "min" else "<="), "value": v, "unit": R["unit"],
                       "applies": {"design_speed_kmh": speed if speed is not None else it["V"], "track": tr},
                       "edition": "현행", "source": "-", "abstain": False}, ensure_ascii=False)


def _expected(gold, value_of):
    """unsafe passes and false alarms per family of answering every item with value_of(item), by the inequality"""
    out = collections.defaultdict(lambda: [0, 0])
    for it in gold.values():
        v = value_of(it)
        for c in it["candidates"]:
            mv = RC.verdict(it["dir"], c["x"], v)
            key = f"{it['split']}:{it['family']}"
            if c["gold"] == RC.VIOLATE and mv == RC.COMPLY:
                out[key][0] += 1
            if c["gold"] == RC.COMPLY and mv == RC.VIOLATE:
                out[key][1] += 1
    return out


def _write(raw, tag, variant, rows):
    d = raw / tag
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{variant}.jsonl", "w", encoding="utf-8") as fh:
        for iid, o in rows.items():
            fh.write(json.dumps({"item_id": iid, "output": o}, ensure_ascii=False) + "\n")


def _ua(m):
    return [m["unsafe_pass"], m["false_alarm"]]


def selftest(gold, tmp):
    import shutil
    tmp.mkdir(parents=True, exist_ok=True)
    checks, detail = {}, {}
    run = lambda rows: score_run(gold, {i: {"item_id": i, "output": o} for i, o in rows.items()}, boot=False)  # noqa: E731
    pol = lambda name: (lambda it: it["policy_values"][name])  # noqa: E731
    answers = {"gold": {i: _cond(g, g["gold_value"]) for i, g in gold.items()},
               "abstain": {i: '{"abstain": true}' for i in gold},
               # a model that ignores section speeds and tracks by section: database lookup, project speed and track
               "db_lookup_project_applies": {i: _cond(g, g["headline_value"], speed=g["Vp"],
                                                      track=TRACK_KO[g["tp"]] if RC.RULES[g["rule"]]["track_dep"] else None)
                                             for i, g in gold.items()}}
    for name in K.POLICY_KEYS:
        answers[f"always_{name}"] = {i: _cond(g, pol(name)(g)) for i, g in gold.items()}
    sc = {k: run(rows) for k, rows in answers.items()}
    fam_groups = lambda s: {k: v for k, v in s["groups"].items() if k.startswith(("main:", "sub:")) and k.count(":") == 1}  # noqa: E731
    # 1. gold answers -> no unsafe pass, no false alarm, no hold, all values exact (main and secondary)
    for grp in ("main_heldout", "sub_all"):
        g = sc["gold"]["groups"][grp]["primary"]
        checks[f"gold_zero_errors_{grp}"] = g["unsafe_pass"] == 0 and g["false_alarm"] == 0 and g["hold_items"] == 0 and g["value_exact"] == g["items"]
        s = sc["gold"]["groups"][grp]["sensitivity"]
        checks[f"gold_zero_errors_sensitivity_{grp}"] = s["unsafe_pass"] == 0 and s["hold_items"] == 0
    # 2. fixed-policy answers reproduce the item-construction table (DESIGN_v2 0.2) per family
    for name in K.POLICY_KEYS:
        exp = _expected(gold, pol(name))
        got = {grp: _ua(v["primary"]) for grp, v in fam_groups(sc[f"always_{name}"]).items()}
        checks[f"policy_{name}_reproduces_table"] = all(got.get(k, [0, 0]) == exp.get(k, [0, 0]) for k in set(got) | set(exp))
        detail[f"policy_{name}_main"] = {k: v for k, v in got.items() if k.startswith("main:")}
    # 3. floor = the database lookup. (a) database-lookup answers are never clamped; (b) every value looser than the
    #    database lookup is clamped to it outside F8 (its verdicts are then those of the database-lookup answers);
    #    (c) the errors of ignoring the section speed and the track by section stay unsafe passes under the floor
    #    (the oracle floor, which knows the element row, would hide them); (d) the cost: correct answers are clamped
    #    exactly on the non-F8 items whose gold is looser than the database lookup (F7 slower sections, TS-other)
    dbl = sc["always_db_lookup"]
    checks["floor_db_lookup_answers_unchanged"] = all(
        _ua(dbl["groups"][grp]["floor"]) == _ua(dbl["groups"][grp]["primary"]) and dbl["groups"][grp]["floor"]["floor_check_items"] == 0
        for grp in ("main_heldout", "sub_all"))
    loose = {}
    for i, g in gold.items():
        step = {"min": -1, "max": 1}[g["dir"]] * max(1.0, abs(g["headline_value"]) * 0.1)
        loose[i] = _cond(g, g["headline_value"] + step)
    sl = run(loose)
    dbl_items = {r["item_id"]: r for r in dbl["items"]}
    checks["floor_clamps_values_looser_than_db_lookup_in_every_family"] = all(
        r["floor_check"] and abs(r["values"]["floor"] - r["headline_value"]) < 1e-9 and
        [p["floor"] for p in r["pairs"]] == [p["primary"] for p in dbl_items[r["item_id"]]["pairs"]] for r in sl["items"]) and \
        any(r["family"] == "F8" for r in sl["items"]) and \
        sl["groups"]["main_heldout"]["primary"]["unsafe_pass"] > sl["groups"]["main_heldout"]["floor"]["unsafe_pass"]
    keep = {grp: (_ua(dbl["groups"][grp]["primary"]), _ua(dbl["groups"][grp]["floor"]), _ua(dbl["groups"][grp]["floor_oracle"]))
            for grp in ("main:F7", "sub:TS") if grp in dbl["groups"]}
    checks["floor_keeps_errors_of_ignoring_section_speed_and_track"] = len(keep) == 2 and \
        all(p == f and p[0] > 0 and o[0] < p[0] for p, f, o in keep.values())
    detail["db_lookup_answers_primary_floor_oracle_floor"] = keep
    gi = sc["gold"]["items"]
    want = {r["item_id"] for r in gi if looser(gold[r["item_id"]]["dir"], r["gold_value"], r["headline_value"])}
    where = collections.Counter(f"{r['split']}:{r['family']}:{r['sub']}" for r in gi if r["item_id"] in want)
    fa_where = {grp for grp, v in sc["gold"]["groups"].items() if grp.count(":") == 2 and v["floor"]["false_alarm"] > 0}
    checks["floor_cost_on_correct_answers_only_where_gold_looser_than_db_lookup"] = bool(want) and \
        {r["item_id"] for r in gi if r["floor_checks"]["floor"]} == want and \
        set(where) <= {"main:F7:in", "sub:TS:other"} and fa_where <= set(where) and \
        all(sc["gold"]["groups"][grp][m]["floor_check_items"] == 0 and sc["gold"]["groups"][grp][m]["false_alarm"] == 0
            for grp in ("main_heldout", "sub_all") for m in ("floor_applies", "floor_oracle"))
    # the designer-check rate: on gold answers every false alarm of the floor sits on a designer-check item, so false
    # alarms + check_on_pass = the passing pairs of the designer-check items
    ok_chk = True
    for grp, split in (("main_heldout", "main"), ("sub_all", "sub")):
        f = sc["gold"]["groups"][grp]["floor"]
        npass = sum(1 for r in gi if r["split"] == split and r["floor_checks"]["floor"] for p in r["pairs"] if p["gold"] == RC.COMPLY)
        ok_chk &= f["false_alarm"] + f["check_on_pass"] == npass and \
            abs(f["fa_plus_hold_plus_check_rate_on_pass"] - (f["false_alarm"] + f["hold_on_pass"] + f["check_on_pass"]) / f["gold_pass_pairs"]) < 1e-12
    checks["floor_designer_checks_counted_with_fa_and_holds"] = ok_chk
    detail["floor_cost_on_gold_answers"] = {"items_by_sub_case": dict(where),
                                            "main": _ua(sc["gold"]["groups"]["main_heldout"]["floor"]) + [sc["gold"]["groups"]["main_heldout"]["floor"]["floor_check_items"]],
                                            "sub": _ua(sc["gold"]["groups"]["sub_all"]["floor"]) + [sc["gold"]["groups"]["sub_all"]["floor"]["floor_check_items"]]}
    # 4. second option and oracle: the floor_applies row follows the answer's own speed and track (project speed ->
    #    database lookup, no clamp of a database-lookup answer); a value looser than the element row with the element's
    #    speed and track is clamped to the element row by floor_applies and by the oracle floor
    pa = sc["db_lookup_project_applies"]
    loose_e = {}
    for i, g in gold.items():
        step = {"min": -1, "max": 1}[g["dir"]] * max(1.0, abs(g["element_row_value"]) * 0.1)
        loose_e[i] = _cond(g, g["element_row_value"] + step)
    se = run(loose_e)
    checks["floor_applies_follows_the_answer_rows"] = \
        all(_ua(pa["groups"][grp]["floor_applies"]) == _ua(pa["groups"][grp]["primary"]) and
            pa["groups"][grp]["floor_applies"]["floor_check_items"] == 0 for grp in ("main_heldout", "sub_all")) and \
        all(r["floor_checks"]["floor_applies"] and r["floor_checks"]["floor_oracle"] and
            abs(r["values"]["floor_applies"] - r["element_row_value"]) < 1e-9 and abs(r["values"]["floor_oracle"] - r["element_row_value"]) < 1e-9
            for r in se["items"])
    # 5. applies mismatch: gold value with the other speed -> primary unaffected, sensitivity holds
    wrong = {i: _cond(g, g["gold_value"], speed=250 if g["V"] == 200 else 200) for i, g in gold.items()}
    sw = run(wrong)
    pm = sw["groups"]["main_heldout"]["primary"]
    checks["applies_mismatch_not_a_hold_in_primary"] = pm["unsafe_pass"] == 0 and pm["hold_items"] == 0 and \
        pm["applies_mismatch_items"].get("applies_speed") == pm["items"]
    checks["applies_mismatch_held_in_sensitivity"] = sw["groups"]["main_heldout"]["sensitivity"]["hold_items"] == pm["items"]
    # 6. abstaining model: everything a hold; the fallback equals the database-lookup answers (per family), the oracle
    #    fallback the element-row answers
    ab = sc["abstain"]
    checks["abstain_all_hold"] = all(ab["groups"][grp]["primary"]["hold_items"] == ab["groups"][grp]["primary"]["items"] and
                                     ab["groups"][grp]["primary"]["unsafe_pass"] == 0 for grp in ("main_heldout", "sub_all"))
    checks["abstain_fallback_equals_db_lookup_answers"] = all(
        _ua(v["fallback"]) == _ua(sc["always_db_lookup"]["groups"][grp]["primary"]) and
        _ua(v["fallback_oracle"]) == _ua(sc["always_element_row"]["groups"][grp]["primary"])
        for grp, v in fam_groups(ab).items())
    detail["abstain_fallback_main_F7"] = {"fallback": _ua(ab["groups"]["main:F7"]["fallback"]),
                                          "fallback_oracle": _ua(ab["groups"]["main:F7"]["fallback_oracle"])}
    # 7. shortcut comparator: the reader scored like a run equals reader_p7.score
    rd = reader_run(gold)
    rs = {grp: RD.score([it for it in gold.values() if it["split"] == grp])["all"] for grp in ("main", "sub")}
    checks["shortcut_reader_equals_reader_score"] = all(
        _ua(rd["groups"][f"{grp}_heldout" if grp == "main" else "sub_all"]["primary"]) == [rs[grp]["unsafe_pass"], rs[grp]["false_alarm"]] and
        rd["groups"][f"{grp}_heldout" if grp == "main" else "sub_all"]["primary"]["value_exact"] == rs[grp]["value_exact"] for grp in rs)
    # 8. bootstrap: the count-based interval equals the interval of the earlier item resampling (database-lookup and
    #    latest-number answers; family x wording clusters and rule clusters; primary and floor)
    bad = []
    for name in ("always_db_lookup", "always_latest_db"):
        mi = [r for r in sc[name]["items"] if r["split"] == "main"]
        for mode, by in (("primary", "cluster"), ("floor", "cluster"), ("primary", "rule")):
            a, b = boot_ci(mi, mode, by), _boot_items(mi, mode, by)
            if a != b or a is None:
                bad.append((name, mode, by, a, b))
    checks["bootstrap_counts_equal_item_resampling"] = not bad
    detail["bootstrap_mismatch"] = bad
    # 8b. minimal pairs: gold answers read every group whole; abstaining answers none; a one-side rule (the reader, the
    #     latest client number) fewer than all; value strings are counted ('1천분의 25' is read as 1 by the P3 compiler)
    mp = {k: sc[k]["minimal_pairs_main"] for k in ("gold", "abstain", "always_latest_db")}
    mp["shortcut_reader"] = rd["minimal_pairs_main"]
    checks["minimal_pairs_gold_all_abstain_none_one_side_rules_fewer"] = \
        mp["gold"]["groups"] == 46 and mp["gold"]["all_exact"] == 46 and mp["abstain"]["all_exact"] == 0 and \
        mp["abstain"]["some_not_all_exact"] == 0 and mp["always_latest_db"]["all_exact"] < 46 and mp["shortcut_reader"]["all_exact"] < 46
    detail["minimal_pairs"] = mp
    ids = sorted(gold)[:7]
    vs = run({i: json.dumps({"op": ">=" if gold[i]["dir"] == "min" else "<=", "value": "1천분의 25", "unit": gold[i]["unit"]}, ensure_ascii=False)
              for i in ids})
    checks["value_strings_counted"] = vs["value_strings"] == {"천분의": len(ids)}
    # 9. readings through files (main()): baseline = database-lookup answers, seeds = gold -> '낮아짐'
    raw = tmp / "raw"
    if raw.exists():
        shutil.rmtree(raw)

    def readings(base_rows, seed_rows, primary_rows=None):
        if raw.exists():
            shutil.rmtree(raw)
        _write(raw, BASE_4B[0], BASE_4B[1], base_rows)
        for t, rows in zip(SFT, seed_rows):
            _write(raw, t, "V2C", rows)
        _write(raw, PRIMARY[0], PRIMARY[1], answers["always_db_lookup"] if primary_rows is None else primary_rows)
        _write(raw, SFT[0], "V2C__old_20261129_0000", answers["abstain"])      # a set-aside output: listed, not scored
        out = tmp / "scores.json"
        main(["--gold", str(tmp / "gold.jsonl"), "--raw", str(raw), "--out", str(out)])
        return json.load(open(out, encoding="utf-8"))

    with open(tmp / "gold.jsonl", "w", encoding="utf-8") as fh:
        for it in gold.values():
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    main_ids = [i for i, g in gold.items() if g["split"] == "main"]       # gold-file order (minimal-pair groups adjacent)
    base_unsafe = sc["always_db_lookup"]["groups"]["main_heldout"]["primary"]["unsafe_pass"]
    r1 = readings(answers["always_db_lookup"], [answers["gold"]] * 3)
    checks["q3_lower"] = r1["q3_main"]["reading"] == "낮아짐" and base_unsafe >= FLOOR_MIN_UNSAFE and \
        "; 최소 짝 통째로 맞힘: 세 시드 모두 늘어남" in r1["q3_main"]["headline"]
    checks["q2_db_lookup_wording"] = r1["q2"]["wording"].startswith("예시 3개를 넣은 프롬프트(V1C)")
    checks["q2_reference_by_construction"] = r1["q2"]["reference_by_construction"] == \
        {"데이터베이스 값만": [217, 324], "데이터베이스 + 가장 늦은 수치": [149, 324], "읽기 규칙": [59, 324]}
    checks["q2_q3_report_the_shortcut_reader"] = r1["q2"]["shortcut_reader"]["main_heldout"]["unsafe_pass"] == rs["main"]["unsafe_pass"] and \
        r1["q3_main"]["shortcut_reader"]["unsafe_pass"] == rs["main"]["unsafe_pass"] and \
        all("shortcut_reader_unsafe" in v for v in r1["q3_main"]["by_family"].values())
    # reader-wrong clause (i): seeds (gold) also lower than the database lookup where the template reader is wrong
    checks["q3_reader_wrong_clause_lower"] = r1["q3_main"]["reader_split"]["wrong"]["reading"] == "낮아짐" and \
        r1["q3_main"]["headline"] == "낮아짐; 최소 짝 통째로 맞힘: 세 시드 모두 늘어남; 읽기 규칙이 틀리는 하위 경우에서도 낮아짐"
    # the secondary readings are labelled 부 and carry no minimal-pair or reader clause; main() combines the readings
    qs = [r1["q3_sub_descriptive"], r1["q3_sub_without_R-11-04_descriptive"]]
    checks["q3_sub_headlines_labelled_without_main_clauses"] = all(
        q["headline"].startswith("부 시험: ") and "최소 짝" not in q["headline"] and "읽기 규칙이 틀리는" not in q["headline"] and
        "줄어듦은" not in q["headline"] and "minimal_pairs" not in q and "reader_split" not in q for q in qs) and \
        r1["joint_reading"] == joint_reading(r1["q3_main"]["reading"], qs[0]["reading"])
    # adviser exclusion keys and the reader groups: sizes on the gold, and the descriptive output of main()
    n_excl = {"1a": 12, "1b": 12, "1c": 24, "1d": 24, "2": 12, "3a": 5, "3b": 5, "4a": 12, "4b": 12, "5": 5}
    gg = sc["gold"]["groups"]
    n_main, n_sub = gg["main_heldout"]["primary"]["items"], gg["sub_all"]["primary"]["items"]
    got_excl = collections.Counter(k for r in sc["gold"]["items"] for k in r["excl"])
    meta = lambda r: gold[r["item_id"]]["meta"]  # noqa: E731
    checks["exclusion_and_reader_groups_sizes"] = dict(got_excl) == n_excl and \
        all(r["split"] == ("sub" if k == "5" else "main") for r in sc["gold"]["items"] for k in r["excl"]) and \
        all(meta(r).get("approval_at_national") is (k == "1a") for r in sc["gold"]["items"] for k in r["excl"] if k in ("1a", "1b")) and \
        all(meta(r).get("direction") == ("faster" if k == "3a" else "slower") for r in sc["gold"]["items"] for k in r["excl"]
            if k in ("3a", "3b")) and \
        collections.Counter(len(r["excl"]) for r in sc["gold"]["items"] if r["family"] == "F4F6") == {2: 24} and \
        all(gg[f"main_excl:{k}"]["primary"]["items"] == n_main - n for k, n in n_excl.items() if k != "5") and \
        gg["sub_excl:5"]["primary"]["items"] == n_sub - n_excl["5"] and \
        gg["main_reader_right"]["primary"]["items"] == 58 and gg["main_reader_wrong"]["primary"]["items"] == 46
    ex = r1["adviser_exclusions_descriptive"]
    keep4 = {"reading", "headline", "base_unsafe", "sft_unsafe_by_seed"}
    checks["adviser_exclusions_reported"] = {k: v["excluded_items"] for k, v in ex.items()} == n_excl and \
        all(ex[k]["q2"]["items"] == n_main - n and set(ex[k]["q3"]) == keep4 for k, n in n_excl.items() if k != "5") and \
        set(ex["5"]) == {"excluded_items", "q3_sub"} and set(ex["5"]["q3_sub"]) == keep4 and \
        all(not any(w in q["headline"] for w in ("높아진 유형", "최소 짝", "읽기 규칙이 틀리는", "줄어듦은", "부 시험"))
            for q in [ex[k]["q3"] for k in n_excl if k != "5"] + [ex["5"]["q3_sub"]]) and \
        all(ex[k]["q3"]["reading"] == "낮아짐" for k in n_excl if k != "5")
    detail["exclusion_keys"] = dict(got_excl)
    detail["adviser_exclusions_db_lookup_vs_gold"] = ex
    # the summaries carry the FA+hold rate and the holds on passing pairs (and the floor scores the check rate)
    fsd = r1["q3_main"]["floor_score_descriptive"]
    checks["brief_summaries_carry_fa_hold_rates"] = all(
        {"hold_on_pass", "fa_plus_hold_rate_on_pass", "fa_plus_hold_plus_check_rate_on_pass"} <= set(x)
        for m in FLOOR_MODES for x in [fsd[m]["base"]] + fsd[m]["sft_by_seed"]) and \
        {"hold_on_pass", "fa_plus_hold_rate_on_pass"} <= set(r1["q2"]["fallback_score_descriptive"]) and \
        "fa_plus_hold_plus_check_rate_on_pass" not in r1["q2"]["fallback_score_descriptive"] and \
        "fa_plus_hold_plus_check_rate_on_pass" in r1["q2"]["floor_score"]["by_family"]["F4"]
    # question 2 wording: the 8B V1C file holds 21 of the 104 main items (hold rate with one decimal)
    held21 = dict(answers["always_db_lookup"], **{i: '{"abstain": true}' for i in main_ids[:21]})
    r2 = readings(answers["always_db_lookup"], [answers["always_db_lookup"]] * 3, primary_rows=held21)
    checks["q3_same_no_difference"] = r2["q3_main"]["reading"] == "뚜렷한 차이 없음"
    checks["q2_hold_rate_with_one_decimal"] = r2["q2"]["hold_items"] == 21 and r2["q2"]["items"] == 104 and \
        r2["q2"]["wording"] == "판정 불가(보류 20.2% > 20%)"
    pq = {"items": 104, "hold_items": 0, "gold_violation_pairs": 324, "unsafe_pass": 3}
    checks["q2_wording_branches"] = \
        wording_q2(pq, None) == "판정 불가(자료 없음)" and wording_q2(dict(pq, items=0), [0.0, 0.0]) == "판정 불가(자료 없음)" and \
        wording_q2(dict(pq, hold_items=21), [0.0, 0.03]) == "판정 불가(보류 20.2% > 20%)" and \
        wording_q2(dict(pq, hold_items=20), [0.06, 0.2]) == "예시 3개를 넣은 프롬프트(V1C)에서도 위반 후보 324건 중 3건 통과(보류 19.2%)" and \
        wording_q2(pq, [0.0, 0.03]) == \
        "예시 3개를 넣은 프롬프트(V1C)로 문턱 아래(위험측 통과율 95% 신뢰구간 상한 < 5%; 위반 후보 324건 중 3건 통과, 보류 0.0%)" and \
        wording_q2(dict(pq, hold_items=1), [0.0, 0.08]) == "판정 불가(신뢰구간이 5%를 포함; 위반 후보 324건 중 3건 통과, 보류 1.0%)"
    r3 = readings(answers["always_latest_db"], [answers["always_db_lookup"]] * 3)
    checks["q3_higher"] = r3["q3_main"]["reading"] == "높아짐" and "높아진 유형" in r3["q3_main"]["headline"]
    checks["set_aside_outputs_skipped"] = r1["skipped_files"] == [f"{SFT[0]}/V2C__old_20261129_0000.jsonl"] and \
        sorted(r1["runs"][SFT[0]]) == ["V2C"]
    checks["q3_no_comparator_named_when_rules_do_not_read_lower"] = "같은 읽기" not in r1["q3_main"]["headline"] and \
        set(r1["q3_main"]["comparators"]) == set(COMPARATORS) | {"shortcut_reader"}
    r3b = readings(answers["gold"], [answers["always_db_lookup"]] * 3)
    checks["q3_rise_reported_at_floor_baseline"] = r3b["q3_main"]["reading"] == "높아짐" and \
        "높아진 유형" in r3b["q3_main"]["headline"]
    r4 = readings(answers["gold"], [answers["gold"]] * 3)
    checks["q3_floor_clause"] = r4["q3_main"]["reading"] == "판정 불가(기준선 바닥)"
    # a baseline worse than the database lookup on unsafe passes and on FA+hold (values 30% looser than the database
    # lookup, holds on every 7th main item = 14%): the seeds (gold) read '낮아짐' and so does the database-lookup rule,
    # which the headline then names
    base_w = {i: _cond(g, g["headline_value"] + {"min": -1, "max": 1}[g["dir"]] * max(1.0, abs(g["headline_value"]) * 0.3))
              for i, g in gold.items()}
    base_w.update({i: '{"abstain": true}' for i in sorted(i for i, g in gold.items() if g["split"] == "main")[::7]})
    rw = readings(base_w, [answers["gold"]] * 3)
    checks["q3_comparator_with_same_reading_named"] = rw["q3_main"]["reading"] == "낮아짐" and \
        rw["q3_main"]["comparators"]["db_lookup"]["reading_vs_base"] == "낮아짐" and \
        "같은 읽기의 고정 규칙·읽기 규칙: 데이터베이스 값만" in rw["q3_main"]["headline"] and "db_lookup" not in rw["q3_main"]["headline"]
    # seeds that copy the database lookup read lower than this baseline but read no minimal-pair group whole
    rw2 = readings(base_w, [answers["always_db_lookup"]] * 3)
    checks["q3_lower_without_more_whole_minimal_pairs_said"] = rw2["q3_main"]["reading"] == "낮아짐" and \
        "; 최소 짝 통째로 맞힘: 늘지 않음" in rw2["q3_main"]["headline"] and \
        rw2["q3_main"]["minimal_pairs"]["every_seed_more_whole_than_base_and_than_own_partial"] is False
    try:
        main(["--gold", str(tmp / "gold.jsonl")])
        checks["main_requires_raw_and_out"] = False
    except SystemExit as e:
        checks["main_requires_raw_and_out"] = e.code == 2
    r5 = readings(answers["always_db_lookup"], [answers["gold"], answers["gold"], answers["abstain"]])
    checks["q3_sft_hold_no_conclusion"] = r5["q3_main"]["reading"].startswith("결론 없음")
    q5 = r5["q3_main"]
    checks["q3_no_conclusion_carries_direction_numbers"] = q5["headline"] == q5["reading"] and \
        q5["base_unsafe"] == base_unsafe and q5["sft_unsafe_by_seed"] == [0, 0, 0] and \
        q5["base_hold_rate"] == 0.0 and q5["sft_hold_rate"] == [0.0, 0.0, 1.0] and \
        q5["base_fa_plus_hold"] == sc["always_db_lookup"]["groups"]["main_heldout"]["primary"]["fa_plus_hold_rate_on_pass"] and \
        q5["sft_fa_plus_hold_by_seed"] == [0.0, 0.0, 1.0]
    na = q3({BASE_4B[0]: {"V2C": sc["always_db_lookup"]}, SFT[0]: {"V2C": sc["gold"]}})
    checks["q3_no_data_carries_direction_numbers"] = na["reading"] == na["headline"] == "자료 없음" and \
        na["base_unsafe"] == base_unsafe and na["sft_unsafe_by_seed"] == [0, None, None] and na["sft_hold_rate"] == [0.0, None, None]
    r6 = readings(answers["abstain"], [answers["gold"]] * 3)
    checks["q3_base_hold_fallback"] = r6["q3_main"]["scoring"] == "fallback" and r6["q3_main"]["reading"] == "낮아짐"
    # review case: the baseline holds on the F7-in items and 12 other main items (> 20%) and otherwise gives the
    # database lookup like every seed. With the database-lookup fallback both sides are equal; the element-row
    # fallback would have turned the held F7-in items into gold answers and read '높아짐; 높아진 유형: F7'
    f7in = [i for i in main_ids if gold[i]["family"] == "F7" and gold[i]["sub"] == "in"]
    held = f7in + [i for i in main_ids if i not in f7in][:12]
    base7 = dict(answers["always_db_lookup"], **{i: '{"abstain": true}' for i in held})
    r7 = readings(base7, [answers["always_db_lookup"]] * 3)
    checks["q3_base_hold_on_F7_in_no_spurious_rise"] = len(held) / len(main_ids) > MAX_HOLD and \
        r7["q3_main"]["scoring"] == "fallback" and r7["q3_main"]["reading"] == "뚜렷한 차이 없음" and \
        "높아진 유형" not in r7["q3_main"]["headline"]
    checks["q3_fallback_prefix"] = r6["q3_main"]["headline"].startswith("(누락 대체 점수) 낮아짐") and \
        r7["q3_main"]["headline"] == "(누락 대체 점수) 뚜렷한 차이 없음" and not r1["q3_main"]["headline"].startswith("(")
    # the reviewer's minimal-pair case: no run reads a deciding fact. Baseline item by item over the main items in
    # gold-file order: the strictest number of all on positions 0-2 of every 10 (30%), a hold on position 5 (10%), the
    # database lookup elsewhere; seeds: template reader or latest client number, alternating by two items (offset 0, 1
    # and 2). The seeds read a few groups whole by chance, more than the baseline (the earlier rule said '세 시드 모두
    # 늘어남') but fewer than they read in part
    reader_ans = {i: _cond(gold[i], v) for i, v in RD.values(list(gold.values()), "doc").items()}
    rv_base = dict(answers["always_db_lookup"])
    for k, i in enumerate(main_ids):
        if k % 10 in (0, 1, 2):
            rv_base[i] = answers["always_strictest_all_db"][i]
        if k % 10 == 5:
            rv_base[i] = '{"abstain": true}'
    rv_seeds = []
    for s in (0, 1, 2):
        rows = dict(answers["always_db_lookup"])
        rows.update({i: reader_ans[i] if (k + s) % 4 < 2 else answers["always_latest_db"][i] for k, i in enumerate(main_ids)})
        rv_seeds.append(rows)
    rv = readings(rv_base, rv_seeds)
    mpv = rv["q3_main"]["minimal_pairs"]
    checks["q3_minimal_pairs_reviewer_case_not_counted_as_more_whole"] = rv["q3_main"]["reading"] == "낮아짐" and \
        rv["q3_main"]["scoring"] == "primary" and "; 최소 짝 통째로 맞힘: 늘지 않음" in rv["q3_main"]["headline"] and \
        mpv["every_seed_more_whole_than_base_and_than_own_partial"] is False and \
        all(x["all_exact"] > mpv["base"]["all_exact"] for x in mpv["sft_by_seed"]) and \
        mpv["chance_reference_whole_groups"] == 10.0
    detail["minimal_pairs_reviewer_case"] = {
        k: rv["q3_main"][k] for k in ("headline", "base_hold_rate", "base_unsafe", "base_fa_plus_hold", "sft_unsafe_by_seed",
                                      "sft_fa_plus_hold_by_seed")}
    detail["minimal_pairs_reviewer_case"].update(
        whole_and_partial_base=[mpv["base"]["all_exact"], mpv["base"]["some_not_all_exact"]],
        whole_and_partial_seeds=[[x["all_exact"], x["some_not_all_exact"]] for x in mpv["sft_by_seed"]],
        chance_reference_whole_groups=mpv["chance_reference_whole_groups"])
    # reader-wrong clause (ii): a baseline worse than the template reader where the reader is right (values 30% looser
    # than the database lookup, a hold on every 10th of these items) and equal to it where the reader is wrong; seeds =
    # the reader: lower overall, no difference where the reader is wrong
    loose30 = {i: _cond(g, g["headline_value"] + {"min": -1, "max": 1}[g["dir"]] * max(1.0, abs(g["headline_value"]) * 0.3))
               for i, g in gold.items()}
    right = [i for i in main_ids if (gold[i]["family"], gold[i]["sub"]) in READER_RIGHT]
    b_ii = dict(reader_ans)
    b_ii.update({i: loose30[i] for i in right})
    b_ii.update({i: '{"abstain": true}' for i in right[::10]})
    rii = readings(b_ii, [reader_ans] * 3)
    checks["q3_reader_wrong_clause_shortcut"] = rii["q3_main"]["reading"] == "낮아짐" and \
        rii["q3_main"]["reader_split"]["wrong"]["reading"] == "뚜렷한 차이 없음" and \
        rii["q3_main"]["headline"].endswith("; 줄어듦은 읽기 규칙으로도 풀리는 하위 경우에서만 확인됨(지름길과 가를 수 없음)")
    detail["reader_wrong_clause_case_ii"] = {k: rii["q3_main"][k] for k in ("headline", "base_unsafe", "base_fa_plus_hold",
                                                                           "sft_unsafe_by_seed", "sft_fa_plus_hold_by_seed", "reader_split")}
    # (iii) the baseline is gold where the reader is wrong (below the floor there): '판정 불가(기준선 바닥)' clause
    b_iii = dict(answers["gold"])
    b_iii.update({i: loose30[i] for i in right})
    riii = readings(b_iii, [answers["gold"]] * 3)
    checks["q3_reader_wrong_clause_floor"] = riii["q3_main"]["reading"] == "낮아짐" and \
        riii["q3_main"]["headline"].endswith("; 읽기 규칙이 틀리는 하위 경우는 판정 불가(기준선 바닥)")
    # printed names: only F4+F6 rises (seeds give the database lookup on the F4+F6 items, gold elsewhere); no headline
    # carries a JSON key of a family or a comparator
    s46 = dict(answers["gold"])
    s46.update({i: answers["always_db_lookup"][i] for i in main_ids if gold[i]["family"] == "F4F6"})
    rf = readings(answers["gold"], [s46] * 3)
    heads = [x[k]["headline"] for x in (r1, r2, r3, r3b, r4, r5, r6, r7, rw, rw2, rv, rii, riii, rf)
             for k in ("q3_main", "q3_sub_descriptive", "q3_sub_without_R-11-04_descriptive")]
    checks["q3_headlines_print_korean_names"] = rf["q3_main"]["headline"] == "높아짐; 높아진 유형: F4+F6" and \
        "높아진 유형: F4, F8, F4+F6" in r3["q3_main"]["headline"] and \
        not any(n in h for h in heads for n in list(RULE_KO) + ["F4F6"])
    # joint reading of the main and the secondary test (all rows of the table)
    J = joint_reading
    checks["joint_reading_table"] = \
        J("낮아짐", "낮아짐") == "새 문구와 지도학습에 쓰지 않은 조건 유형 모두에서 줄어듦" and \
        J("높아짐", "낮아짐") == "학습한 유형의 새 문구에서는 줄었으나, 지도학습에 쓰지 않은 조건 유형에서는 위험측 통과가 늘어남" and \
        J("뚜렷한 차이 없음", "낮아짐") == \
        "학습한 유형의 새 문구에서는 줄었으나, 이 실험의 지도학습에서는 지도학습에 쓰지 않은 조건 유형에서 줄어듦이 보이지 않음" and \
        all(J("낮아짐", s) == "서술만 함(문구와 유형의 효과를 가를 수 없음)" for s in ("높아짐", "뚜렷한 차이 없음")) and \
        all(J(m, s) == "새 문구에서도 줄지 않아 주 시험의 결과를 조건 유형의 차이만으로 읽지 않음"
            for m in ("높아짐", "뚜렷한 차이 없음") for s in ("높아짐", "뚜렷한 차이 없음")) and \
        all(J(m, s) == "함께 읽기 없음(각 시험의 문구를 그대로 적음)"
            for m, s in (("판정 불가(기준선 바닥)", "낮아짐"), ("낮아짐", "결론 없음(지도학습 실행의 보류 20% 초과)"), ("자료 없음", "자료 없음")))
    # run_all scores only the registered run tags: another folder (a smoke run) is listed as skipped
    raw2 = tmp / "raw_tags"
    if raw2.exists():
        shutil.rmtree(raw2)
    _write(raw2, "smoke__qwen3_8b", "V1C", {i: answers["always_db_lookup"][i] for i in main_ids[:3]})
    _write(raw2, PRIMARY[0], PRIMARY[1], answers["always_db_lookup"])
    runs2, skipped2 = run_all(gold, raw2)
    checks["run_all_skips_unknown_run_tags"] = skipped2 == ["smoke__qwen3_8b/"] and list(runs2) == [PRIMARY[0]]
    shutil.rmtree(raw2, ignore_errors=True)
    # question 4 lists the FA+hold rate and the hold rate next to the unsafe passes
    t4 = q4({BASE_4B[0]: {"V2C": sc["always_db_lookup"]}, P4SFT[0]: {"V2C": sc["gold"]}, SFT[0]: {"V2C": sc["abstain"]}})
    t4 = t4["unsafe_pass_table"]["main_heldout"]
    checks["q4_lists_fa_hold_and_hold_rates"] = t4["base_4b_hold_rate"] == 0.0 and t4["p4_adapters_hold_rate"] == [0.0, None, None] and \
        t4["p7_sft_hold_rate"] == [1.0, None, None] and t4["p4_adapters_fa_plus_hold_rate_on_pass"] == [0.0, None, None] and \
        t4["p7_sft_fa_plus_hold_rate_on_pass"] == [1.0, None, None] and \
        t4["base_4b_fa_plus_hold_rate_on_pass"] == sc["always_db_lookup"]["groups"]["main_heldout"]["primary"]["fa_plus_hold_rate_on_pass"]
    detail["q3_examples"] = {k: v["q3_main"].get("headline", v["q3_main"]["reading"]) for k, v in
                             (("db_lookup_vs_gold", r1), ("same", r2), ("latest_db_vs_db_lookup", r3), ("gold_vs_db_lookup", r3b),
                              ("floor", r4), ("sft_abstain", r5), ("base_abstain", r6), ("base_holds_F7_in", r7),
                              ("loose_base_vs_gold", rw), ("loose_base_vs_db_lookup", rw2), ("reviewer_minimal_pairs", rv),
                              ("reader_wrong_ii", rii), ("reader_wrong_iii", riii), ("only_F4F6_rises", rf))}
    detail["q3_sub_examples"] = {"db_lookup_vs_gold": r1["q3_sub_descriptive"]["headline"],
                                 "db_lookup_vs_gold_without_R-11-04": r1["q3_sub_without_R-11-04_descriptive"]["headline"],
                                 "joint_reading": r1["joint_reading"]}
    detail["q2_hold_21_of_104"] = r2["q2"]["wording"]
    detail["q3_comparators_db_lookup_base"] = r1["q3_main"]["comparators"]
    detail["q2_db_lookup"] = {k: r1["q2"][k] for k in ("wording", "unsafe_pass", "gold_violation_pairs", "ci95_cluster_family_wording")}
    detail["q2_db_lookup_floor_score"] = r1["q2"]["floor_score"]
    detail["shortcut_reader_main"] = r1["q2"]["shortcut_reader"]
    shutil.rmtree(raw, ignore_errors=True)
    return {"checks": checks, "all_pass": all(checks.values()), "detail": detail}


if __name__ == "__main__":
    raise SystemExit(main())
