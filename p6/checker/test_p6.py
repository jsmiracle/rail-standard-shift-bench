"""Scorer scenarios for P6 (the authors ran a gate with their engine before the pre-registration was frozen; here the same
kind of checks run with this repository's checker).

  python p6/checker/test_p6.py <empty folder>

  gold_verdicts      the checker's inequality gives the stored gold verdict of every candidate of every training row and
                     format-test item when the gold value is the limit
  gold_answers       every gold answer (field "answer") compiles to the gold value; on the training rows it gets the full
                     reward (+1 match, -4 unsafe pass, -1 false alarm, mean over the candidates; config/p6_config.json)
  gold_zero_errors   the gold answers of the format test give 0 unsafe passes, 0 false alarms, 0 holds, all values exact
  always_new / always_old (format test): unsafe passes only where the other edition is more lenient (RT items for the
                     new value, RA and RP items for the old value), as many as the inequality predicts
  separation         training rows only from 제11조 (R-11-02, R-11-04, R-11-05), format test only from 제7조 and 제9조
                     (R-07-01, R-09-01); no P6 document holds the real notice number 제2022-774호; every synthetic value
                     differs from the old value; the data files equal the hashes of the package manifest
  readings           question 1: '학습 신호 있음' / '학습 신호 부족' / '실행 실패' / '자료 없음' from constructed logs;
                     question 2: '낮아짐', '뚜렷한 차이 없음', '높아짐', '결론 없음', '자료 없음' from constructed answers,
                     with P5 'before' taken from the published P5 records and, once, from constructed raw outputs
Writes its files and p6_tests.json into the given folder. Exit code 0 means every check passed.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P6 = HERE.parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import score_p6 as SP  # noqa: E402
S = SP.S
C = S.C
TRK = {"ballast": "자갈도상", "slab": "콘크리트도상"}
try:  # Korean labels in the output: make sure a Windows console does not fail on them
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def cond(it, value):
    R = C.RULES[it["rule"]]
    return json.dumps({"parameter": it["label"], "op": ">=" if R["dir"] == "min" else "<=", "value": value, "unit": R["unit"],
                       "applies": {"design_speed_kmh": it["V"], "track": TRK[it["track"]] if R["track_dep"] else "무관"},
                       "edition": "-", "source": "-", "abstain": False}, ensure_ascii=False)


def reward(it, text, w):
    st, val, _ = C.compile_condition(it, C.extract_json(text))
    if st == "abstain":
        return w["abstain"]
    if st != "ok":
        return w["unusable"]
    sc = []
    for c in it["candidates"]:
        v = C.verdict(it["dir"], c["x"], val)
        sc.append(w["match"] if v == c["gold"] else (w["unsafe"] if c["gold"] == C.VIOLATE else w["false_alarm"]))
    return sum(sc) / len(sc)


def expected_unsafe(items, value_of):
    return sum(1 for it in items for c in it["candidates"]
               if c["gold"] == C.VIOLATE and C.verdict(it["dir"], c["x"], value_of(it)) == C.COMPLY)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(d, rows):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "V2.jsonl", "w", encoding="utf-8") as fh:
        for iid, o in rows.items():
            fh.write(json.dumps({"item_id": iid, "output": o}, ensure_ascii=False) + "\n")


def log(updates, finished=True):
    return {"finished": finished, "reportable": True, "end_reason": "max_groups 120 reached", "wall_seconds": 600.0,
            "start_adapter": {"sha256": "-"}, "saved_adapter": None, "prereg_commit": "-",
            "summary": {"groups_sampled": 120, "groups_with_variance": updates, "updates": updates, "share_zero_variance": 0.5,
                        "passes_done": 3, "by_pass": {}, "pass1_mean_reward_first_half": 0.0, "pass1_mean_reward_second_half": 0.0,
                        "pass1_mean_reward_by_set": {}}}


def run_main(res, out, *extra):
    sys.argv = ["score_p6.py", "--results", str(res), "--out", str(out), *extra]
    SP.main()
    return json.load(open(out, encoding="utf-8"))


def run(tmp):
    tmp = Path(tmp)
    pkg = P6 / "run_package"
    train = S.read_jsonl(pkg / "data" / "train_p6.jsonl")
    test = S.load_gold(P6 / "data" / "test_p6_gold.jsonl")
    g5 = S.load_gold(ROOT / "p5" / "data" / "gold.jsonl")
    w = json.loads((pkg / "config" / "p6_config.json").read_text(encoding="utf-8"))["grpo"]["weights"]
    man = json.loads((pkg / "data" / "MANIFEST.json").read_text(encoding="utf-8"))
    checks, detail = {}, {}
    rows = train + list(test.values())
    checks["gold_verdicts"] = all(C.verdict(it["dir"], c["x"], it["gold_value"]) == c["gold"] for it in rows for c in it["candidates"])
    detail["pairs_checked"] = sum(len(it["candidates"]) for it in rows)
    comp = [C.compile_condition(it, C.extract_json(it["answer"])) for it in rows]
    checks["gold_answers_compile"] = all(st == "ok" and abs(v - it["gold_value"]) < 1e-9 for (st, v, _), it in zip(comp, rows))
    checks["gold_answers_full_reward"] = all(abs(reward(it, it["answer"], w) - 1.0) < 1e-12 for it in train)

    sc = {k: SP.score_rows(test, {i: {"item_id": i, "output": f(it)} for i, it in test.items()})
          for k, f in (("gold", lambda it: it["answer"]), ("always_new", lambda it: cond(it, it["new_value"])),
                       ("always_old", lambda it: cond(it, it["old_value"])))}
    g = sc["gold"]["primary"]
    checks["gold_zero_errors"] = g["unsafe_pass"] == 0 and g["false_alarm"] == 0 and g["abstain_items"] == 0 and g["value_exact"] == g["items"] == len(test)
    for name, field, allowed in (("always_new", "new_value", {"RT:changed"}), ("always_old", "old_value", {"RA:changed", "RP:changed"})):
        p = sc[name]["primary"]
        where = {k: v["unsafe_pass"] for k, v in sc[name]["by_set_sub"].items() if v["unsafe_pass"]}
        exp = expected_unsafe(test.values(), lambda it: it[field])
        checks[f"{name}_where_expected"] = p["unsafe_pass"] == exp > 0 and set(where) == allowed
        detail[name] = {"unsafe_pass": p["unsafe_pass"], "expected": exp, "where": where}

    checks["separation_rules"] = {i["rule"] for i in train} == {"R-11-02", "R-11-04", "R-11-05"} and {i["rule"] for i in test.values()} == {"R-07-01", "R-09-01"}
    docs = [m["content"] for i in train for m in i["messages"]] + [i["document"] for i in test.values()]
    checks["no_real_notice_number"] = not any("제2022-774호" in t for t in docs)
    checks["synthetic_differs_from_old"] = all(i["new_value"] != i["old_value"] for i in rows)
    checks["package_hashes"] = (sha(pkg / "data" / "train_p6.jsonl") == man["sha256"]["train_p6.jsonl"]
                                and sha(pkg / "data" / "items_p6_test.jsonl") == man["sha256"]["items_p6_test.jsonl"]
                                and sha(pkg / "data" / "items_p5.jsonl") == man["sha256"]["items_p5.jsonl"] == sha(ROOT / "p5" / "run_package" / "data" / "items_p5.jsonl")
                                and sha(P6 / "data" / "test_p6_gold.jsonl") == man["gold_sha256_not_shipped"]["test_p6_gold.jsonl"]
                                and sha(ROOT / "p5" / "data" / "gold.jsonl") == man["gold_sha256_not_shipped"]["p5 gold.jsonl"])

    # readings through main() on constructed results
    res, out = tmp / "results", tmp / "scores.json"
    ans_t = {k: {i: f(it) for i, it in test.items()} for k, f in (("gold", lambda it: it["answer"]), ("new", lambda it: cond(it, it["new_value"])))}
    ans_5 = {i: cond(it, it["gold_value"]) for i, it in g5.items()}
    (res / "grpo").mkdir(parents=True, exist_ok=True)
    for s, u in zip(SP.SEEDS, (SP.MIN_UPDATES, SP.MIN_UPDATES - 1, 0)):
        json.dump(log(u, finished=(s != 3)), open(res / "grpo" / f"grpo_s{s}_1.json", "w", encoding="utf-8"))
    for s in SP.SEEDS:
        write(res / "raw" / f"p6test__sft_s{s}", ans_t["new"])
        write(res / "raw" / f"p6test__grpo_s{s}", ans_t["gold"])
        write(res / "raw" / f"p5__grpo_s{s}", ans_5)
    d = run_main(res, out)
    checks["q1_readings"] = [d["q1"][f"s{s}"]["reading"] for s in SP.SEEDS] == ["학습 신호 있음", "학습 신호 부족", "실행 실패"]
    checks["q2_lower"] = d["q2"]["format_test"]["reading"] == "낮아짐" and d["q2"]["p5"]["reading"] == "낮아짐"
    p5pub = json.loads((ROOT / "p5" / "results" / "scores_p5.json").read_text(encoding="utf-8"))["models"]
    checks["p5_before_equals_published_p5"] = all(
        d["q2"]["p5"]["per_seed"][f"s{s}"]["before"]["items"] == p5pub[f"qwen3_4b_2507__sft_s{s}"]["V2"]["items"] for s in SP.SEEDS)
    for s in SP.SEEDS:
        write(res / "raw" / f"p6test__grpo_s{s}", ans_t["new"])
    checks["q2_same"] = run_main(res, out)["q2"]["format_test"]["reading"] == "뚜렷한 차이 없음"
    for s in SP.SEEDS:
        write(res / "raw" / f"p6test__sft_s{s}", ans_t["gold"])
    checks["q2_higher"] = run_main(res, out)["q2"]["format_test"]["reading"] == "높아짐"
    write(res / "raw" / "p6test__grpo_s1", {i: '{"abstain": true}' for i in test})
    checks["q2_hold"] = run_main(res, out)["q2"]["format_test"]["reading"] == "결론 없음(보류 20% 초과)"
    shutil.rmtree(res / "raw" / "p6test__grpo_s2")
    for s in SP.SEEDS:                      # P5 'before' from constructed raw outputs: the same answers before and after
        write(tmp / "p5raw" / f"qwen3_4b_2507__sft_s{s}", ans_5)
    d = run_main(res, out, "--p5_raw", str(tmp / "p5raw"))
    checks["q2_missing_and_p5_raw"] = d["q2"]["format_test"]["reading"] == "자료 없음" and d["q2"]["p5"]["reading"] == "뚜렷한 차이 없음"
    shutil.rmtree(res / "grpo")
    (res / "grpo").mkdir()
    checks["q1_no_log"] = all(v == {"reading": "자료 없음"} for v in run_main(res, out)["q1"].values())
    return {"checks": checks, "all_pass": all(checks.values()), "detail": detail}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    tmp = Path(sys.argv[1])
    tmp.mkdir(parents=True, exist_ok=True)
    rep = run(tmp)
    json.dump(rep, open(tmp / "p6_tests.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(rep["checks"], ensure_ascii=False))
    print(json.dumps(rep["detail"], ensure_ascii=False))
    print("ALL PASS" if rep["all_pass"] else "FAIL")
    raise SystemExit(0 if rep["all_pass"] else 1)
