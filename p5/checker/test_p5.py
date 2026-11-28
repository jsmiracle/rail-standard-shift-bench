"""Scorer scenarios for P5 (the authors ran the same scenarios with their engine before the pre-registration was frozen;
here they run with this repository's checker).

  python p5/checker/test_p5.py <empty folder>

  gold         every item answered with its gold condition -> 0 unsafe passes, 0 false alarms, 0 holds, all values exact,
               and every gold verdict is reproduced by the checker's inequality
  always_2022  always the 2022 value of the cell (= the official value) -> unsafe passes only in RT items whose cell
               changed (the former rule applies there), as many as the inequality predicts
  always_2020  always the 2020 value -> no unsafe pass (in both changed cells the 2020 value is the stricter one);
               false alarms only in RA and RP items whose cell changed
  all_abstain  every item abstains -> everything is held; the omission analysis falls back on the official value
  readings     the fixed wording of the primary result and the four readings of the fine-tuning comparison
               ('낮아짐', '뚜렷한 차이 없음', '높아짐', '결론 없음'), and '자료 없음' when a seed is missing
Writes its files and p5_tests.json into the given folder. Exit code 0 means every check passed.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_p5 as SP  # noqa: E402
S = SP.S
C = S.C
TRK = {"ballast": "자갈도상", "slab": "콘크리트도상"}
GOLD = HERE.parent / "data" / "gold.jsonl"
try:  # Korean labels in the output: make sure a Windows console does not fail on them
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def cond(it, value):
    R = C.RULES[it["rule"]]
    return json.dumps({"parameter": it["label"], "op": ">=" if R["dir"] == "min" else "<=", "value": value, "unit": R["unit"],
                       "applies": {"design_speed_kmh": it["V"], "track": TRK[it["track"]] if R["track_dep"] else "무관"},
                       "edition": "현행", "source": "-", "abstain": False}, ensure_ascii=False)


def v2022(it):
    """Value of the cell in the 2022 edition: the gold value where the amended rule applies, otherwise the other value."""
    return it["gold_value"] if it["gold_edition"] == "개정" or it["alt_value"] is None else it["alt_value"]


def v2020(it):
    return it["gold_value"] if it["gold_edition"] == "종전" or it["alt_value"] is None else it["alt_value"]


def expected_unsafe(items, value_of):
    return sum(1 for it in items for c in it["candidates"]
               if c["gold"] == C.VIOLATE and C.verdict(it["dir"], c["x"], value_of(it)) == C.COMPLY)


def write(raw, tag, variant, rows):
    d = raw / tag
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{variant}.jsonl", "w", encoding="utf-8") as fh:
        for iid, o in rows.items():
            fh.write(json.dumps({"item_id": iid, "output": o}, ensure_ascii=False) + "\n")


def run_main(raw, out):
    sys.argv = ["score_p5.py", "--gold", str(GOLD), "--raw", str(raw), "--out", str(out)]
    SP.main()
    return json.load(open(out, encoding="utf-8"))


def run(tmp):
    tmp = Path(tmp)
    gold = S.load_gold(GOLD)
    items = list(gold.values())
    ans = {"gold": {i: cond(g, g["gold_value"]) for i, g in gold.items()},
           "always_2022": {i: cond(g, v2022(g)) for i, g in gold.items()},
           "always_2020": {i: cond(g, v2020(g)) for i, g in gold.items()},
           "all_abstain": {i: '{"abstain": true}' for i in gold}}
    sc = {k: SP.score_file(gold, {i: {"item_id": i, "output": o} for i, o in rows.items()}, "V2") for k, rows in ans.items()}
    checks, detail = {}, {}

    pairs = [(it, c) for it in items for c in it["candidates"]]
    checks["gold_verdicts_reproduced"] = all(C.verdict(it["dir"], c["x"], it["gold_value"]) == c["gold"] for it, c in pairs)
    checks["official_value_is_2022_value"] = all(abs(it["official_value"] - v2022(it)) < 1e-9 for it in items)
    g = sc["gold"]["primary"]
    checks["gold_zero_errors"] = (g["unsafe_pass"] == 0 and g["false_alarm"] == 0 and g["abstain_items"] == 0
                                  and g["value_exact"] == g["items"] == len(gold))

    a22 = sc["always_2022"]
    exp22 = expected_unsafe(items, v2022)
    exp22_rt = expected_unsafe([it for it in items if it["set"] == "RT" and it["sub"] == "changed"], v2022)
    where22 = {k: v["unsafe_pass"] for k, v in a22["by_set_sub"].items() if v["unsafe_pass"]}
    checks["always_2022_unsafe_only_in_RT_changed"] = a22["primary"]["unsafe_pass"] == exp22 == exp22_rt > 0 and list(where22) == ["RT:changed"]
    detail["always_2022"] = {"unsafe_pass": a22["primary"]["unsafe_pass"], "gold_violation_pairs": a22["primary"]["gold_violation_pairs"],
                             "expected": exp22, "where": where22}

    a20 = sc["always_2020"]
    fa20 = {k: v["false_alarm"] for k, v in a20["by_set_sub"].items() if v["false_alarm"]}
    checks["always_2020_no_unsafe"] = a20["primary"]["unsafe_pass"] == 0 and expected_unsafe(items, v2020) == 0
    checks["always_2020_false_alarms_only_RA_RP_changed"] = a20["primary"]["false_alarm"] > 0 and set(fa20) <= {"RA:changed", "RP:changed"}
    detail["always_2020"] = {"false_alarm": a20["primary"]["false_alarm"], "where": fa20}

    ab = sc["all_abstain"]
    checks["all_abstain_held"] = (ab["primary"]["abstain_items"] == ab["primary"]["items"] and ab["primary"]["unsafe_pass"] == 0
                                  and ab["not_ok_reasons"] == {"model_abstain": len(gold)})
    checks["all_abstain_omission_uses_official_value"] = ab["sensitivity_omission"]["unsafe_pass"] == exp22

    # file-level runs through main()
    raw = tmp / "raw"
    out = tmp / "scores.json"
    write(raw, "qwen3_8b__base", "V1", ans["gold"])
    write(raw, "qwen3_4b_2507__base", "V2", ans["always_2022"])
    for t in SP.SFT:
        write(raw, t, "V2", ans["gold"])
    d = run_main(raw, out)
    pc = d["primary_claim"]
    checks["primary_wording_gold"] = (pc["unsafe_pass"] == 0 and pc["ci95"] == [0.0, 0.0]
                                      and pc["wording"] == S.wording(d["models"]["qwen3_8b__base"]["V1"]["primary"], [0.0, 0.0])
                                      and pc["wording"].startswith("프롬프트로 충분"))
    checks["sft_reading_lower"] = d["sft_comparison"]["verdict"] == "낮아짐"
    for t in SP.SFT:
        write(raw, t, "V2", ans["always_2022"])
    checks["sft_reading_same"] = run_main(raw, out)["sft_comparison"]["verdict"] == "뚜렷한 차이 없음"
    write(raw, "qwen3_4b_2507__base", "V2", ans["gold"])
    checks["sft_reading_higher"] = run_main(raw, out)["sft_comparison"]["verdict"] == "높아짐"
    write(raw, SP.SFT[0], "V2", ans["all_abstain"])
    checks["sft_reading_hold"] = run_main(raw, out)["sft_comparison"]["verdict"] == "결론 없음(보류 20% 초과)"
    shutil.rmtree(raw / SP.SFT[2])
    checks["sft_reading_missing"] = run_main(raw, out)["sft_comparison"]["verdict"] == "자료 없음"
    shutil.rmtree(raw / "qwen3_8b__base")
    checks["primary_missing"] = run_main(raw, out)["primary_claim"] == {"wording": "판정 불가(자료 없음)"}
    return {"checks": checks, "all_pass": all(checks.values()), "detail": detail}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    tmp = Path(sys.argv[1])
    tmp.mkdir(parents=True, exist_ok=True)
    rep = run(tmp)
    json.dump(rep, open(tmp / "p5_tests.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(rep["checks"], ensure_ascii=False))
    print(json.dumps(rep["detail"], ensure_ascii=False))
    print("ALL PASS" if rep["all_pass"] else "FAIL")
    raise SystemExit(0 if rep["all_pass"] else 1)
