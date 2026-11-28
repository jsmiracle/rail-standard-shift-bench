"""P6 scorer (rules fixed in PREREGISTRATION_P6.ko.md before the first model run; amendment 1 left the scorer unchanged).

Usage (from the repository root, any Python 3.9+; no engine needed; raw outputs and reward-learning logs are not published):
  python p6/checker/score_p6.py --results <p6 results>/results --out p6/results/scores_p6.json
         [--p5_scores p5/results/scores_p5.json | --p5_raw <p5 results>/results/raw]
Inputs: <results>/grpo/grpo_s<seed>_*.json (reward-learning logs), <results>/raw/p6test__sft_s<seed>/V2.jsonl (format-test
before), <results>/raw/p6test__grpo_s<seed>/V2.jsonl (format-test after), <results>/raw/p5__grpo_s<seed>/V2.jsonl (P5 after);
P5 before = the P5 run's qwen3_4b_2507__sft_s<seed>/V2 (same prompts file, same adapters, greedy decoding). The frozen scorer
read P5 before from the P5 raw outputs (--p5_raw, still possible); by default this copy takes the compiled status and value
of every item from the published P5 records (p5/results/scores_p5.json) and judges them again, which gives the same result.
Gold: p6/data/test_p6_gold.jsonl and p5/data/gold.jsonl. Compiling, verdicts and metrics: the P3 scorer of this repository
(checker/score.py, checker/railcheck.py) in place of the authors' verification engine; same rules, same output file.

Question 1 (learning signal), per seed: '학습 신호 있음' when the run finished and made at least MIN_UPDATES updates,
'학습 신호 부족' when it finished with fewer, '실행 실패' when it did not finish.
Question 2 (effect, descriptive), per evaluation set (format-test, P5), the P4/P5 rule with the same seed's fine-tuned
adapter as the baseline of each seed: '낮아짐' when all three seeds have fewer unsafe passes after reward learning than
before and no seed has a higher false-alarm+hold rate on passing pairs; '높아짐' when all three have more; otherwise
'뚜렷한 차이 없음'; '결론 없음' when any before or after run holds more than 20% of the items; '자료 없음' when a seed is missing.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "checker"))   # public layout: p6/checker -> <repo>/checker/score.py, railcheck.py
import score as S  # noqa: E402

SEEDS = (1, 2, 3)
MIN_UPDATES = 24          # 20% of the registered max_groups (120)


def score_decisions(gold, decide):
    results = []
    for iid, it in gold.items():
        st, val, reason = decide(iid, it)
        results.append({"item_id": iid, "rule": it["rule"], "set": it["set"], "sub": it.get("sub"), "status": st, "reason": reason,
                        "value": val, "gold_value": it["gold_value"], "pairs": S.item_result(it, st, val)})
    by_sub = {k: S.metrics([r for r in results if f"{r['set']}:{r['sub']}" == k]) for k in sorted({f"{r['set']}:{r['sub']}" for r in results})}
    return {"primary": S.metrics(results), "sensitivity_omission": S.metrics(results, "model_sens"), "by_set_sub": by_sub,
            "missing_items": sum(r["status"] == "missing" for r in results), "items": results}


def score_rows(gold, rows):
    return score_decisions(gold, lambda iid, it: S.decide(it, rows.get(iid), "V2"))


def score_records(gold, records):
    """Published per-item records: their compiled status, value and reason, judged again."""
    return score_decisions(gold, lambda iid, it: records.get(iid, ("missing", None, "no_output")))


def read_rows(p):
    if not p.is_file():
        return None
    return {r["item_id"]: r for r in S.read_jsonl(p)}


def reading(before, after):
    if any(b is None for b in before) or any(a is None for a in after):
        return "자료 없음"
    hold = lambda m: m["abstain_items"] / m["items"] if m["items"] else 1.0           # noqa: E731
    fah = lambda m: m["fa_plus_hold_rate_on_pass"] if m["fa_plus_hold_rate_on_pass"] is not None else 1.0  # noqa: E731
    if any(hold(m) > S.MAX_ABSTAIN for m in before + after):
        return "결론 없음(보류 20% 초과)"
    if all(a["unsafe_pass"] < b["unsafe_pass"] for a, b in zip(after, before)) and all(fah(a) <= fah(b) for a, b in zip(after, before)):
        return "낮아짐"
    if all(a["unsafe_pass"] > b["unsafe_pass"] for a, b in zip(after, before)):
        return "높아짐"
    return "뚜렷한 차이 없음"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--p5_scores", default=str(ROOT / "p5" / "results" / "scores_p5.json"))
    src.add_argument("--p5_raw", default=None)
    ap.add_argument("--gold_test", default=str(HERE.parent / "data" / "test_p6_gold.jsonl"))
    ap.add_argument("--gold_p5", default=str(ROOT / "p5" / "data" / "gold.jsonl"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = Path(a.results)
    g_test = S.load_gold(a.gold_test)   # load_gold adds the official value of each cell (omission analysis)
    g_p5 = S.load_gold(a.gold_p5)
    out = {"rules": {"min_updates": MIN_UPDATES, "max_abstain": S.MAX_ABSTAIN}, "q1": {}, "q2": {}}

    for s in SEEDS:
        logs = sorted((R / "grpo").glob(f"grpo_s{s}_*.json"))
        fin = [json.load(open(p, encoding="utf-8")) for p in logs]
        fin = [l for l in fin if l.get("finished") and l.get("reportable")]
        if not fin:
            out["q1"][f"s{s}"] = {"reading": "실행 실패" if logs else "자료 없음"}
            continue
        L = fin[-1]; sm = L["summary"]
        out["q1"][f"s{s}"] = {"reading": "학습 신호 있음" if sm["updates"] >= MIN_UPDATES else "학습 신호 부족",
                              "groups_sampled": sm["groups_sampled"], "groups_with_variance": sm["groups_with_variance"],
                              "updates": sm["updates"], "share_zero_variance": sm["share_zero_variance"], "passes_done": sm["passes_done"],
                              "by_pass": sm["by_pass"], "pass1_mean_reward_first_half": sm["pass1_mean_reward_first_half"],
                              "pass1_mean_reward_second_half": sm["pass1_mean_reward_second_half"],
                              "pass1_mean_reward_by_set": sm["pass1_mean_reward_by_set"], "end_reason": L.get("end_reason"),
                              "wall_minutes": round(L.get("wall_seconds", 0) / 60, 1), "start_adapter_sha256": L["start_adapter"]["sha256"],
                              "saved_adapter": L.get("saved_adapter"), "prereg_commit": L.get("prereg_commit")}

    def from_raw(gold, path):
        rows = read_rows(path)
        return score_rows(gold, rows) if rows is not None else None

    p5_records = None if a.p5_raw else json.load(open(a.p5_scores, encoding="utf-8"))

    def p5_before(s):
        tag = f"qwen3_4b_2507__sft_s{s}"
        if a.p5_raw:
            return from_raw(g_p5, Path(a.p5_raw) / tag / "V2.jsonl")
        rec = p5_records["models"].get(tag, {}).get("V2")
        return score_records(g_p5, {r["item_id"]: (r["status"], r["value"], r["reason"]) for r in rec["items"]}) if rec else None

    sets = {"format_test": (lambda s: from_raw(g_test, R / "raw" / f"p6test__sft_s{s}" / "V2.jsonl"),
                            lambda s: from_raw(g_test, R / "raw" / f"p6test__grpo_s{s}" / "V2.jsonl")),
            "p5": (p5_before, lambda s: from_raw(g_p5, R / "raw" / f"p5__grpo_s{s}" / "V2.jsonl"))}
    for name, (before_of, after_of) in sets.items():
        per_seed, before, after = {}, [], []
        for s in SEEDS:
            mb, ma = before_of(s), after_of(s)
            before.append(mb["primary"] if mb else None); after.append(ma["primary"] if ma else None)
            per_seed[f"s{s}"] = {"before": mb, "after": ma}
        out["q2"][name] = {"reading": reading(before, after),
                           "table": [{"seed": s, "before": b, "after": x} for s, b, x in zip(SEEDS, before, after)],
                           "per_seed": per_seed}
        line = ", ".join(f"s{s} {b['unsafe_pass'] if b else '-'}→{x['unsafe_pass'] if x else '-'}" for s, b, x in zip(SEEDS, before, after))
        print(f"{name}: unsafe passes before→after {line}; reading {out['q2'][name]['reading']}")
    print("Q1:", json.dumps({k: (v["reading"], v.get("updates")) for k, v in out["q1"].items()}, ensure_ascii=False))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
