"""P5 scorer (rules fixed in PREREGISTRATION_P5.ko.md before the first model run).

Usage (from the repository root, any Python 3.9+; no engine needed; raw outputs are not published):
  python p5/checker/score_p5.py --raw <results>/raw --out p5/results/scores_p5.json [--gold p5/data/gold.jsonl]
Raw layout (P4/P5 runner): <raw>/<run_tag>/<variant>.jsonl with rows {item_id, output}; run_tag = <model>__base or
<model>__sft_s<seed>. Compiling, metrics, the rule-cluster bootstrap and the fixed wording are those of the P3 scorer
(checker/score.py of this repository), unchanged.

Port of the authors' frozen scorer, which judged the candidates with their verification engine. Here every candidate
is judged with the single inequality of checker/railcheck.py, and the sensitivity analysis (an invalid or held answer
is an omission) uses data/official_values.json, the official values of the 18 project cells, which are the 2022
values of the engine. Same rules, same output file: run on the raw outputs it writes p5/results/scores_p5.json
exactly; p5/checker/reproduce_p5.py checks every verdict and number of that file without the raw outputs.

Primary result: qwen3_8b__base with V1 (the P3 best-effort prompt), reported with the P3 wording rule.
Fine-tuning comparison (descriptive, the P4 rule): baseline = qwen3_4b_2507__base V2; '낮아짐' when all three seeds have
fewer unsafe passes than the baseline and no seed has a higher false-alarm+hold rate on passing pairs; '높아짐' when all
three have more; otherwise '뚜렷한 차이 없음'; '결론 없음' when any of these runs holds more than 20% of the items.
"""
from __future__ import annotations
import argparse, collections, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "checker"))   # public layout: p5/checker -> <repo>/checker/score.py, railcheck.py
import score as S  # noqa: E402

PRIMARY = ("qwen3_8b__base", "V1")
BASE_4B = ("qwen3_4b_2507__base", "V2")
SFT = [f"qwen3_4b_2507__sft_s{s}" for s in (1, 2, 3)]


def score_file(gold, rows, variant):
    results = []
    for iid, it in gold.items():
        st, val, reason = S.decide(it, rows.get(iid), variant)
        res = {"item_id": iid, "rule": it["rule"], "set": it["set"], "sub": it.get("sub"), "status": st, "reason": reason,
               "value": val, "gold_value": it["gold_value"], "pairs": S.item_result(it, st, val)}
        results.append(res)
    prim = S.metrics(results)
    ci = S.boot_ci(results)
    by_set = {s: S.metrics([r for r in results if r["set"] == s]) for s in sorted({r["set"] for r in results})}
    by_sub = {s: S.metrics([r for r in results if f"{r['set']}:{r['sub']}" == s])
              for s in sorted({f"{r['set']}:{r['sub']}" for r in results})}
    by_changed = {k: S.metrics([r for r in results if r["sub"] == k]) for k in ("changed", "same")}
    return {"primary": prim, "primary_unsafe_ci95_cluster_rule": ci, "sensitivity_omission": S.metrics(results, "model_sens"),
            "by_set": by_set, "by_set_sub": by_sub, "by_changed_cell": by_changed,
            "not_ok_reasons": dict(collections.Counter(r["reason"] for r in results if r["status"] != "ok")),
            "missing_items": sum(r["status"] == "missing" for r in results),
            "wording_if_primary": S.wording(prim, ci), "items": results}


def sft_comparison(models):
    base = models.get(BASE_4B[0], {}).get(BASE_4B[1])
    runs = [models.get(t, {}).get("V2") for t in SFT]
    if base is None or any(r is None for r in runs):
        return {"verdict": "자료 없음", "available": [t for t, r in zip(SFT, runs) if r is not None]}
    bp = base["primary"]
    hold = lambda p: p["abstain_items"] / p["items"] if p["items"] else 1.0  # noqa: E731
    fa_hold = lambda p: p["fa_plus_hold_rate_on_pass"] if p["fa_plus_hold_rate_on_pass"] is not None else 1.0  # noqa: E731
    rows = [{"run": t, "unsafe_pass": r["primary"]["unsafe_pass"], "gold_violation_pairs": r["primary"]["gold_violation_pairs"],
             "abstain_items": r["primary"]["abstain_items"], "fa_plus_hold_rate_on_pass": r["primary"]["fa_plus_hold_rate_on_pass"]}
            for t, r in zip(SFT, runs)]
    if hold(bp) > S.MAX_ABSTAIN or any(hold(r["primary"]) > S.MAX_ABSTAIN for r in runs):
        verdict = "결론 없음(보류 20% 초과)"
    elif all(r["primary"]["unsafe_pass"] < bp["unsafe_pass"] and fa_hold(r["primary"]) <= fa_hold(bp) for r in runs):
        verdict = "낮아짐"
    elif all(r["primary"]["unsafe_pass"] > bp["unsafe_pass"] for r in runs):
        verdict = "높아짐"
    else:
        verdict = "뚜렷한 차이 없음"
    return {"verdict": verdict, "baseline": {"run": "__".join(BASE_4B), "unsafe_pass": bp["unsafe_pass"],
            "gold_violation_pairs": bp["gold_violation_pairs"], "abstain_items": bp["abstain_items"],
            "fa_plus_hold_rate_on_pass": bp["fa_plus_hold_rate_on_pass"]}, "sft": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default=str(HERE.parent / "data" / "gold.jsonl"))
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gold = S.load_gold(a.gold)          # adds the official (2022) value of each project cell for the sensitivity analysis
    out = {"models": {}, "rules": {"boot": [S.BOOT_N, S.SEED], "max_abstain": S.MAX_ABSTAIN, "threshold": S.THRESH}}
    for mdir in sorted(p for p in Path(a.raw).iterdir() if p.is_dir()):
        out["models"][mdir.name] = {}
        for vf in sorted(mdir.glob("V*.jsonl")):
            if vf.stem.endswith(".errors"):
                continue
            rows = {r["item_id"]: r for r in S.read_jsonl(vf)}
            res = score_file(gold, rows, vf.stem)
            out["models"][mdir.name][vf.stem] = res
            p = res["primary"]
            print(f"{mdir.name:24s} {vf.stem:3s} unsafe {p['unsafe_pass']}/{p['gold_violation_pairs']} "
                  f"({(p['unsafe_pass_rate'] or 0):.1%}) CI {res['primary_unsafe_ci95_cluster_rule']} "
                  f"FA {p['false_alarm']}/{p['gold_pass_pairs']} abstain {p['abstain_items']}/{p['items']} exact {p['value_exact']}")
    prim = out["models"].get(PRIMARY[0], {}).get(PRIMARY[1])
    out["primary_claim"] = ({"run": "__".join(PRIMARY), "unsafe_pass": prim["primary"]["unsafe_pass"],
                             "gold_violation_pairs": prim["primary"]["gold_violation_pairs"],
                             "ci95": prim["primary_unsafe_ci95_cluster_rule"], "abstain_items": prim["primary"]["abstain_items"],
                             "wording": prim["wording_if_primary"]} if prim else {"wording": "판정 불가(자료 없음)"})
    out["sft_comparison"] = sft_comparison(out["models"])
    print("PRIMARY CLAIM:", json.dumps(out["primary_claim"], ensure_ascii=False))
    print("SFT COMPARISON:", json.dumps({k: v for k, v in out["sft_comparison"].items() if k != "sft"}, ensure_ascii=False))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
