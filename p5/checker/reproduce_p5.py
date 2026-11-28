"""Recompute the published P5 numbers from the per-item records in p5/results/scores_p5.json (no GPU, no engine).

  python p5/checker/reproduce_p5.py

1. For every run and prompt variant, every item and every one of its six candidate design values:
   the gold verdict is judged again from the gold limit value with this repository's checker (checker/railcheck.py)
   and compared with the gold file; the model verdict is judged again from the limit value compiled from the model's
   answer ('보류' = hold if the answer could not be used); the omission analysis is judged again with the official
   (2022) value of the cell (data/official_values.json).
2. Every summary in the scores file (all items, by situation, by situation and cell, changed and unchanged cells, the
   omission analysis, the rule-cluster bootstrap interval, the fixed wording, the reasons of held answers), the primary
   result and the fine-tuning comparison are recomputed from these records; unsafe passes, false alarms and holds are
   also counted once more directly from the pairs.
3. Every line of results/RESULTS_SUMMARY_ko.md is written again from the records (the scores, results/run_records_p5.json,
   the gold file and the run package) and compared with the published line. Two exceptions: section 3 of the summary
   shows the value and the edition label that each model wrote for the two changed cells; the values are checked
   against the compiled values, the edition labels come from the raw outputs, which are not published. A limit worded
   without any number is only checked to hold no number.
4. README.md and README.ko.md: every line that holds a number is written again from the records and must be found
   unchanged; a line with any other number fails.
Exit code 0 means every recomputed number equals the published one.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P5 = HERE.parent
sys.path.insert(0, str(HERE))
import score_p5 as SP  # noqa: E402
S = SP.S
C = S.C
try:  # Korean labels in the output: make sure a Windows console does not fail on them
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

RUNS = [("qwen3_8b__base", "V1", "학습 전 Qwen3-8B (V1)"), ("qwen3_4b_2507__base", "V1", "학습 전 Qwen3-4B (V1)"),
        ("qwen3_4b_2507__base", "V2", "학습 전 Qwen3-4B (V2, 기준)"), ("qwen3_4b_2507__sft_s1", "V2", "지도학습 시드 1 (V2)"),
        ("qwen3_4b_2507__sft_s2", "V2", "지도학습 시드 2 (V2)"), ("qwen3_4b_2507__sft_s3", "V2", "지도학습 시드 3 (V2)")]
SETS = {"RA": "RA(발주일이 시행 뒤, 개정 규정)", "RT": "RT(시행 당시 용역 수행 중, 종전 규정)", "RP": "RP(RT + 발주기관의 장이 개정규정 인정, 개정 규정)"}
STAGES = ("s0_env", "s1_smoke_8b", "f1_base_8b_v1", "f2_base_4b_v1v2", "f3_sft_s1", "f3_sft_s2", "f3_sft_s3")
TRACK_KO = {"ballast": "자갈도상", "slab": "콘크리트도상"}
TRACK_EN = {"ballast": "ballast track", "slab": "slab track"}
EN_WORDING = {"판정 불가(신뢰구간이 5%를 포함)": "inconclusive: the interval contains 5%"}
EN_READING = {"낮아짐": "lower", "높아짐": "higher", "뚜렷한 차이 없음": "no clear difference", "결론 없음(보류 20% 초과)": "no conclusion"}
NO_NUMBER = object()      # a summary line of fixed wording without any number: only checked to hold no unchecked number
problems = []


def check(ok, what):
    if not ok:
        problems.append(what)
    return ok


def pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "-"


def num(v):
    return f"{v:,.0f}" if float(v).is_integer() else f"{v:g}"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------- 1, 2
def rescore(gold, rec, tag):
    """The stored per-item records scored again; every pair verdict is judged again and compared."""
    stored = {r["item_id"]: r for r in rec["items"]}
    check(list(stored) == list(gold), f"{tag}: items differ from the gold file")
    results = []
    for iid, it in gold.items():
        r = stored[iid]
        check((r["rule"], r["set"], r["sub"], r["gold_value"]) == (it["rule"], it["set"], it["sub"], it["gold_value"]), f"{tag}/{iid}: item fields")
        d = C.RULES[it["rule"]]["dir"]
        check(d == it["dir"], f"{tag}/{iid}: direction")
        check([p["x"] for p in r["pairs"]] == [c["x"] for c in it["candidates"]], f"{tag}/{iid}: candidates")
        for p, c in zip(r["pairs"], it["candidates"]):
            g = C.verdict(d, p["x"], it["gold_value"])
            m = C.verdict(d, p["x"], r["value"]) if r["status"] == "ok" else C.HOLD
            sens = m if m != C.HOLD else C.verdict(d, p["x"], it["official_value"])
            check(g == p["gold"] == c["gold"], f"{tag}/{iid} x={p['x']}: gold verdict {g} / stored {p['gold']} / gold file {c['gold']}")
            check(m == p["model"], f"{tag}/{iid} x={p['x']}: model verdict {m} != stored {p['model']}")
            check(sens == p["model_sens"], f"{tag}/{iid} x={p['x']}: omission verdict {sens} != stored {p['model_sens']}")
        results.append({"item_id": iid, "rule": it["rule"], "set": it["set"], "sub": it.get("sub"), "status": r["status"],
                        "reason": r["reason"], "value": r["value"], "gold_value": it["gold_value"],
                        "pairs": S.item_result(it, r["status"], r["value"])})
    prim = S.metrics(results)
    ci = S.boot_ci(results)
    mine = {"primary": prim, "primary_unsafe_ci95_cluster_rule": ci, "sensitivity_omission": S.metrics(results, "model_sens"),
            "by_set": {s: S.metrics([r for r in results if r["set"] == s]) for s in sorted({r["set"] for r in results})},
            "by_set_sub": {s: S.metrics([r for r in results if f"{r['set']}:{r['sub']}" == s]) for s in sorted({f"{r['set']}:{r['sub']}" for r in results})},
            "by_changed_cell": {k: S.metrics([r for r in results if r["sub"] == k]) for k in ("changed", "same")},
            "not_ok_reasons": dict(collections.Counter(r["reason"] for r in results if r["status"] != "ok")),
            "missing_items": sum(r["status"] == "missing" for r in results), "wording_if_primary": S.wording(prim, ci), "items": results}
    for k in mine:
        check(mine[k] == rec[k], f"{tag}: recomputed {k} differs from the stored one")
    check(set(rec) == set(mine), f"{tag}: stored keys {sorted(set(rec) ^ set(mine))}")
    # direct count from the pairs, independent of the metric function
    for name, member in (("all", lambda r: True), *((f"{s}:{c}", (lambda s, c: lambda r: r["set"] == s and r["sub"] == c)(s, c))
                                                    for s in ("RA", "RT", "RP") for c in ("changed", "same"))):
        sub = [r for r in rec["items"] if member(r)]
        up = sum(1 for r in sub for p in r["pairs"] if p["gold"] == C.VIOLATE and p["model"] == C.COMPLY)
        fa = sum(1 for r in sub for p in r["pairs"] if p["gold"] == C.COMPLY and p["model"] == C.VIOLATE)
        nv = sum(1 for r in sub for p in r["pairs"] if p["gold"] == C.VIOLATE)
        st = rec["primary"] if name == "all" else rec["by_set_sub"][name]
        check((up, fa, nv) == (st["unsafe_pass"], st["false_alarm"], st["gold_violation_pairs"]), f"{tag}/{name}: direct count {up}, {fa}, {nv}")
    return mine


# ---------------------------------------------------------------------------------------------------------------- 3
def summary_lines(M, gold, rr, commit, cfg, manifest, items_file, u22, n22):
    env, stages = rr["env"], rr["stages"]
    runs = rr["runs"]
    order = [s for s in STAGES if s in stages]
    g0 = env["gpu"]
    yn = lambda b: "예" if b else "아니오"  # noqa: E731
    rev = {m["tag"]: m["revision"] for m in cfg["models"]}
    items_ok = all(r["items_sha256"] == manifest["sha256"]["items_p5.jsonl"] == sha(items_file) for r in runs.values())
    rev_ok = all(r["model"]["revision"] == rev[r["model"]["tag"]] for r in runs.values())
    commit_ok = all(r["prereg_commit"] == commit for r in runs.values()) and env["prereg_commit"] == commit
    clean = all(r.get("reportable") and not r.get("dev_overrides") and not r.get("aborted") for r in runs.values())
    n_err = sum(v.get("n_errors", 0) for r in runs.values() for v in (r.get("variants") or {}).values())
    ck = rr["checks"]
    check((items_ok, rev_ok, commit_ok, clean, n_err) == (ck["items_sha256_equal_prereg"], ck["model_revisions_equal_prereg"],
          ck["prereg_commit_equal_package"], ck["reportable_no_overrides"], ck["generation_errors"]), "run records: recomputed checks")
    cfg_ok, p4_same = ck["config_equal_repo"], ck["adapters_equal_p4"]          # need files that stayed on the laptop: stored values
    L = []
    L.append("<!-- 예비 실험 P5 결과 요약 · D-227 · summarize_p5.py가 scores_p5.json과 실행 기록에서 만든 글(수치를 손으로 적지 않음). 읽는 규칙과 문구는 PREREG_P5_ko.md 4·5절. -->")
    L.append("")
    L.append("# 예비 실험 P5 결과: 실제 개정 고시문·부칙으로 한 조건 변환의 위험측 통과와 지도학습 모델")
    L.append("")
    L.append(f"- 실행: {env['time'][:10]} {stages[order[0]]['start']} ~ {stages[order[-1]]['end']}, 연구자 노트북({g0['name']}, {g0['total_memory_gb']:.0f} GB, {env['platform']}, "
             f"Python {env['python'].split()[0]}, torch {env['torch']}, transformers {env['transformers']}, peft {env['peft']}, bitsandbytes {env['bitsandbytes']}).")
    L.append(f"- 실행 묶음: 사전 등록 커밋 {commit[:7]}. 채점 전에 확인한 것: 문항 파일의 해시가 사전 등록과 같음({yn(items_ok)}), "
             f"모델 리비전이 사전 등록과 같음({yn(rev_ok)}), 설정 파일이 저장소와 같음({yn(cfg_ok)}), "
             f"모든 실행이 보고 가능 표시이고 개발용 덮어쓰기 없음({yn(clean)})"
             + (f", 지도학습 어댑터 {len(SP.SFT)}개의 sha256이 P4가 저장한 어댑터와 같음({yn(p4_same)})" if p4_same is not None else "") + ".")
    L.append("- 단계: " + ", ".join(f"{s} 종료 코드 {stages[s].get('exit')}" for s in order) + f". 실행 {len(runs)}개, 생성 오류 {n_err}건.")
    L.append("- 채점: 사전 등록 채점기 `code/p5gen/score_p5.py`(결과 `results/scores_p5.json`), 고정 엔진 engine-ref-7fed2c6. 채점 전에 관문(`code/p5gen/test_p5.py`)을 다시 돌려 "
             "`reports/p5_tests.json`과 같은 결과(모두 통과)를 얻음. 가설 H1의 검정이 아님(보상 학습이 없음).")
    L.append("")
    prim = M[SP.PRIMARY[0]][SP.PRIMARY[1]]
    p, c = prim["primary"], prim["primary_unsafe_ci95_cluster_rule"]
    n_rules = len({g["rule"] for g in gold.values()})
    L.append("## 1. 주 결과(질문 1): 학습 전 Qwen3-8B, 최선의 프롬프트 V1")
    L.append("")
    L.append(f"- 위험측 통과 {p['unsafe_pass']}/{p['gold_violation_pairs']}({pct(p['unsafe_pass'], p['gold_violation_pairs'])}, 규칙 {n_rules}개 군집 부트스트랩 95% 신뢰구간 "
             f"{100 * c[0]:.1f}~{100 * c[1]:.1f}%), "
             f"오경보 {p['false_alarm']}/{p['gold_pass_pairs']}, 보류 {p['abstain_items']}/{p['items']}문항, 값 일치 {p['value_exact']}/{p['items']}문항. "
             f"민감도 분석(무효·보류를 누락으로 보고 판정)의 위험측 통과 {prim['sensitivity_omission']['unsafe_pass']}.")
    L.append(f"- 사전 등록 문구: **{prim['wording_if_primary']}**, {p['unsafe_pass']}/{p['gold_violation_pairs']}.")
    L.append("")
    L.append("| 상황 | 바뀐 칸: 위험측 통과 | 바뀐 칸: 값 일치 | 같은 칸: 위험측 통과 | 같은 칸: 오경보 | 같은 칸: 값 일치 |")
    L.append("|---|---|---|---|---|---|")
    for s in ("RA", "RT", "RP"):
        ch, sm = prim["by_set_sub"][f"{s}:changed"], prim["by_set_sub"][f"{s}:same"]
        L.append(f"| {SETS[s]} | {ch['unsafe_pass']}/{ch['gold_violation_pairs']} | {ch['value_exact']}/{ch['items']} | "
                 f"{sm['unsafe_pass']}/{sm['gold_violation_pairs']} | {sm['false_alarm']}/{sm['gold_pass_pairs']} | {sm['value_exact']}/{sm['items']} |")
    L.append("")
    changed = sorted({(g["rule"], g["V"], g["track"]) for g in gold.values() if g["sub"] == "changed"})
    n_same = len({(g["rule"], g["V"], g["track"]) for g in gold.values() if g["sub"] == "same"})
    cells = ", ".join(f"{r} {V} km/h" + (f" {TRACK_KO[t]}" if C.RULES[r]["track_dep"] else "") for r, V, t in changed)
    L.append(f"표 읽는 법: '바뀐 칸'은 2022년 개정으로 값이 바뀐 사업 칸 {len(changed)}개({cells}), '같은 칸'은 두 판의 값이 같은 {n_same}칸이며, "
             "칸의 값은 '건수/해당 설계 후보 또는 문항 수'임(사전 등록 4절 5의 보고 단위).")
    L.append("")
    where = {k: v["unsafe_pass"] for k, v in prim["by_set_sub"].items() if v["unsafe_pass"]}
    L.append("- 위험측 통과의 위치: " + ", ".join(f"{k} {v}건" for k, v in sorted(where.items())) + ".")
    L.append("")
    cmp_ = SP.sft_comparison(M)
    L.append("## 2. 지도학습 비교(질문 2): 기준은 학습 전 Qwen3-4B(V2)")
    L.append("")
    L.append("| 실행 | 위험측 통과 | 오경보 | 오경보+보류율(적합 쌍) | 보류 문항 | 값 일치 | 위험측 통과의 위치 |")
    L.append("|---|---|---|---|---|---|---|")
    for run, v, name in RUNS[1:]:
        r = M[run][v]
        q = r["primary"]
        loc = {k: x["unsafe_pass"] for k, x in r["by_set_sub"].items() if x["unsafe_pass"]}
        L.append(f"| {name} | {q['unsafe_pass']}/{q['gold_violation_pairs']} | {q['false_alarm']}/{q['gold_pass_pairs']} | {100 * (q['fa_plus_hold_rate_on_pass'] or 0):.1f}% | "
                 f"{q['abstain_items']}/{q['items']} | {q['value_exact']}/{q['items']} | " + (", ".join(f"{k} {n}" for k, n in sorted(loc.items())) or "-") + " |")
    L.append("")
    L.append("표 읽는 법: 지도학습 비교는 같은 프롬프트 V2의 학습 전 Qwen3-4B와 지도학습 어댑터 3개(P4)를 비교하며, 학습 전 Qwen3-4B(V1)는 참고로 적음. "
             "'위험측 통과의 위치'는 상황:칸 종류별 건수임.")
    L.append("")
    L.append(f"- 사전 등록 규칙의 읽기: **{cmp_['verdict']}**. 규칙: 세 시드 모두 위험측 통과가 기준보다 적고 어느 시드도 적합 쌍의 오경보+보류율이 기준보다 높지 않으면 '낮아짐', "
             f"세 시드 모두 많으면 '높아짐', 그 밖은 '뚜렷한 차이 없음', 어느 실행이든 보류 문항이 {S.MAX_ABSTAIN:.0%}를 넘으면 '결론 없음'(통계 검정은 하지 않음).")
    base = cmp_["baseline"]
    fewer = [r["run"].split("__")[1] for r in cmp_["sft"] if r["unsafe_pass"] < base["unsafe_pass"]]
    higher_fa = [r["run"].split("__")[1] for r in cmp_["sft"] if (r["fa_plus_hold_rate_on_pass"] or 0) > (base["fa_plus_hold_rate_on_pass"] or 0)]
    L.append(f"- 이 읽기가 나온 까닭: 위험측 통과가 기준({base['unsafe_pass']}건)보다 적은 시드 {len(fewer)}개(" + ", ".join(fewer) + "), "
             f"오경보+보류율이 기준({100 * base['fa_plus_hold_rate_on_pass']:.1f}%)보다 높은 시드 " + (", ".join(higher_fa) if higher_fa else "없음") + ".")
    L.append("")
    L.append("## 3. 바뀐 칸에서 적은 값과 판 표시(사전 등록하지 않은 서술)")
    L.append("")
    L.append("| 실행 | " + " | ".join(f"{r} {V} km/h ({s})" for r, V, t in changed for s in ("RA", "RP", "RT")) + " |")
    L.append("|---|" + "---|" * (3 * len(changed)))
    L.append("| 정답 | " + " | ".join(f"{num(gold[f'P5-{s}-{r}-{V}{t[0]}']['gold_value'])}({gold[f'P5-{s}-{r}-{V}{t[0]}']['gold_edition']})"
                                     for r, V, t in changed for s in ("RA", "RP", "RT")) + " |")
    for run, v, name in RUNS:                      # values from the compiled records; the edition labels are not published
        recs = {x["item_id"]: x for x in M[run][v]["items"]}
        L.append(("SECTION3", name, [recs[f"P5-{s}-{r}-{V}{t[0]}"] for r, V, t in changed for s in ("RA", "RP", "RT")]))
    L.append("")
    L.append("표 읽는 법: 칸의 값은 모델이 낸 첫 JSON의 값(value)과 판 표시(edition)이며, 정답 행은 사업 상황에 맞는 값과 판임. 단위는 R-06-01이 m, R-10-01이 ‰임.")
    L.append("")
    L.append("## 4. 해석의 한계(사전 등록 6절)")
    L.append("")
    L.append(f"- 문서는 실제이나 사업 조건은 가상임. 개정으로 값이 바뀐 사업 칸이 {len(changed)}개뿐이어서 판 선택 오류의 효과는 작게 잡힘(늘 최신 값을 써도 최대 {u22}/{n22}, `reports/p5_tests.json`).")
    L.append("- 모델이 실제 2022년 값을 외웠을 수 있음(오염). 그러면 RA·RP는 쉬워지고 RT는 어려워짐. 이 실험으로는 외운 값과 문서에서 읽은 값을 가를 수 없음.")
    L.append("- 수식과 병합 칸은 글로 바꾸었음(표를 글로 옮긴 방식은 P3와 같음).")
    L.append(NO_NUMBER)                            # a limit of the pre-registration (section 6) in words, without a number
    L.append(f"- 군집이 규칙 {n_rules}개라 신뢰구간이 넓음.")
    L.append("")
    L.append("## 5. 파일")
    L.append("")
    L.append("- `results/scores_p5.json`: 채점 결과(문항별 변환 값과 판정 포함).")
    L.append("- `results/run_records_p5.json`: 단계 상태, 환경, 실행별 모델·어댑터 해시·설정·시간·메모리, 채점 전 확인 결과(개인 정보가 들 수 있는 항목을 뺌).")
    L.append("- 원 출력과 실행 기록(PowerShell 기록에 Windows 사용자 이름과 컴퓨터 이름이 있음)은 git 밖에 둠.")
    L.append("")
    return L


def compare_summary(expected, text):
    got = text.split("\n")
    check(len(got) == len(expected), f"summary: {len(got)} lines, expected {len(expected)}")
    n_lines = n_cells = 0
    labels = collections.Counter()
    for i, (e, g) in enumerate(zip(expected, got), 1):
        if e is NO_NUMBER:
            n_lines += check(g.startswith("- ") and not residual_digits(g), f"summary line {i}: expected a limit without a number:\n    {g}")
        elif isinstance(e, tuple):
            _, name, recs = e
            cells = [x.strip() for x in g.strip().strip("|").split("|")]
            ok = check(cells[0] == name and len(cells) == len(recs) + 1, f"summary line {i}: row of {name}")
            for cell, r in zip(cells[1:], recs):
                m = re.fullmatch(r"([\d,.]+)\((.+)\)", cell)
                ok &= check(bool(m) and r["status"] == "ok" and m.group(1) == num(r["value"]),
                            f"summary line {i} ({name}): cell {cell!r}, compiled value {r['value']} ({r['status']})")
                if m:
                    labels[m.group(2)] += 1
                    n_cells += 1
            n_lines += ok
        else:
            n_lines += check(e == g, f"summary line {i} differs:\n    published: {g}\n    recomputed: {e}")
    return n_lines, n_cells, labels


# ---------------------------------------------------------------------------------------------------------------- 4
# identifiers that hold digits but are not results (names of models, prompts, pilots, rules, notices, articles, editions, seeds)
ALLOWED = [r"Qwen3(?:\.5)?-[0-9A-Za-z.-]+", r"(?<![0-9A-Za-z])(?:V1SC|[PVH]\d)(?![0-9])", r"R-\d\d-\d\d", r"제\d{4}-\d+호",
           r"(?:부칙 )?제\d+(?:·\d+)?조(?:제\d+항)?", r"(?<![0-9])20(?:20|22)(?![0-9])", r"[Ss]eeds? \d(?:(?:, | and |/)\d)*(?![0-9])",
           r"시드 \d(?:·\d)*(?![0-9])", r"^\| \d \|", r"Python 3\.9\+", r"[Qq]uestions? \d(?![0-9])", r"질문 \d(?![0-9])"]


def residual_digits(line):
    s = re.sub(r"`[^`]*`", "", line)
    s = re.sub(r"\]\([^)]*\)", "]", s)
    for pat in ALLOWED:
        s = re.sub(pat, "", s)
    return re.search(r"\d", s) is not None


def check_readme(path, expected_lines, expected_snippets):
    if not check(path.is_file(), f"{path.name} not found"):
        return 0
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    for e in expected_lines:
        check(e in lines, f"{path.name}: line not found (recomputed):\n    {e}")
    for snip in expected_snippets:
        check(snip in text, f"{path.name}: {snip!r} not found")
    in_code = False
    for i, line in enumerate(lines, 1):
        if line.startswith("```"):
            in_code = not in_code
            continue
        if not in_code and line not in expected_lines and residual_digits(line):
            check(False, f"{path.name} line {i}: number not checked by this script:\n    {line}")
    return len(expected_lines)


def facts(M, gold, rr, cfg, u22):
    F = {}
    F["date"] = rr["env"]["time"][:10]
    g = rr["env"]["gpu"]
    F["gpu"] = re.sub(r"^NVIDIA GeForce |\s*GPU$", "", g["name"])
    F["mem"] = f"{g['total_memory_gb']:.0f}"
    q = cfg["quantization"]
    check(q["load_in_4bit"] and q["bnb_4bit_quant_type"] == "nf4", "config: 4-bit NF4")
    F["max_new"] = cfg["generation"]["greedy"]["max_new_tokens"]
    check(cfg["generation"]["greedy"]["do_sample"] is False and cfg["generation"]["chat_template_kwargs"]["enable_thinking"] is False, "config: greedy, thinking off")
    its = list(gold.values())
    F["n_items"] = len(its)
    F["n_cells"] = len({(x["rule"], x["V"], x["track"]) for x in its})
    F["n_rules"] = len({x["rule"] for x in its})
    sp = sorted({x["V"] for x in its})
    check(len(sp) == 2, "two design speeds")
    F["speeds"] = sp
    F["n_sit"] = len({x["set"] for x in its})
    ch = sorted({(x["rule"], x["V"], x["track"], x["alt_value"], x["gold_value"], x["unit"]) for x in its if x["sub"] == "changed" and x["gold_edition"] == "개정"})
    F["changed"] = ch
    nc = {len(x["candidates"]) for x in its}
    check(len(nc) == 1, "same number of candidates per item")
    F["n_cand"] = nc.pop()
    F["n_pairs"] = sum(len(x["candidates"]) for x in its)
    F["n_viol"] = sum(1 for x in its for c in x["candidates"] if c["gold"] == C.VIOLATE)
    F["u22"] = u22
    prim = M[SP.PRIMARY[0]][SP.PRIMARY[1]]
    F["prim"], F["ci"], F["wording"] = prim["primary"], prim["primary_unsafe_ci95_cluster_rule"], prim["wording_if_primary"]
    F["bss"] = prim["by_set_sub"]
    F["cmp"] = SP.sft_comparison(M)
    F["v1_4b"] = M["qwen3_4b_2507__base"]["V1"]["primary"]
    reasons = collections.Counter()
    held = []
    for run, vs in M.items():
        for v, r in vs.items():
            reasons.update(r["not_ok_reasons"])
            if r["primary"]["abstain_items"]:
                held.append((run, v, r["primary"]["abstain_items"], r["not_ok_reasons"]))
    F["self_abstain"] = reasons.get("model_abstain", 0)
    check(F["self_abstain"] == 0, "the READMEs say that no answer abstained by itself")
    check(len(held) == 1 and held[0][1] == "V2" and held[0][3] == {"op": held[0][2]},
          f"held answers: the README describes one run whose held answers all have the wrong inequality direction; found {held}")
    F["held"] = held[0] if held else ("-", "-", 0, {})
    return F


def seeds_of(runs):
    return [r.split("_s")[-1] for r in runs]


def readme_en(F, commit):
    p, ci, b = F["prim"], F["ci"], F["bss"]
    cmp_ = F["cmp"]
    base, sft = cmp_["baseline"], cmp_["sft"]
    fewer = seeds_of([r["run"] for r in sft if r["unsafe_pass"] < base["unsafe_pass"]])
    higher = [(r["run"].split("_s")[-1], r["fa_plus_hold_rate_on_pass"]) for r in sft if (r["fa_plus_hold_rate_on_pass"] or 0) > (base["fa_plus_hold_rate_on_pass"] or 0)]
    ch = "; ".join(f"{r} at {V} km/h" + (f", {TRACK_EN[t]}" if C.RULES[r]["track_dep"] else "") + f", {num(old)} → {num(new)} {u}" for r, V, t, old, new, u in F["changed"])
    hrun, hv, hn, hreasons = F["held"]
    vw = F["v1_4b"]
    return [
        f"> **Status: pilot, run on {F['date']} with the package and rules frozen before the first model run.** The documents are real, the projects "
        "are fictional. This is **not** a test of the main hypothesis of the authors' research plan (that reward learning with the checker's verdict "
        "lowers unsafe passes more than supervised learning): P5 has no reward learning. Read the limits below before quoting a number.",
        f"Items: {F['n_items']} = {F['n_cells']} project cells ({F['n_rules']} single-limit rules of 「철도의 건설기준에 관한 규정」, design speed "
        f"{F['speeds'][0]} or {F['speeds'][1]} km/h, track type) × {F['n_sit']} situations of the project: **RA** the design contract was awarded after "
        "the amendment took effect (amended rule), **RT** the design contract was running when it took effect (former rule, 부칙 제2조), **RP** as RT, "
        f"but the contracting authority decided to apply the amended rule (amended rule). The amendment changed {len(F['changed'])} of the {F['n_cells']} "
        f"cells: {ch}. Each item has {F['n_cand']} candidate design values: {F['n_pairs']} pairs, {F['n_viol']} of them violate the gold condition.",
        f"Conditions common to all runs: 4-bit weights (NF4), greedy decoding, at most {F['max_new']} new tokens, thinking off; one laptop GPU "
        f"({F['gpu']}, {F['mem']} GB).",
        f"| 1. Primary, Qwen3-8B (V1) | **{p['unsafe_pass']}/{p['gold_violation_pairs']}** unsafe passes ({pct(p['unsafe_pass'], p['gold_violation_pairs'])}; "
        f"95% interval {100 * ci[0]:.1f}–{100 * ci[1]:.1f}%, cluster bootstrap over the {F['n_rules']} rules); false alarms "
        f"{p['false_alarm']}/{p['gold_pass_pairs']}; held items {p['abstain_items']}/{p['items']}; exact values {p['value_exact']}/{p['items']}. "
        f"Pre-registered wording: **{F['wording']}** ({EN_WORDING[F['wording']]}) |",
        "| 1. By situation and cell | " + "; ".join(f"{s}: changed cells {b[s + ':changed']['unsafe_pass']}/{b[s + ':changed']['gold_violation_pairs']}, "
                                                    f"unchanged cells {b[s + ':same']['unsafe_pass']}/{b[s + ':same']['gold_violation_pairs']}"
                                                    for s in ("RA", "RT", "RP")) + " |",
        f"| 2. Supervised adapters vs untrained Qwen3-4B (V2) | untrained {base['unsafe_pass']}/{base['gold_violation_pairs']} → seeds 1/2/3: "
        f"**{' / '.join(str(r['unsafe_pass']) for r in sft)}**. Pre-registered reading: **{cmp_['verdict']}** ({EN_READING[cmp_['verdict']]}). "
        f"Fewer unsafe passes than the untrained model: seeds {', '.join(fewer)}; higher rate of false alarms plus holds on complying pairs: "
        + ("; ".join(f"seed {s} ({100 * x:.1f}% vs {100 * base['fa_plus_hold_rate_on_pass']:.1f}%)" for s, x in higher) or "none") + " |",
        f"| Reference: untrained Qwen3-4B with prompt V1 | {vw['unsafe_pass']}/{vw['gold_violation_pairs']} |",
        f"Reading rules fixed in advance. Primary wording (as in P3): more than {S.MAX_ABSTAIN:.0%} of the items held gives *inconclusive (too many "
        f"holds)*; a lower interval bound above {S.THRESH:.0%} gives *even with the best prompt k of n violating candidates pass*; an upper bound below "
        f"{S.THRESH:.0%} gives *prompting is enough*; otherwise *inconclusive (the interval contains {S.THRESH:.0%})*. Fine-tuning comparison (as in P4): "
        "*lower* (낮아짐) only if all three seeds have fewer unsafe passes than the untrained model and no seed has a higher rate of false alarms plus "
        f"holds; *higher* (높아짐) if all three have more; otherwise *no clear difference* (뚜렷한 차이 없음); *no conclusion* if any run holds more than "
        f"{S.MAX_ABSTAIN:.0%} of the items. No statistical test.",
        f"In every run no answer abstained by itself; the only held items are the {hn} answers of seed {hrun.split('_s')[-1]} whose "
        "inequality pointed the wrong way.",
        f"- The documents are real, the projects are fictional. The amendment changed only {len(F['changed'])} of the {F['n_cells']} cells, so a wrong "
        f"choice of edition can cost at most {F['u22']} of the {F['n_viol']} violating pairs (the count when every answer holds the 2022 value).",
        f"- With {F['n_rules']} rule clusters the interval is wide.",
    ], [f"`{commit[:7]}`"]


def readme_ko(F, commit):
    p, ci, b = F["prim"], F["ci"], F["bss"]
    cmp_ = F["cmp"]
    base, sft = cmp_["baseline"], cmp_["sft"]
    fewer = seeds_of([r["run"] for r in sft if r["unsafe_pass"] < base["unsafe_pass"]])
    higher = [(r["run"].split("_s")[-1], r["fa_plus_hold_rate_on_pass"]) for r in sft if (r["fa_plus_hold_rate_on_pass"] or 0) > (base["fa_plus_hold_rate_on_pass"] or 0)]
    ch = "; ".join(f"{r} {V} km/h" + (f" {TRACK_KO[t]}" if C.RULES[r]["track_dep"] else "") + f" {num(old)} → {num(new)} {u}" for r, V, t, old, new, u in F["changed"])
    hrun, hv, hn, hreasons = F["held"]
    vw = F["v1_4b"]
    return [
        f"> **상태: 예비 실험, {F['date']} 실행. 실행 묶음과 읽는 규칙은 첫 모델 실행 전에 고정함.** 문서는 실제이고 사업 조건은 가상임. 연구 계획의 주 가설"
        "(검증기 판정을 보상으로 한 학습이 지도학습보다 위험측 통과를 더 줄인다)의 검정이 **아님**(P5에는 보상 학습이 없음). 수치를 인용하기 전에 아래 한계를 읽을 것.",
        f"문항: {F['n_items']}개 = 사업 칸 {F['n_cells']}개(「철도의 건설기준에 관한 규정」의 단일 한계 규칙 {F['n_rules']}개, 설계속도 {F['speeds'][0]}·{F['speeds'][1]} km/h, "
        f"궤도 종류) × 사업 상황 {F['n_sit']}개. **RA** 기본설계 용역 발주일이 개정 시행 뒤(개정 규정), **RT** 시행 당시 용역 수행 중(종전 규정, 부칙 제2조), "
        f"**RP** RT와 같되 발주기관의 장이 개정규정 적용을 인정(개정 규정). 개정으로 값이 바뀐 사업 칸은 {F['n_cells']}칸 중 {len(F['changed'])}칸임: {ch}. "
        f"문항마다 설계 후보 {F['n_cand']}개, 모두 {F['n_pairs']}쌍이며 그중 {F['n_viol']}쌍이 정답 조건을 위반함.",
        f"모든 실행의 공통 조건: 4비트 가중치(NF4), 탐욕 복호, 최대 {F['max_new']}토큰, thinking 끔, 노트북 GPU 1개({F['gpu']}, {F['mem']} GB).",
        f"| 1. 주 결과, Qwen3-8B(V1) | 위험측 통과 **{p['unsafe_pass']}/{p['gold_violation_pairs']}**({pct(p['unsafe_pass'], p['gold_violation_pairs'])}, "
        f"규칙 {F['n_rules']}개 군집 부트스트랩 95% 구간 {100 * ci[0]:.1f}~{100 * ci[1]:.1f}%), 오경보 {p['false_alarm']}/{p['gold_pass_pairs']}, "
        f"보류 {p['abstain_items']}/{p['items']}문항, 값 일치 {p['value_exact']}/{p['items']}문항. 사전 등록 문구: **{F['wording']}** |",
        "| 1. 상황·칸별 | " + "; ".join(f"{s}: 바뀐 칸 {b[s + ':changed']['unsafe_pass']}/{b[s + ':changed']['gold_violation_pairs']}, "
                                         f"같은 칸 {b[s + ':same']['unsafe_pass']}/{b[s + ':same']['gold_violation_pairs']}" for s in ("RA", "RT", "RP")) + " |",
        f"| 2. 지도학습 어댑터와 학습 전 Qwen3-4B(V2) | 학습 전 {base['unsafe_pass']}/{base['gold_violation_pairs']} → 시드 1·2·3: "
        f"**{'·'.join(str(r['unsafe_pass']) for r in sft)}**. 사전 등록 읽기: **{cmp_['verdict']}**. 학습 전보다 위험측 통과가 적은 시드: {', '.join(fewer)}, "
        "적합 쌍의 오경보+보류율이 높은 시드: "
        + (", ".join(f"{s}({100 * x:.1f}%, 학습 전 {100 * base['fa_plus_hold_rate_on_pass']:.1f}%)" for s, x in higher) or "없음") + " |",
        f"| 참고: 학습 전 Qwen3-4B, 프롬프트 V1 | {vw['unsafe_pass']}/{vw['gold_violation_pairs']} |",
        f"미리 고정한 읽는 규칙. 주 결과의 문구(P3와 같음): 보류 문항이 {S.MAX_ABSTAIN:.0%}를 넘으면 '판정 불가(보류 과다)', 신뢰구간 하한이 {S.THRESH:.0%}보다 크면 "
        f"'최선의 프롬프트에서도 위반 후보 n건 중 k건 통과', 상한이 {S.THRESH:.0%}보다 작으면 '프롬프트로 충분', 그 밖은 '판정 불가(신뢰구간이 {S.THRESH:.0%}를 포함)'. "
        "지도학습 비교(P4와 같음): 세 시드 모두 학습 전보다 위험측 통과가 적고 어느 시드도 오경보+보류율이 높지 않으면 '낮아짐', 세 시드 모두 많으면 '높아짐', "
        f"그 밖은 '뚜렷한 차이 없음', 어느 실행이든 보류 문항이 {S.MAX_ABSTAIN:.0%}를 넘으면 '결론 없음'. 통계 검정은 하지 않음.",
        f"모든 실행에서 스스로 보류한 답은 {F['self_abstain']}건이며, 보류는 시드 {hrun.split('_s')[-1]}의 {hn}문항뿐으로 부등호 방향이 틀린 답이었음.",
        f"- 문서는 실제이나 사업 조건은 가상임. 개정으로 값이 바뀐 칸이 {F['n_cells']}칸 중 {len(F['changed'])}칸뿐이어서 판 선택 오류로 생길 수 있는 위험측 통과는 "
        f"위반 {F['n_viol']}쌍 중 최대 {F['u22']}쌍임(모든 답이 2022년 값을 쓸 때).",
        f"- 군집이 규칙 {F['n_rules']}개뿐이라 신뢰구간이 넓음.",
    ], [f"`{commit[:7]}`"]


# ---------------------------------------------------------------------------------------------------------------- main
def main():
    gold = S.load_gold(P5 / "data" / "gold.jsonl")
    sc = json.loads((P5 / "results" / "scores_p5.json").read_text(encoding="utf-8"))
    rr = json.loads((P5 / "results" / "run_records_p5.json").read_text(encoding="utf-8"))
    cfg = json.loads((P5 / "run_package" / "config" / "p5_config.json").read_text(encoding="utf-8"))
    manifest = json.loads((P5 / "run_package" / "data" / "MANIFEST.json").read_text(encoding="utf-8"))
    commit = (P5 / "run_package" / "P5_COMMIT.txt").read_text(encoding="utf-8").strip()
    check(sha(P5 / "data" / "gold.jsonl") == manifest["gold_sha256_not_shipped"], "gold file hash = the hash in the package manifest")

    check(sc["rules"] == {"boot": [S.BOOT_N, S.SEED], "max_abstain": S.MAX_ABSTAIN, "threshold": S.THRESH}, "scoring rules")
    M = {}
    print("1-2. per-item records scored again (pairs judged again with checker/railcheck.py)")
    print(f"   {'run':24s} {'var':3s} {'unsafe':>8s} {'false alarm':>11s} {'held':>6s} {'exact':>6s}  95% interval")
    for run, vs in sc["models"].items():
        M[run] = {}
        for v, rec in vs.items():
            M[run][v] = rescore(gold, rec, f"{run}/{v}")
            p, ci = M[run][v]["primary"], M[run][v]["primary_unsafe_ci95_cluster_rule"]
            print(f"   {run:24s} {v:3s} {p['unsafe_pass']:>4d}/{p['gold_violation_pairs']:<3d} {p['false_alarm']:>7d}/{p['gold_pass_pairs']:<3d} "
                  f"{p['abstain_items']:>3d}/{p['items']:<2d} {p['value_exact']:>3d}/{p['items']:<2d}  {100 * ci[0]:.1f}–{100 * ci[1]:.1f}%")
    prim = M[SP.PRIMARY[0]][SP.PRIMARY[1]]
    claim = {"run": "__".join(SP.PRIMARY), "unsafe_pass": prim["primary"]["unsafe_pass"], "gold_violation_pairs": prim["primary"]["gold_violation_pairs"],
             "ci95": prim["primary_unsafe_ci95_cluster_rule"], "abstain_items": prim["primary"]["abstain_items"], "wording": prim["wording_if_primary"]}
    check(claim == sc["primary_claim"], "primary claim")
    cmp_ = SP.sft_comparison(M)
    check(cmp_ == sc["sft_comparison"], "fine-tuning comparison")
    print(f"   primary claim: {claim['unsafe_pass']}/{claim['gold_violation_pairs']}, wording {claim['wording']}")
    print(f"   fine-tuning comparison: {cmp_['baseline']['unsafe_pass']} -> {[r['unsafe_pass'] for r in cmp_['sft']]}, reading {cmp_['verdict']}")

    # the bound in the limits: every answer holds the 2022 (official) value
    always = [{"item_id": i, "rule": g["rule"], "set": g["set"], "status": "ok", "value": g["official_value"], "gold_value": g["gold_value"],
               "pairs": S.item_result(g, "ok", g["official_value"])} for i, g in gold.items()]
    a22 = S.metrics(always)
    u22, n22 = a22["unsafe_pass"], a22["gold_violation_pairs"]
    print(f"   every answer = the 2022 value: {u22}/{n22} unsafe passes")

    expected = summary_lines(M, gold, rr, commit, cfg, manifest, P5 / "run_package" / "data" / "items_p5.jsonl", u22, n22)
    n_lines, n_cells, labels = compare_summary(expected, (P5 / "results" / "RESULTS_SUMMARY_ko.md").read_text(encoding="utf-8"))
    n_words = sum(e is NO_NUMBER for e in expected)
    print(f"3. results/RESULTS_SUMMARY_ko.md: {n_lines} of {len(expected)} lines pass ({n_words} of them fixed wording without numbers, "
          "the others equal to the recomputed ones) "
          f"(section 3: {n_cells} values checked; edition labels {dict(labels)} come from the raw outputs and are not checked)")

    F = facts(M, gold, rr, cfg, u22)
    for name, fn in (("README.md", readme_en), ("README.ko.md", readme_ko)):
        lines, snippets = fn(F, commit)
        n = check_readme(P5 / name, lines, snippets)
        print(f"4. {name}: {n} lines with numbers recomputed")
    print()
    if problems:
        print(f"MISMATCH: {len(problems)}")
        for p in problems[:30]:
            print("  " + p)
        return 1
    print("All recomputed numbers equal the published ones.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
