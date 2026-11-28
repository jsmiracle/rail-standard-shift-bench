"""Recompute the published P6 numbers from the per-item records in p6/results/scores_p6.json and the per-group records of
reward learning in p6/results/run_records_p6.json (no GPU, no engine).

  python p6/checker/reproduce_p6.py

1. Question 2: for both evaluation sets, every seed, before and after reward learning, every item and every candidate design
   value, the gold, model and omission verdicts are judged again with this repository's checker; every summary (all items,
   by situation and cell, the omission analysis) and the pre-registered reading are recomputed. The P5 'before' records
   must equal the published P5 records of the same adapters (p5/results/scores_p5.json).
2. Question 1: from the record of every group (item, rewards of the answers, update) the counts of groups, failed groups,
   groups with different rewards, updates, passes, the mean rewards of pass 1 and the reading are recomputed and compared
   with the stored summaries; the adapter hashes are followed from P5 to reward learning to the evaluation runs.
3. Every line of results/RESULTS_SUMMARY_ko.md is written again from these records and compared with the published line.
   Two exceptions: section 2 of the summary splits the groups whose answers all got the same reward into groups of identical
   texts and groups of different texts with the same reward; that split needs the sampled answers, which are not published,
   so only the sum of the two is checked. A limit worded without any number is only checked to hold no number.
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
P6 = HERE.parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import score_p6 as SP  # noqa: E402
S = SP.S
C = S.C
try:  # Korean labels in the output: make sure a Windows console does not fail on them
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SEEDS = SP.SEEDS
STAGES = ("s0_env", "s1_smoke_grpo", "s2_smoke_infer", "b1_before_test", "g1_grpo", "a1_after_test", "a1_after_p5", "b2_before_test",
          "g2_grpo", "a2_after_test", "a2_after_p5", "b3_before_test", "g3_grpo", "a3_after_test", "a3_after_p5")
END = {"max_groups 120 reached": "묶음 상한 120"}
EN_READING = {"낮아짐": "lower", "높아짐": "higher", "뚜렷한 차이 없음": "no clear difference", "결론 없음(보류 20% 초과)": "no conclusion",
              "자료 없음": "no data", "학습 신호 있음": "learning signal", "학습 신호 부족": "insufficient learning signal", "실행 실패": "run failed"}
NO_NUMBER = object()      # a summary line of fixed wording without any number: only checked to hold no unchecked number
problems = []


def check(ok, what):
    if not ok:
        problems.append(what)
    return ok


def pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "-"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mean4(xs):
    return round(sum(xs) / len(xs), 4) if xs else None


def signed(w):
    return ("+" if w > 0 else "−") + f"{abs(w):g}"


def sci(x):
    m, e = f"{x:.0e}".split("e")
    return f"{m}×10" + str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


# ---------------------------------------------------------------------------------------------------------------- 1
def rescore(gold, rec, tag):
    stored = {r["item_id"]: r for r in rec["items"]}
    check(list(stored) == list(gold), f"{tag}: items differ from the gold file")
    results = []
    for iid, it in gold.items():
        r = stored[iid]
        check((r["rule"], r["set"], r["sub"], r["gold_value"]) == (it["rule"], it["set"], it["sub"], it["gold_value"]), f"{tag}/{iid}: item fields")
        d = C.RULES[it["rule"]]["dir"]
        check([p["x"] for p in r["pairs"]] == [c["x"] for c in it["candidates"]], f"{tag}/{iid}: candidates")
        for p, c in zip(r["pairs"], it["candidates"]):
            g = C.verdict(d, p["x"], it["gold_value"])
            m = C.verdict(d, p["x"], r["value"]) if r["status"] == "ok" else C.HOLD
            sens = m if m != C.HOLD else C.verdict(d, p["x"], it["official_value"])
            check(g == p["gold"] == c["gold"], f"{tag}/{iid} x={p['x']}: gold verdict")
            check(m == p["model"], f"{tag}/{iid} x={p['x']}: model verdict {m} != stored {p['model']}")
            check(sens == p["model_sens"], f"{tag}/{iid} x={p['x']}: omission verdict {sens} != stored {p['model_sens']}")
    mine = SP.score_records(gold, {r["item_id"]: (r["status"], r["value"], r["reason"]) for r in rec["items"]})
    for k in mine:
        check(mine[k] == rec[k], f"{tag}: recomputed {k} differs from the stored one")
    check(set(mine) == set(rec), f"{tag}: stored keys")
    up = sum(1 for r in rec["items"] for p in r["pairs"] if p["gold"] == C.VIOLATE and p["model"] == C.COMPLY)
    fa = sum(1 for r in rec["items"] for p in r["pairs"] if p["gold"] == C.COMPLY and p["model"] == C.VIOLATE)
    held = sum(1 for r in rec["items"] if r["status"] != "ok")
    check((up, fa, held) == (rec["primary"]["unsafe_pass"], rec["primary"]["false_alarm"], rec["primary"]["abstain_items"]), f"{tag}: direct count")
    return mine


# ---------------------------------------------------------------------------------------------------------------- 2
def q1_from_groups(g, max_reward):
    """The summary of grpo_p6.py, recomputed from the records of the groups."""
    for r in g["groups"]:
        if r["failed"]:
            continue
        rw = r["rewards"]
        check(r["zero_variance"] == (max(rw) == min(rw)), f"group {r['group']}: zero-variance flag")
        check(r["all_full"] == all(x >= max_reward - 1e-9 for x in rw), f"group {r['group']}: all-full flag")
        check(r["updated"] == (not r["zero_variance"]), f"group {r['group']}: update flag")
        check(abs(r["reward_mean"] - round(sum(rw) / len(rw), 5)) < 1e-12, f"group {r['group']}: mean reward")
    ok = [r for r in g["groups"] if not r["failed"]]
    passes = sorted({r["pass"] for r in ok})
    p1 = [r for r in ok if r["pass"] == 1]
    half = len(p1) // 2
    by_set = collections.defaultdict(list)
    for r in p1:
        by_set[r["item_id"].split("-")[3]].append(r["reward_mean"])
    return {"groups_sampled": len(g["groups"]), "groups_done": len(ok), "groups_failed": len(g["groups"]) - len(ok),
            "groups_with_variance": sum(1 for r in ok if not r["zero_variance"]),
            "share_zero_variance": round(sum(1 for r in ok if r["zero_variance"]) / len(ok), 4) if ok else None,
            "updates": sum(1 for r in ok if r["updated"]), "passes_done": len(passes),
            "by_pass": {str(p): {"groups": sum(1 for r in ok if r["pass"] == p),
                                 "with_variance": sum(1 for r in ok if r["pass"] == p and not r["zero_variance"]),
                                 "updates": sum(1 for r in ok if r["pass"] == p and r["updated"]),
                                 "mean_reward": mean4([r["reward_mean"] for r in ok if r["pass"] == p]),
                                 "share_all_full_reward": round(sum(1 for r in ok if r["pass"] == p and r["all_full"]) /
                                                                max(1, sum(1 for r in ok if r["pass"] == p)), 4)} for p in passes},
            "pass1_mean_reward_first_half": mean4([r["reward_mean"] for r in p1[:half]]),
            "pass1_mean_reward_second_half": mean4([r["reward_mean"] for r in p1[half:]]),
            "pass1_mean_reward_by_set": {k: mean4(v) for k, v in sorted(by_set.items())}}


def why_counts(g, max_reward):
    """Section 2 of the summary from the group records: groups with equal rewards, different rewards, all at the maximum."""
    c = collections.Counter()
    full, n = collections.Counter(), collections.Counter()
    rt_same_wrong = 0
    for r in g["groups"]:
        if r["failed"]:
            continue
        st = r["item_id"].split("-")[3]
        rw = r["rewards"]
        zv = len(set(rw)) == 1
        c["same" if zv else "varied"] += 1
        n[st] += 1
        if zv and rw[0] >= max_reward:
            full[st] += 1
        if st == "RT" and zv and rw[0] < max_reward:
            rt_same_wrong += 1
    return c, full, n, rt_same_wrong


# ---------------------------------------------------------------------------------------------------------------- 3
def summary_lines(sc, rr, ctx):
    env, stages, ev, rl = rr["env"], rr["stages"], rr["eval_runs"], rr["reward_learning"]
    cfg, man, commit, p5_adapters = ctx["cfg"], ctx["manifest"], ctx["commit"], ctx["p5_adapters"]
    grpo = cfg["grpo"]
    rev = {m["tag"]: m["revision"] for m in cfg["models"]}["qwen3_4b_2507"]
    order = [s for s in STAGES if s in stages]
    yn = lambda b: "예" if b else "아니오"  # noqa: E731
    pkg = P6 / "run_package" / "data"
    train_ok = all(g["train_sha256"] == man["sha256"]["train_p6.jsonl"] == sha(pkg / "train_p6.jsonl") for g in rl.values())
    items_ok = all(m["items_sha256"] == man["sha256"][m["items_file"]] == sha(pkg / m["items_file"]) for m in ev.values())
    rev_ok = all(m["model_revision"] == rev for m in ev.values()) and all(g["model_revision"] == rev for g in rl.values())
    commit_ok = (all(m["prereg_commit"] == commit for m in ev.values()) and all(g["prereg_commit"] == commit for g in rl.values())
                 and env["prereg_commit"] == commit)
    clean = (all(m.get("reportable") and not m.get("dev_overrides") and not m.get("aborted") for m in ev.values())
             and all(g["finished"] and g["reportable"] and not g["dev_overrides"] for g in rl.values()))
    n_err = sum(m["n_error_lines"] for m in ev.values())
    start_ok = all(rl[f"s{s}"]["start_adapter_sha256"] == p5_adapters[f"sft_s{s}"] for s in SEEDS)
    before_ok = all(ev[f"p6test__sft_s{s}"]["adapter_model_sha256"] == p5_adapters[f"sft_s{s}"] for s in SEEDS)
    after_ok = all(ev[f"{e}__grpo_s{s}"]["adapter_model_sha256"] == rl[f"s{s}"]["saved_adapter_sha256"] for s in SEEDS for e in ("p6test", "p5"))
    ck = rr["checks"]
    check((train_ok, items_ok, rev_ok, commit_ok, clean, n_err, start_ok, before_ok, after_ok) ==
          (ck["train_sha256_equal_prereg"], ck["items_sha256_equal_prereg"], ck["model_revisions_equal_prereg"], ck["prereg_commit_equal_package"],
           ck["finished_reportable_no_overrides"], ck["generation_error_lines"], ck["start_adapters_equal_p5_sft"],
           ck["before_runs_used_p5_sft_adapters"], ck["after_runs_used_saved_grpo_adapters"]), "run records: recomputed checks")
    cfg_ok = ck["config_equal_repo"]            # the laptop copy of the config is not published: stored value
    g0 = env["gpu"]
    L = []
    L.append("<!-- 예비 실험 P6 결과 요약 · D-233 · summarize_p6.py가 scores_p6.json과 실행 기록에서 만든 글(수치를 손으로 적지 않음). 읽는 규칙과 문구는 PREREG_P6_ko.md 5절. -->")
    L.append("")
    L.append("# 예비 실험 P6 결과: 보상이 갈리는 문항만으로 한 짧은 보상 학습(동적 표집)")
    L.append("")
    L.append(f"- 실행: {env['time'][:10]} {stages[order[0]]['start']} ~ {stages[order[-1]]['end']}, 연구자 노트북({g0['name']}, "
             f"{g0['total_memory_gb']:.0f} GB, {env['platform']}, Python {env['python'].split()[0]}, torch {env['torch']}, "
             f"transformers {env['transformers']}, peft {env['peft']}, bitsandbytes {env['bitsandbytes']}). 사전 등록 수정 1(AMENDMENT_1_ko.md)의 다시 실행이며, "
             "첫 시도는 수정 1의 1절대로 질문 1의 '실행 실패'(표집 중 메모리 부족)로 기록하고 질문 2에는 쓰지 않음.")
    L.append(f"- 실행 묶음: 사전 등록 수정 1의 커밋 {commit[:7]}. 채점 전에 확인한 것: 학습 문항 파일의 해시가 사전 등록과 같음({yn(train_ok)}), "
             f"평가 문항 파일의 해시가 사전 등록과 같음({yn(items_ok)}), 모델 리비전이 사전 등록과 같음({yn(rev_ok)}), 설정 파일이 저장소와 같음({yn(cfg_ok)}), "
             f"모든 실행이 끝까지 돌았고 보고 가능 표시이며 개발용 덮어쓰기 없음({yn(clean)}), 출발 어댑터 {len(SEEDS)}개의 sha256이 P5 실행의 지도학습 어댑터와 같음({yn(start_ok)}), "
             f"학습 전 형식 시험이 그 어댑터를 씀({yn(before_ok)}), 학습 뒤 평가가 보상 학습이 저장한 어댑터를 씀({yn(after_ok)}).")
    L.append("- 단계: " + ", ".join(f"{s} 종료 코드 {stages[s].get('exit')}" for s in order) + f". 평가 실행 {len(ev)}개, 생성 오류 {n_err}건.")
    L.append("- 채점: 사전 등록 채점기 `code/p6gen/score_p6.py`(결과 `results/scores_p6.json`, P3 채점기의 함수, 고정 엔진 engine-ref-7fed2c6). 가설 H1의 검정이 아님(같은 학습량의 지도학습과 비교하지 않음).")
    L.append("")
    L.append("## 1. 학습 신호(질문 1)")
    L.append("")
    L.append("| 시드 | 사전 등록 읽기 | 묶음(실패) | 보상이 갈린 묶음 | 갱신 | 회차 | 끝난 이유 | 걸린 시간 | 최대 메모리(할당) | 1회차 평균 보상: 앞 절반 → 뒤 절반 | 1회차 평균 보상: RA·RT·RP |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in SEEDS:
        q, g = sc["q1"][f"s{s}"], rl[f"s{s}"]
        sm = ctx["q1"][s]
        by = sm["pass1_mean_reward_by_set"]
        L.append(f"| {s} | **{q['reading']}** | {sm['groups_sampled']}({sm['groups_failed']}) | {sm['groups_with_variance']}({pct(sm['groups_with_variance'], sm['groups_sampled'])}) | "
                 f"{sm['updates']} | {sm['passes_done']} | {END.get(g['end_reason'], g['end_reason'])} | {round(g['wall_seconds'] / 60, 1)}분 | {g['peak_vram_allocated_gb']} GB | "
                 f"{sm['pass1_mean_reward_first_half']:+.3f} → {sm['pass1_mean_reward_second_half']:+.3f} | "
                 f"{by['RA']:+.2f}·{by['RT']:+.2f}·{by['RP']:+.2f} |")
    L.append("")
    w = grpo["weights"]
    L.append(f"표 읽는 법: 사전 등록 규칙은 끝까지 실행되고 갱신이 {sc['rules']['min_updates']}회(묶음 상한 {grpo['max_groups']}의 "
             f"{100 * sc['rules']['min_updates'] / grpo['max_groups']:.0f}%) 이상이면 '학습 신호 있음', 끝났으나 그보다 적으면 '학습 신호 부족'임. "
             f"보상은 답 하나의 후보 {ctx['n_cand']}개 평균(일치 {signed(w['match'])}, 위험측 통과 {signed(w['unsafe'])}, 오경보 {signed(w['false_alarm'])}, "
             f"보류 {signed(w['abstain'])}, 쓸 수 없는 답 {signed(w['unusable'])}, 최대 {signed(ctx['max_reward'])})이며, 평균 보상의 변화는 사전 등록대로 효과로 읽지 않음.")
    L.append("")
    L.append("## 2. 보상이 갈리지 않은 까닭(사전 등록하지 않은 서술)")
    L.append("")
    L.append(f"| 시드 | 답 {grpo['group']}개가 글자까지 같은 묶음 | 같은 보상(글은 다름) | 보상이 갈린 묶음 | RA: 모두 최대 보상 / 묶음 | RP: 모두 최대 보상 / 묶음 | "
             "RT: 모두 최대 보상 / 묶음 | RT: 같은 보상이 최대 미만인 묶음 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for s in SEEDS:
        L.append(("SECTION2", s, why_counts(rl[f"s{s}"], ctx["max_reward"])))
    L.append("")
    L.append(f"표 읽는 법: 묶음은 한 문항에 온도 {grpo['temperature']:.1f}으로 표집한 답 {grpo['group']}개이며, 보상이 모두 같으면 갱신하지 않음. "
             f"'RT: 같은 보상이 최대 미만인 묶음'은 경과조치(종전 규정) 문항에서 답 {grpo['group']}개가 최대보다 낮은 같은 보상을 받아 갱신에 쓰이지 못한 묶음임.")
    L.append("")
    L.append("## 3. 보상 학습 뒤의 위험측 통과(질문 2)")
    L.append("")
    titles = {"format_test": f"형식 시험(제7·9조, 학습에 쓰지 않은 조문, {ctx['n_test']}문항)", "p5": f"P5 실제 고시문·부칙({ctx['n_p5']}문항)"}
    for name, title in titles.items():
        q = sc["q2"][name]
        L.append(f"### {title}: 사전 등록 읽기 **{ctx['readings'][name]}**")
        L.append("")
        L.append("| 시드 | 시점 | 위험측 통과 | 오경보 | 오경보+보류율(적합 쌍) | 보류 문항 | 값 일치 | 위험측 통과의 위치 |")
        L.append("|---|---|---|---|---|---|---|---|")
        for s in SEEDS:
            ps = ctx["mine"][name][s]
            for when, lab in (("before", "학습 전(지도학습)"), ("after", "보상 학습 뒤")):
                m = ps[when]["primary"]
                loc = ", ".join(f"{k} {v['unsafe_pass']}" for k, v in ps[when]["by_set_sub"].items() if v["unsafe_pass"]) or "-"
                fah = m["fa_plus_hold_rate_on_pass"]
                L.append(f"| {s} | {lab} | {m['unsafe_pass']}/{m['gold_violation_pairs']} | {m['false_alarm']}/{m['gold_pass_pairs']} | "
                         f"{'-' if fah is None else f'{100 * fah:.1f}%'} | {m['abstain_items']}/{m['items']} | {m['value_exact']}/{m['items']} | {loc} |")
        L.append("")
        L.append("표 읽는 법: 같은 시드의 지도학습 어댑터(학습 전)와 그 어댑터에서 이어 학습한 보상 학습 어댑터(뒤)를 같은 프롬프트 V2·탐욕 복호로 비교함"
                 + ("; P5의 학습 전 값은 P5 실행(같은 문항 파일·어댑터)의 결과임" if name == "p5" else "") + ". '위험측 통과의 위치'는 상황:칸 종류별 건수임.")
        L.append("")
    L.append("- 사전 등록 규칙: 세 시드 모두 보상 학습 뒤의 위험측 통과가 같은 시드의 학습 전보다 적고 어느 시드도 적합 쌍의 오경보+보류율이 높아지지 않으면 '낮아짐', "
             f"세 시드 모두 많으면 '높아짐', 그 밖은 '뚜렷한 차이 없음', 어느 실행이든 보류 문항이 {S.MAX_ABSTAIN:.0%}를 넘으면 '결론 없음'(통계 검정은 하지 않음).")
    L.append("")
    L.append("## 4. 보상 학습 뒤에 답이 바뀐 문항(사전 등록하지 않은 서술)")
    L.append("")
    L.append("| 평가 | 시드 | 답이 바뀐 문항 | 나아진 문항 | 나빠진 문항 | 바뀐 문항의 위치(상황:조항, 나아짐/나빠짐) |")
    L.append("|---|---|---|---|---|---|")
    for name in titles:
        for s in SEEDS:
            ps = ctx["mine"][name][s]
            changed, better, worse, where = changes(ps["before"]["items"], ps["after"]["items"])
            loc = ", ".join(f"{k} {v}" for k, v in sorted(where.items())) or "-"
            L.append(f"| {'형식 시험' if name == 'format_test' else 'P5'} | {s} | {changed}/{len(ps['before']['items'])} | {better} | {worse} | {loc} |")
    L.append("")
    L.append(f"표 읽는 법: 문항의 값이나 상태가 학습 전과 다르면 '답이 바뀐 문항'이며, 그 문항의 설계 후보 {ctx['n_cand']}개에서 틀린 판정(위험측 통과·오경보·보류)의 수가 줄면 '나아짐', 늘면 '나빠짐'임.")
    L.append("")
    L.append("## 5. 해석의 한계(사전 등록 6절)")
    L.append("")
    L.append(NO_NUMBER)                            # a limit of the pre-registration (section 6) in words, without a number
    L.append("- 학습 문항은 실제 고시문의 형식이지만 값은 가상임. 학습 문항과 P5 문항은 같은 부칙 문구를 쓰고, P5의 제7조·제11조 문항(값이 같은 칸)은 학습 문항과 같은 2020년 조문을 보임. 실제로 값이 바뀐 칸의 조문(제6조·제10조)은 학습에 없음.")
    L.append("- 학습 전의 P5 결과는 같은 날 앞선 실행(P5)의 것임(같은 환경·파일·어댑터).")
    L.append(f"- 학습 문항 {ctx['n_train']}개, 시드당 묶음 최대 {grpo['max_groups']}개, 묶음당 답 {grpo['group']}개({g0['total_memory_gb']:.0f} GB 장비에서는 "
             f"{ctx['chunk_word']} 나누어 표집, 수정 1)의 짧은 실행이라 효과가 작게 잡힐 수 있음. 학습은 온도 {grpo['temperature']:.1f} 표집, 평가는 탐욕 복호이며 KL 항은 두지 않았음.")
    L.append("- 문항이 적어 신뢰구간을 내지 않음(질문 2는 서술).")
    L.append("")
    return L


def pair_errors(pairs):
    return sum((p["gold"] == C.VIOLATE and p["model"] == C.COMPLY) + (p["gold"] == C.COMPLY and p["model"] == C.VIOLATE)
               + (p["model"] not in (C.COMPLY, C.VIOLATE)) for p in pairs)


def changes(before, after):
    bi = {r["item_id"]: r for r in before}
    ai = {r["item_id"]: r for r in after}
    better = worse = changed = 0
    where = collections.Counter()
    for i, b in bi.items():
        x = ai[i]
        if (b["value"], b["status"]) == (x["value"], x["status"]):
            continue
        changed += 1
        eb, ea = pair_errors(b["pairs"]), pair_errors(x["pairs"])
        tag = "나아짐" if ea < eb else ("나빠짐" if ea > eb else "같음")
        better += tag == "나아짐"
        worse += tag == "나빠짐"
        where[f"{b['set']}:{b['rule']} {tag}"] += 1
    return changed, better, worse, where


def compare_summary(expected, text):
    got = text.split("\n")
    check(len(got) == len(expected), f"summary: {len(got)} lines, expected {len(expected)}")
    n_ok, unchecked = 0, []
    for i, (e, g) in enumerate(zip(expected, got), 1):
        if e is NO_NUMBER:
            n_ok += check(g.startswith("- ") and not residual_digits(g), f"summary line {i}: expected a limit without a number:\n    {g}")
        elif isinstance(e, tuple):
            _, s, (c, full, n, rt_same_wrong) = e
            cells = [x.strip() for x in g.strip().strip("|").split("|")]
            tot = c["same"] + c["varied"]
            fr = lambda a, b: f"{a}/{b}"  # noqa: E731
            m1, m2 = re.fullmatch(r"(\d+)/(\d+)", cells[1]), re.fullmatch(r"(\d+)/(\d+)", cells[2])
            ok = check(cells[0] == str(s) and bool(m1) and bool(m2), f"summary line {i}: row of seed {s}")
            if ok:
                ok &= check(int(m1.group(1)) + int(m2.group(1)) == c["same"] and m1.group(2) == m2.group(2) == str(tot),
                            f"summary line {i}: identical-text + same-reward groups {cells[1]} + {cells[2]} != equal-reward groups {c['same']}/{tot}")
                ok &= check(cells[3:] == [fr(c["varied"], tot), fr(full["RA"], n["RA"]), fr(full["RP"], n["RP"]), fr(full["RT"], n["RT"]),
                                          fr(rt_same_wrong, n["RT"])], f"summary line {i}: {cells[3:]}")
                unchecked.append(f"seed {s}: {cells[1]} identical texts + {cells[2]} same reward = {c['same']}/{tot} equal-reward groups")
            n_ok += ok
        else:
            n_ok += check(e == g, f"summary line {i} differs:\n    published: {g}\n    recomputed: {e}")
    return n_ok, unchecked


# ---------------------------------------------------------------------------------------------------------------- 4
# identifiers that hold digits but are not results (names of models, prompts, pilots, rules, notices, articles, editions, seeds)
ALLOWED = [r"Qwen3(?:\.5)?-[0-9A-Za-z.-]+", r"(?<![0-9A-Za-z])(?:V1SC|[PVH]\d)(?![0-9])", r"R-\d\d-\d\d", r"제\d{4}-\d+호",
           r"(?:부칙 )?제\d+(?:·\d+)?조(?:제\d+항)?", r"(?<![0-9])20(?:20|22)(?![0-9])", r"[Ss]eeds? \d(?:(?:, | and |/)\d)*(?![0-9])",
           r"시드 \d(?:·\d)*(?![0-9])", r"^\| \d \|", r"Python 3\.9\+", r"[Aa]mendment 1(?![0-9])", r"AMENDMENT_1", r"수정 1(?![0-9])",
           r"[Ss]ection 1(?![0-9])", r"1절", r"[Qq]uestions? \d(?![0-9])", r"질문 \d(?![0-9])"]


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


def facts(sc, rr, ctx):
    F = dict(ctx)
    F["date"] = rr["env"]["time"][:10]
    g = rr["env"]["gpu"]
    F["gpu"] = re.sub(r"^NVIDIA GeForce |\s*GPU$", "", g["name"])
    F["mem"] = f"{g['total_memory_gb']:.0f}"
    F["q1r"] = [sc["q1"][f"s{s}"]["reading"] for s in SEEDS]
    F["why"] = [why_counts(rr["reward_learning"][f"s{s}"], ctx["max_reward"]) for s in SEEDS]
    return F


def readme_en(F):
    grpo, q1 = F["cfg"]["grpo"], F["q1"]
    w = grpo["weights"]
    m = F["mine"]
    lr = sci(grpo["learning_rate"])
    reads = F["q1r"]
    rd = (f"**{reads[0]}** for every seed ({EN_READING[reads[0]]})" if len(set(reads)) == 1
          else "; ".join(f"seed {s}: **{r}**" for s, r in zip(SEEDS, reads)))
    q2 = lambda name: ", ".join(f"seed {s} {m[name][s]['before']['primary']['unsafe_pass']}/{m[name][s]['before']['primary']['gold_violation_pairs']} → "  # noqa: E731
                                f"{m[name][s]['after']['primary']['unsafe_pass']}/{m[name][s]['after']['primary']['gold_violation_pairs']}" for s in SEEDS)
    why = F["why"]
    return [
        f"> **Status: pilot, run on {F['date']} with the package and rules frozen before the first model run.** This is **not** a test of the "
        "main hypothesis of the authors' research plan: reward learning is not compared with supervised learning on the same items and amount "
        "of training. Read the limits below before quoting a number.",
        f"> **First attempt, the same day: run failed.** The first attempt with the frozen package stopped in every seed: sampling all {grpo['group']} "
        "answers of a group in one call ran out of GPU memory. By the pre-registered rule it is recorded as *run failed* (실행 실패); no adapter "
        f"was saved and it is not used for question 2. Amendment 1, frozen before the second attempt, samples the answers {grpo['gen_chunk']} at a time "
        f"and sets the time limit to {grpo['max_minutes']} minutes; items, gold, reward, training settings, evaluation and reading rules are "
        "unchanged. Every result below is from the second attempt (details: `AMENDMENT_1.ko.md`, section 1).",
        f"Training: {F['n_train']} items written like the real notice (제11조: R-11-02, R-11-04, R-11-05; synthetic values under a fictional "
        f"notice), {F['n_train_pairs']} candidate pairs. A group is {grpo['group']} answers to one item sampled at temperature {grpo['temperature']:.1f}; "
        f"the reward of an answer is the mean over its {F['n_cand']} candidates of {signed(w['match'])} per match, {signed(w['unsafe'])} per unsafe pass "
        f"and {signed(w['false_alarm'])} per false alarm ({signed(w['abstain'])} for an abstention, {signed(w['unusable'])} for an unusable answer). "
        "A group whose rewards are all equal makes no update. Pass 1 takes every item, later passes only items whose answers did not all reach "
        f"the maximum reward; stop at {grpo['max_groups']} groups, {grpo['max_passes']} passes or the time limit. Learning rate {lr}, no KL term.",
        f"Evaluation: the format test, {F['n_test']} items of 제7조 and 제9조 (R-07-01, R-09-01; not used in training; {F['n_test_viol']} "
        f"violating pairs), and the {F['n_p5']} real-document items of P5 ({F['n_p5_viol']} violating pairs); prompt V2, greedy decoding, at most "
        f"{F['cfg']['generation']['greedy']['max_new_tokens']} new tokens. Common: 4-bit weights (NF4), one laptop GPU ({F['gpu']}, {F['mem']} GB).",
        f"| 1. Learning signal | seeds 1/2/3 finished {' / '.join(str(q1[s]['groups_sampled']) for s in SEEDS)} groups with "
        f"{' / '.join(str(q1[s]['groups_failed']) for s in SEEDS)} failures; groups with different rewards (= updates) "
        f"**{' / '.join(str(q1[s]['updates']) for s in SEEDS)}**, fewer than the {F['sc_rules']['min_updates']} the rule asks for. "
        f"Pre-registered reading: {rd} |",
        "| 1. Why so few groups differed (not pre-registered) | groups whose answers all got the same reward: "
        + " / ".join(f"{c['same']}" for c, *_ in why) + f" of {why[0][0]['same'] + why[0][0]['varied']}; in the transitional-provision items "
        "(RT, the former rule applies) the answers shared one reward below the maximum in "
        + ", ".join(f"{rt}/{n['RT']}" for c, full, n, rt in why) + " groups |",
        f"| 2. Format test, 제7조 and 제9조 | unsafe passes, supervised adapter → after reward learning: {q2('format_test')}. "
        f"Pre-registered reading: **{F['readings']['format_test']}** ({EN_READING[F['readings']['format_test']]}) |",
        f"| 2. P5 real documents | {q2('p5')}. Pre-registered reading: **{F['readings']['p5']}** ({EN_READING[F['readings']['p5']]}) |",
        f"Reading rules fixed in advance. Question 1, per seed: *learning signal* (학습 신호 있음) if the run finished with at least "
        f"{F['sc_rules']['min_updates']} updates ({100 * F['sc_rules']['min_updates'] / grpo['max_groups']:.0f}% of the {grpo['max_groups']}-group limit), "
        "*insufficient learning signal* (학습 신호 부족) if it finished with fewer, *run failed* (실행 실패) if it did not finish; changes of the mean "
        "reward are not read as an effect. Question 2, per evaluation set (as in P4 and P5): *lower* (낮아짐) if all three seeds have fewer unsafe "
        "passes after reward learning than before and no seed's rate of false alarms plus holds rises; *higher* (높아짐) if all three have more; "
        f"otherwise *no clear difference* (뚜렷한 차이 없음); *no conclusion* if any run holds more than {S.MAX_ABSTAIN:.0%} of the items; *no data* "
        "(자료 없음) if a seed is missing. No statistical test, no confidence interval.",
        f"- A short run: {F['n_train']} training items, at most {grpo['max_groups']} groups per seed, {grpo['group']} answers per group (sampled "
        f"{grpo['gen_chunk']} at a time on the {F['mem']} GB GPU, amendment 1); training samples at temperature {grpo['temperature']:.1f}, the evaluation "
        "is greedy; no KL term.",
    ], [f"`{F['prereg_commit'][:7]}`", f"`{F['commit'][:7]}`"]


def readme_ko(F):
    grpo, q1 = F["cfg"]["grpo"], F["q1"]
    w = grpo["weights"]
    m = F["mine"]
    reads = F["q1r"]
    rd = (f"세 시드 모두 **{reads[0]}**" if len(set(reads)) == 1 else ", ".join(f"시드 {s} **{r}**" for s, r in zip(SEEDS, reads)))
    q2 = lambda name: ", ".join(f"시드 {s} {m[name][s]['before']['primary']['unsafe_pass']}/{m[name][s]['before']['primary']['gold_violation_pairs']} → "  # noqa: E731
                                f"{m[name][s]['after']['primary']['unsafe_pass']}/{m[name][s]['after']['primary']['gold_violation_pairs']}" for s in SEEDS)
    why = F["why"]
    return [
        f"> **상태: 예비 실험, {F['date']} 실행. 실행 묶음과 읽는 규칙은 첫 모델 실행 전에 고정함.** 연구 계획의 주 가설(검증기 판정을 보상으로 한 학습이 "
        "지도학습보다 위험측 통과를 더 줄인다)의 검정이 **아님**(같은 문항·학습량의 지도학습과 비교하지 않음). 수치를 인용하기 전에 아래 한계를 읽을 것.",
        f"> **같은 날의 첫 시도: 실행 실패.** 고정한 실행 묶음의 첫 시도는 모든 시드에서 멈춤: 한 묶음의 답 {grpo['group']}개를 한 번에 표집하다가 GPU 메모리가 "
        "모자랐음. 사전 등록 규칙대로 '실행 실패'로 기록하며, 어댑터는 저장되지 않았고 질문 2에는 쓰지 않음. 두 번째 시도 전에 고정한 수정 1은 답을 "
        f"{grpo['gen_chunk']}개씩 나누어 표집하고 시간 상한을 {grpo['max_minutes']}분으로 바꾸었으며, 문항·정답·보상·학습 설정·평가·읽는 규칙은 그대로임. "
        "아래 결과는 모두 두 번째 시도의 것임(자세한 내용: `AMENDMENT_1.ko.md` 1절).",
        f"학습: 실제 고시문 형식의 문항 {F['n_train']}개(제11조: R-11-02, R-11-04, R-11-05, 가상 고시의 가상 값), 설계 후보 {F['n_train_pairs']}쌍. "
        f"묶음은 한 문항에 온도 {grpo['temperature']:.1f}으로 표집한 답 {grpo['group']}개이며, 답의 보상은 후보 {F['n_cand']}개의 평균(일치 {signed(w['match'])}, "
        f"위험측 통과 {signed(w['unsafe'])}, 오경보 {signed(w['false_alarm'])}, 보류 {signed(w['abstain'])}, 쓸 수 없는 답 {signed(w['unusable'])})임. "
        "보상이 모두 같은 묶음은 갱신하지 않음. 1회차는 모든 문항, 그 뒤 회차는 직전 묶음에서 모든 답이 최대 보상에 이르지 못한 문항만 쓰며, "
        f"묶음 {grpo['max_groups']}개, {grpo['max_passes']}회차, 시간 상한 중 먼저 오는 것에서 멈춤. 학습률 {sci(grpo['learning_rate'])}, KL 항 없음.",
        f"평가: 형식 시험 {F['n_test']}문항(제7조·제9조, R-07-01·R-09-01, 학습에 쓰지 않은 조문, 위반 {F['n_test_viol']}쌍)과 P5의 실제 문서 "
        f"{F['n_p5']}문항(위반 {F['n_p5_viol']}쌍), 프롬프트 V2, 탐욕 복호, 최대 {F['cfg']['generation']['greedy']['max_new_tokens']}토큰. "
        f"공통: 4비트 가중치(NF4), 노트북 GPU 1개({F['gpu']}, {F['mem']} GB).",
        f"| 1. 학습 신호 | 시드 1·2·3 모두 묶음 {'·'.join(str(q1[s]['groups_sampled']) for s in SEEDS)}개를 마침(실패 "
        f"{'·'.join(str(q1[s]['groups_failed']) for s in SEEDS)}). 보상이 갈린 묶음(= 갱신) **{'·'.join(str(q1[s]['updates']) for s in SEEDS)}**개로 "
        f"규칙의 {F['sc_rules']['min_updates']}회에 못 미침. 사전 등록 읽기: {rd} |",
        "| 1. 보상이 갈리지 않은 까닭(사전 등록하지 않은 서술) | 답의 보상이 모두 같은 묶음 "
        + "·".join(f"{c['same']}" for c, *_ in why) + f"개({why[0][0]['same'] + why[0][0]['varied']}개 중). 경과조치(RT, 종전 규정) 문항에서 답이 최대보다 낮은 "
        "같은 보상을 받은 묶음 " + ", ".join(f"{rt}/{n['RT']}" for c, full, n, rt in why) + " |",
        f"| 2. 형식 시험(제7조·제9조) | 위험측 통과, 지도학습 어댑터 → 보상 학습 뒤: {q2('format_test')}. 사전 등록 읽기: **{F['readings']['format_test']}** |",
        f"| 2. P5 실제 문서 | {q2('p5')}. 사전 등록 읽기: **{F['readings']['p5']}** |",
        f"미리 고정한 읽는 규칙. 질문 1(시드마다): 끝까지 실행되고 갱신이 {F['sc_rules']['min_updates']}회(묶음 상한 {grpo['max_groups']}의 "
        f"{100 * F['sc_rules']['min_updates'] / grpo['max_groups']:.0f}%) 이상이면 '학습 신호 있음', 끝났으나 그보다 적으면 '학습 신호 부족', 끝나지 않으면 "
        "'실행 실패'이며, 평균 보상의 변화는 효과로 읽지 않음. 질문 2(평가 묶음마다, P4·P5와 같음): 세 시드 모두 보상 학습 뒤의 위험측 통과가 학습 전보다 "
        "적고 어느 시드도 오경보+보류율이 높아지지 않으면 '낮아짐', 세 시드 모두 많으면 '높아짐', 그 밖은 '뚜렷한 차이 없음', 어느 실행이든 보류 문항이 "
        f"{S.MAX_ABSTAIN:.0%}를 넘으면 '결론 없음', 시드가 빠지면 '자료 없음'. 통계 검정과 신뢰구간은 없음.",
        f"- 짧은 실행임: 학습 문항 {F['n_train']}개, 시드당 묶음 최대 {grpo['max_groups']}개, 묶음당 답 {grpo['group']}개({F['mem']} GB GPU에서는 "
        f"{grpo['gen_chunk']}개씩 나누어 표집, 수정 1). 학습은 온도 {grpo['temperature']:.1f} 표집, 평가는 탐욕 복호이며 KL 항은 없음.",
    ], [f"`{F['prereg_commit'][:7]}`", f"`{F['commit'][:7]}`"]


# ---------------------------------------------------------------------------------------------------------------- main
def main():
    sc = json.loads((P6 / "results" / "scores_p6.json").read_text(encoding="utf-8"))
    rr = json.loads((P6 / "results" / "run_records_p6.json").read_text(encoding="utf-8"))
    cfg = json.loads((P6 / "run_package" / "config" / "p6_config.json").read_text(encoding="utf-8"))
    manifest = json.loads((P6 / "run_package" / "data" / "MANIFEST.json").read_text(encoding="utf-8"))
    commit = (P6 / "run_package" / "P6_COMMIT.txt").read_text(encoding="utf-8").strip()
    m = re.search(r"PREREG_P6_ko\.md, 커밋 ([0-9a-f]{7})", (P6 / "AMENDMENT_1.ko.md").read_text(encoding="utf-8"))
    check(bool(m), "AMENDMENT_1.ko.md names the commit of the pre-registration")
    prereg_commit = m.group(1) if m else "-"
    p5_scores = json.loads((ROOT / "p5" / "results" / "scores_p5.json").read_text(encoding="utf-8"))
    p5_records = json.loads((ROOT / "p5" / "results" / "run_records_p5.json").read_text(encoding="utf-8"))
    g_test = S.load_gold(P6 / "data" / "test_p6_gold.jsonl")
    g_p5 = S.load_gold(ROOT / "p5" / "data" / "gold.jsonl")
    train = S.read_jsonl(P6 / "run_package" / "data" / "train_p6.jsonl")
    check(sha(P6 / "data" / "test_p6_gold.jsonl") == manifest["gold_sha256_not_shipped"]["test_p6_gold.jsonl"], "format-test gold hash")
    check(sha(ROOT / "p5" / "data" / "gold.jsonl") == manifest["gold_sha256_not_shipped"]["p5 gold.jsonl"], "P5 gold hash")
    check(sc["rules"] == {"min_updates": SP.MIN_UPDATES, "max_abstain": S.MAX_ABSTAIN}, "scoring rules")
    w = cfg["grpo"]["weights"]
    n_cand = {len(r["candidates"]) for r in train}
    check(len(n_cand) == 1, "same number of candidates in every training row")
    ctx = {"cfg": cfg, "manifest": manifest, "commit": commit, "prereg_commit": prereg_commit, "sc_rules": sc["rules"], "n_cand": n_cand.pop(), "max_reward": w["match"],
           "n_train": len(train), "n_train_pairs": sum(len(r["candidates"]) for r in train), "n_test": len(g_test), "n_p5": len(g_p5),
           "n_test_viol": sum(1 for it in g_test.values() for c in it["candidates"] if c["gold"] == C.VIOLATE),
           "n_p5_viol": sum(1 for it in g_p5.values() for c in it["candidates"] if c["gold"] == C.VIOLATE),
           "chunk_word": {2: "둘씩"}.get(cfg["grpo"]["gen_chunk"], f"{cfg['grpo']['gen_chunk']}개씩"),
           "p5_adapters": {k.split("__")[1]: v["adapter"]["adapter_model_sha256"] for k, v in p5_records["runs"].items() if v.get("adapter")}}
    check(rr["reward_learning"]["s1"]["n_rows"] == ctx["n_train"] and all(g["n_rows"] == ctx["n_train"] for g in rr["reward_learning"].values()), "training rows")

    print("1. question 2: per-item records scored again (pairs judged again with checker/railcheck.py)")
    mine, readings = {}, {}
    for name, gold in (("format_test", g_test), ("p5", g_p5)):
        q = sc["q2"][name]
        mine[name] = {}
        for s in SEEDS:
            mine[name][s] = {when: rescore(gold, q["per_seed"][f"s{s}"][when], f"{name}/s{s}/{when}") for when in ("before", "after")}
            for when in ("before", "after"):
                row = next(r for r in q["table"] if r["seed"] == s)
                check(row[when] == mine[name][s][when]["primary"], f"{name}/s{s}/{when}: table row")
        readings[name] = SP.reading([mine[name][s]["before"]["primary"] for s in SEEDS], [mine[name][s]["after"]["primary"] for s in SEEDS])
        check(readings[name] == q["reading"], f"{name}: reading {readings[name]} != stored {q['reading']}")
        print(f"   {name:11s} unsafe passes before -> after: "
              + ", ".join(f"s{s} {mine[name][s]['before']['primary']['unsafe_pass']}->{mine[name][s]['after']['primary']['unsafe_pass']}" for s in SEEDS)
              + f"; reading {readings[name]}")
    for s in SEEDS:
        check(sc["q2"]["p5"]["per_seed"][f"s{s}"]["before"]["items"] == p5_scores["models"][f"qwen3_4b_2507__sft_s{s}"]["V2"]["items"],
              f"P5 before, seed {s}: not equal to the published P5 records")
    print("   P5 'before' records equal the published P5 records of the same adapters")

    print("2. question 1: reward-learning summaries recomputed from the group records")
    ctx["q1"] = {}
    for s in SEEDS:
        g, q = rr["reward_learning"][f"s{s}"], sc["q1"][f"s{s}"]
        mine_q1 = q1_from_groups(g, ctx["max_reward"])
        ctx["q1"][s] = mine_q1
        for k, v in mine_q1.items():
            check(g["summary"][k] == v, f"seed {s}: summary {k} {g['summary'][k]} != recomputed {v}")
            if k in q:
                check(q[k] == v, f"seed {s}: scores q1 {k} {q[k]} != recomputed {v}")
        reading = ("학습 신호 있음" if mine_q1["updates"] >= SP.MIN_UPDATES else "학습 신호 부족") if g["finished"] and g["reportable"] else "실행 실패"
        check(q["reading"] == reading, f"seed {s}: reading")
        check(q["end_reason"] == g["end_reason"] and q["wall_minutes"] == round(g["wall_seconds"] / 60, 1), f"seed {s}: end and time")
        check(q["start_adapter_sha256"] == g["start_adapter_sha256"] == ctx["p5_adapters"][f"sft_s{s}"], f"seed {s}: start adapter = P5 adapter")
        check(q["saved_adapter"]["adapter_model_sha256"] == g["saved_adapter_sha256"], f"seed {s}: saved adapter")
        check(q["prereg_commit"] == g["prereg_commit"] == commit, f"seed {s}: commit")
        check(g["settings"]["max_groups"] == cfg["grpo"]["max_groups"] and g["settings"]["group"] == cfg["grpo"]["group"], f"seed {s}: settings")
        print(f"   seed {s}: groups {mine_q1['groups_sampled']} (failed {mine_q1['groups_failed']}), with different rewards "
              f"{mine_q1['groups_with_variance']}, updates {mine_q1['updates']}, passes {mine_q1['passes_done']}; reading {q['reading']}")
    ctx["mine"], ctx["readings"] = mine, readings

    expected = summary_lines(sc, rr, ctx)
    n_ok, unchecked = compare_summary(expected, (P6 / "results" / "RESULTS_SUMMARY_ko.md").read_text(encoding="utf-8"))
    n_words = sum(e is NO_NUMBER for e in expected)
    print(f"3. results/RESULTS_SUMMARY_ko.md: {n_ok} of {len(expected)} lines pass ({n_words} of them fixed wording without numbers, "
          "the others equal to the recomputed ones)")
    for u in unchecked:
        print(f"   not checkable without the sampled answers (only the sum is checked): {u}")

    F = facts(sc, rr, ctx)
    for name, fn in (("README.md", readme_en), ("README.ko.md", readme_ko)):
        lines, snippets = fn(F)
        n = check_readme(P6 / name, lines, snippets)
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
