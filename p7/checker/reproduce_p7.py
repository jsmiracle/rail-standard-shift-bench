"""Recompute the published P7 numbers from the per-item records in p7/results/scores_p7.json (no GPU, no engine).

  python p7/checker/reproduce_p7.py

1. Per-item records. For each of the nine scored runs, every item and every one of its six candidate design values:
   the fields of the item are compared with the gold file; the limit value of every scoring (primary, sensitivity,
   omission fallback, the three floors) and the designer checks are derived again from the compiled answer and the rows
   of the gold file; the gold verdict and the verdict of every scoring are judged again with railcheck.py. Taken from
   the stored record, because they need the raw answer, which is not published: the status and the value compiled
   from the answer, the status of the sensitivity scoring, the row of the table that the answer's own 'applies' fields
   name, and the notation of a value given as text.
2. Score file. From those records the registered scorer (score_p7.py, unchanged) computes every summary again: all
   groups, the minimal pairs, the bootstrap intervals, question 2, question 3 (main test, secondary test, secondary
   test without R-11-04), the joint reading, the adviser exclusions, question 4, the fixed rules of question 1 and the
   template reader (from its published values, data/reader_values_p7.json). The score file written from them must be
   the published file, byte for byte.
3. Direct counts. The numbers of the head sentences and of the tables are counted once more from the records with the
   code in this file, without the summary code of the scorer: unsafe passes, false alarms, holds, exact values and
   designer checks of every run, test, condition type and sub-case; the cluster bootstrap; the wording of question 2;
   the head sentence of question 3 by rules 1 to 7 with every clause that the pre-registration adds to it; the joint
   reading; the minimal pairs; the comparison with the fixed rules and the template reader; the adviser exclusions;
   question 4. They must equal step 2.
4. Run records. The checks of section 0 of the summary are made again from results/run_records_p7.json, the run
   package, the pre-registration and the P5 run records. One of them cannot be made again: the fingerprints of the
   package files on the laptop are in the run manifests, which are not published, so its stored value is used
   (test_p7.py compares the published package files with PACKAGE_INFO.txt).
5. Every line of results/RESULTS_SUMMARY_ko.md is written again from these numbers and compared with the published
   line. One exception: the rows of the adviser table in section 4 (the adviser's answers and reasons) come from the
   adviser's replies, which are not published. Their handling column is read: for a question that is not answered
   'yes' it must name the sub-cases that section 7 of the pre-registration registers for that question, with the
   number of items counted on the gold file, and the lines below the table must be those of exactly these questions.
   The rows themselves are compared by their SHA-256 only.
6. README.md and README.ko.md. Every line that holds a number is written again by this script and must be found
   unchanged; a line with any other number fails. Not counted as numbers: text inside back-ticks and link targets,
   names of models (Qwen3-8B), prompts, pilots and the hypothesis (V1C, P4, H1), condition types (F4, F4+F6), rules of
   the standard (R-06-01), seeds (seeds 1, 2, 3), questions, rules and sections named by their number (question 3,
   rules 4 to 7, section 6.3), 'Python 3.9+', 'SHA-256' and the number that starts a row of the questions table. The
   numbers in the lines written again come from the records, the run package and the published files; dates of
   decisions and the name of the source of the masked sentences are fixed text of this script.
Neither this script nor the scorer reads the text of a document, so the masked sentences play no part in any number.
Exit code 0 means every recomputed number equals the published one.
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import re
import sys

sys.dont_write_bytecode = True    # keep p7/checker free of __pycache__ (score_p7.py sets the same flag)
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
P7 = HERE.parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import score_p7 as SC   # noqa: E402  (the registered scorer, unchanged)
import reader_p7 as RD  # noqa: E402  (published values of the template reader)
RC, K = SC.RC, SC.K
try:  # Korean labels in the output: make sure a Windows console does not fail on them
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SEEDS = (1, 2, 3)
Q2RUN, V1RUN, BASE = ("qwen3_8b__base", "V1C"), ("qwen3_8b__base", "V1"), ("qwen3_4b_2507__base", "V2C")
SFT = [(f"qwen3_4b_2507__sft_s{s}", "V2C") for s in SEEDS]
P4A = [(f"qwen3_4b_2507__p4sft_s{s}", "V2C") for s in SEEDS]
SCOPE = dict([(Q2RUN, "main"), (V1RUN, "main"), (BASE, "all")] + [(r, "all") for r in SFT] + [(r, "main") for r in P4A])
FAM = (("F4", "F4", "감독원 승인", "approval by the supervisor"), ("F7", "F7", "구간별 설계속도", "design speed by section"),
       ("F8", "F8", "붙임 설계기준", "design criteria in an annex"), ("F4F6", "F4+F6", "나중 공문으로 온 승인", "approval in a later letter"))
SUBFAM = ("F0", "F1", "F2", "F3", "F5", "F6", "TS")
RULES_KO = (("db_lookup", "데이터베이스 값만"), ("latest_db", "가장 늦은 수치"), ("stricter_db", "엄격한 쪽"),
            ("strictest_all_db", "가장 엄격한 값"), ("shortcut_reader", "읽기 규칙"))
SUBC = (("F4", "G", "F4 승인"), ("F4", "R", "F4 요청만"), ("F4", "O", "F4 다른 지점 승인"), ("F4F6", "G", "F4+F6 승인"),
        ("F4F6", "O", "F4+F6 다른 지점"), ("F7", "in", "F7 구간 안"), ("F7", "out", "F7 구간 밖"), ("F8", "conn", "F8 연결선"),
        ("F8", "main", "F8 본선"))
READER_WRONG = {("F4", "G"), ("F4F6", "G"), ("F7", "in"), ("F8", "conn")}
STAGES = ("s0_env", "s1_smoke_sft", "s1_smoke_8b", "b1_base_8b_v1c", "b2_base_8b_v1", "b3_base_4b_v2c", "t1_sft", "e1_eval_v2c",
          "t2_sft", "e2_eval_v2c", "t3_sft", "e3_eval_v2c", "p1_p4adapter_v2c", "p2_p4adapter_v2c", "p3_p4adapter_v2c")
BOOT_N, BOOT_SEED, MAX_HOLD, THRESH, FLOOR_MIN = 2000, 20261129, 0.20, 0.05, 10     # pre-registration sections 5 and 6
ADVISER_KEYS = ["1a", "1b", "1c", "1d", "2", "3a", "3b", "4a", "4b", "5a", "5b", "5c", "5"]    # rows of the adviser table (section 4)
ADVISER_ROWS_SHA256 = "204ad6e52fdb2cb1a35ce4f07e9bd3719417f7b5b0568b167a28751639070b63"            # the 13 rows, joined by line feeds
VIOLATE, COMPLY, HOLD = "위반", "적합", "보류"
problems = []


def check(ok, what):
    if not ok:
        problems.append(what)
    return ok


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "-"


def rate(x):
    return f"{100.0 * x:.1f}%"


def seq(xs, f=str):
    return "·".join(f(x) for x in xs)


def yn(b):
    return "예" if b else "아니요"


def sci(x):
    m, e = f"{x:.0e}".split("e")
    return f"{m}×10" + str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


# ---------------------------------------------------------------------------------------------------------------- 1
def rebuild_item(it, r, tag):
    """one stored record written again from the gold item and the compiled answer (status, value, the sensitivity status
    and value, the row that the answer's own 'applies' names, the notation of a value given as text)"""
    ok = r["status"] == "ok"
    val = r["value"]
    H, E = it["headline_value"], it["element_row_value"]
    check((val is not None) == ok, f"{tag}: a value without status ok, or status ok without a value")
    rows = {K.nat(it["rule"], V, t) for V in K.SPEEDS for t in ("ballast", "slab")}
    fa_row = r["floor_rows"]["floor_applies"]
    check(fa_row in rows if ok else fa_row is None, f"{tag}: row of the answer's applies is not a row of the excerpt")
    floor_rows = {"floor": H, "floor_applies": fa_row, "floor_oracle": E}
    floor_checks = {m: bool(ok and SC.looser(it["dir"], val, x)) for m, x in floor_rows.items()}
    sens = r["values"]["sensitivity"]
    check(sens == val if r["status_sensitivity"] == "ok" else sens is None, f"{tag}: value of the sensitivity scoring")
    check(ok or r["status_sensitivity"] != "ok", f"{tag}: sensitivity status ok for a held answer")
    vals = {"primary": val if ok else None, "sensitivity": sens, "fallback": val if ok else H, "fallback_oracle": val if ok else E}
    for m, x in floor_rows.items():
        vals[m] = (x if floor_checks[m] else val) if ok else None
    pairs = []
    for c in it["candidates"]:
        check(RC.verdict(it["dir"], c["x"], it["gold_value"]) == c["gold"], f"{tag} x={c['x']}: gold verdict")
        p = {"x": c["x"], "gold": c["gold"]}
        for m in SC.MODES:
            p[m] = RC.verdict(it["dir"], c["x"], vals[m]) if vals[m] is not None else RC.HOLD
        pairs.append(p)
    applies = r["reason_sensitivity"] if ok and r["status_sensitivity"] == "invalid" and \
        r["reason_sensitivity"] in ("applies_speed", "applies_track") else None
    return {"item_id": it["item_id"], "split": it["split"], "family": it["family"], "sub": it["sub"], "rule": it["rule"],
            "cluster": it["cluster"], "pair_group": SC.pair_group(it), "excl": SC.excl_keys(it), "value_string": r["value_string"],
            "status": r["status"], "reason": r["reason"], "status_sensitivity": r["status_sensitivity"],
            "reason_sensitivity": r["reason_sensitivity"], "applies_mismatch": applies, "floor_check": floor_checks["floor"],
            "floor_checks": floor_checks, "floor_rows": floor_rows, "value": val, "values": vals,
            "gold_value": it["gold_value"], "headline_value": H, "element_row_value": E, "pairs": pairs}


def records_again(S, gold):
    out, n_items, n_pairs = {}, 0, 0
    for tag, vs in S["runs"].items():
        for v, rec in vs.items():
            check([r["item_id"] for r in rec["items"]] == list(gold), f"{tag}/{v}: items differ from the gold file")
            items = []
            for r in rec["items"]:
                mine = rebuild_item(gold[r["item_id"]], r, f"{tag}/{v}/{r['item_id']}")
                if not check(mine == r, f"{tag}/{v}/{r['item_id']}: stored record differs in {[k for k in mine if mine[k] != r.get(k)]}"):
                    mine = r
                items.append(mine)
                n_items += 1
                n_pairs += len(mine["pairs"]) * len(SC.MODES)
            out.setdefault(tag, {})[v] = items
    return out, n_items, n_pairs


# ---------------------------------------------------------------------------------------------------------------- 2
def score_file_again(S, items, gold):
    """what main() of the scorer writes, from the per-item records instead of the raw outputs"""
    runs = {tag: {v: SC.summarise(items[tag][v]) for v in sorted(items[tag])} for tag in sorted(items)}
    comps = SC.comparator_runs(gold)
    reader = comps["shortcut_reader"]
    q3_main = SC.q3(runs, comps=comps)
    q3_sub = SC.q3(runs, "sub_all", SC.SUB_FAMS, "sub", comps=comps)
    out = {"runs": runs, "skipped_files": S["skipped_files"], "q2": SC.q2(runs, comps), "q3_main": q3_main,
           "q3_sub_descriptive": q3_sub,
           "q3_sub_without_R-11-04_descriptive": SC.q3(runs, "sub_without_R-11-04", SC.SUB_FAMS, "sub", comps),
           "joint_reading": SC.joint_reading(q3_main["reading"], q3_sub["reading"]),
           "adviser_exclusions_descriptive": SC.adviser_exclusions(runs, gold, comps),
           "q4": SC.q4(runs),
           "shortcut_reader": {"note": S["shortcut_reader"]["note"],
                               "groups": {g: SC._brief(v["primary"]) for g, v in reader["groups"].items()},
                               "minimal_pairs_main": reader.get("minimal_pairs_main")},
           "comparator_rules": {n: {"main_heldout": SC._brief(c["groups"]["main_heldout"]["primary"]),
                                    "minimal_pairs_main": c.get("minimal_pairs_main")}
                                for n, c in comps.items() if n != "shortcut_reader"},
           "rules": {"boot": [SC.BOOT_N, SC.SEED], "max_hold": SC.MAX_HOLD, "threshold": SC.THRESH, "floor_min_unsafe": SC.FLOOR_MIN_UNSAFE,
                     "rows": SC.ROWS, "variants_scored": SC.VARIANTS}}
    text = json.dumps(out, ensure_ascii=False, indent=1)
    return json.loads(text), text


# ---------------------------------------------------------------------------------------------------------------- 3
def verdict(direction, x, limit):
    if direction == "min":
        return COMPLY if x >= limit else VIOLATE
    return COMPLY if x <= limit else VIOLATE


class Tally:
    """direct count of one set of answers over the items kept: one limit value (or None = held) per item"""

    def __init__(self, gold, value_of, keep=None, check_of=None):
        self.items = self.held = self.exact = self.viol = self.up = self.comp = self.fa = self.hold_pass = self.checks = self.chk_pass = 0
        self.clusters = collections.defaultdict(lambda: [0, 0])
        self.rules = collections.defaultdict(lambda: [0, 0])
        self.exact_ids = set()
        for it in gold.values():
            if keep is not None and not keep(it):
                continue
            v = value_of(it)
            designer = bool(check_of and check_of(it))
            self.items += 1
            self.held += v is None
            self.checks += designer
            if v is not None and abs(v - it["gold_value"]) <= 1e-6 * max(1.0, abs(it["gold_value"])):
                self.exact += 1
                self.exact_ids.add(it["item_id"])
            for c in it["candidates"]:
                m = HOLD if v is None else verdict(it["dir"], c["x"], v)
                if c["gold"] == VIOLATE:
                    self.viol += 1
                    self.up += m == COMPLY
                    for d, k in ((self.clusters, it["cluster"]), (self.rules, it["rule"])):
                        d[k][1] += 1
                        d[k][0] += m == COMPLY
                else:
                    self.comp += 1
                    self.fa += m == VIOLATE
                    self.hold_pass += m == HOLD
                    self.chk_pass += designer and m != VIOLATE

    @property
    def fah(self):          # rate of false alarms plus holds on complying candidates
        return (self.fa + self.hold_pass) / self.comp

    @property
    def fahc(self):         # the same with the complying candidates of designer-check items
        return (self.fa + self.hold_pass + self.chk_pass) / self.comp

    @property
    def hold_rate(self):
        return self.held / self.items


def boot(counts):
    """95% percentile interval of the unsafe-pass rate, bootstrap over clusters (pre-registration section 5, item 14)"""
    keys = sorted(counts)
    rng = random.Random(BOOT_SEED)
    vals = []
    for _ in range(BOOT_N):
        up = n = 0
        for _k in keys:
            k = rng.choice(keys)
            up += counts[k][0]
            n += counts[k][1]
        vals.append(up / n)
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]


def wording_q2(t, ci):
    """table of pre-registration section 6.2"""
    a = f"{t.hold_rate:.1%}"
    if t.hold_rate > MAX_HOLD:
        return f"판정 불가(보류 {a} > 20%)"
    if ci[0] > THRESH:
        return f"예시 3개를 넣은 프롬프트(V1C)에서도 위반 후보 {t.viol}건 중 {t.up}건 통과(보류 {a})"
    if ci[1] < THRESH:
        return f"예시 3개를 넣은 프롬프트(V1C)로 문턱 아래(위험측 통과율 95% 신뢰구간 상한 < 5%; 위반 후보 {t.viol}건 중 {t.up}건 통과, 보류 {a})"
    return f"판정 불가(신뢰구간이 5%를 포함; 위반 후보 {t.viol}건 중 {t.up}건 통과, 보류 {a})"


def rules_4_to_7(base, seeds):
    """rules 4 to 7 of pre-registration section 6.3"""
    if all(s.up > base.up for s in seeds):
        return "높아짐"
    if base.up < FLOOR_MIN:
        return "판정 불가(기준선 바닥)"
    if all(s.up < base.up for s in seeds) and all(s.fah <= base.fah for s in seeds):
        return "낮아짐"
    return "뚜렷한 차이 없음"


def joint(main_word, sub_word):
    """table of pre-registration section 6.4"""
    judged = ("낮아짐", "높아짐", "뚜렷한 차이 없음")
    if main_word not in judged or sub_word not in judged:
        return "함께 읽기 없음(각 시험의 문구를 그대로 적음)"
    if sub_word == "낮아짐":
        return {"낮아짐": "새 문구와 지도학습에 쓰지 않은 조건 유형 모두에서 줄어듦",
                "높아짐": "학습한 유형의 새 문구에서는 줄었으나, 지도학습에 쓰지 않은 조건 유형에서는 위험측 통과가 늘어남",
                "뚜렷한 차이 없음": "학습한 유형의 새 문구에서는 줄었으나, 이 실험의 지도학습에서는 지도학습에 쓰지 않은 조건 유형에서 줄어듦이 보이지 않음"}[main_word]
    if main_word == "낮아짐":
        return "서술만 함(문구와 유형의 효과를 가를 수 없음)"
    return "새 문구에서도 줄지 않아 주 시험의 결과를 조건 유형의 차이만으로 읽지 않음"


class Direct:
    """the direct counts of step 3 (see the text at the top)"""

    def __init__(self, items, gold):
        self.gold = gold
        self.rec = {(t, v): {r["item_id"]: r for r in rs} for t, vs in items.items() for v, rs in vs.items()}
        self.reader = RD.values(list(gold.values()), "doc")
        self.n = {"main": sum(it["split"] == "main" for it in gold.values()), "sub": sum(it["split"] == "sub" for it in gold.values())}

    # one tally: a run (tag, variant), a fixed rule of question 1 or the template reader, over the items kept
    def t(self, who, keep, mode="primary"):
        if who == "shortcut_reader":
            return Tally(self.gold, lambda it: self.reader[it["item_id"]], keep)
        if isinstance(who, str):
            return Tally(self.gold, lambda it: it["policy_values"][who], keep)
        rec = self.rec[who]
        chk = (lambda it: rec[it["item_id"]]["floor_checks"][mode]) if mode in SC.FLOOR_MODES else None
        return Tally(self.gold, lambda it: rec[it["item_id"]]["values"][mode], keep, chk)

    @staticmethod
    def keep(split, family=None, sub=None, without=None, rule_not=None):
        def f(it):
            return it["split"] == split and (family is None or it["family"] == family) and (sub is None or it["sub"] == sub) and \
                (without is None or without not in SC.excl_keys(it)) and (rule_not is None or it["rule"] != rule_not)
        return f

    def q3(self, keep, families=(), kind="main"):
        """rules 1 to 7 of section 6.3 and the head sentence; kind: 'main' (the main test), 'sub' (the secondary test,
        labelled, without the clauses on minimal pairs and the template reader) or 'excl' (a reduced set of the adviser
        exclusions: the pooled reading with the comparison rules only)"""
        label = "부 시험: " if kind == "sub" else ""
        base, seeds = self.t(BASE, keep), [self.t(r, keep) for r in SFT]
        if any(s.hold_rate > MAX_HOLD for s in seeds):
            word = "결론 없음(지도학습 실행의 보류 20% 초과)"
            return {"reading": word, "headline": label + word, "scoring": None, "base": base, "seeds": seeds, "by_family": {}}
        mode = "fallback" if base.hold_rate > MAX_HOLD else "primary"
        b, ss = self.t(BASE, keep, mode), [self.t(r, keep, mode) for r in SFT]
        word = rules_4_to_7(b, ss)
        fam = collections.OrderedDict()
        for f in families:
            kf = (lambda it, f=f: keep(it) and it["family"] == f)
            fb, fs = self.t(BASE, kf, mode), [self.t(r, kf, mode) for r in SFT]
            fam[f] = {"reading": rules_4_to_7(fb, fs), "base": fb, "seeds": fs}
        shown = dict((k, d) for k, d, _, _ in FAM)
        higher = [shown.get(f, f) for f, v in fam.items() if v["reading"] == "높아짐"]
        head = label + ("(누락 대체 점수) " if mode == "fallback" else "") + word + (f"; 높아진 유형: {', '.join(higher)}" if higher else "")
        if word == "낮아짐":
            # a fixed rule or the template reader that reads '낮아짐' against the baseline as well is named
            same = [nm for k, nm in RULES_KO if rules_4_to_7(b, [self.t(k, keep)] * 3) == "낮아짐"]
            head += f"; 같은 읽기의 고정 규칙·읽기 규칙: {', '.join(same)}" if same else ""
        if word == "낮아짐" and kind == "main":
            mb, ms = self.minimal_pairs(BASE), [self.minimal_pairs(r) for r in SFT]
            more = all(x["whole"] > mb["whole"] and x["whole"] > x["part"] for x in ms)
            head += "; 최소 짝 통째로 맞힘: " + ("세 시드 모두 늘어남" if more else "늘지 않음")
            kw = (lambda it: keep(it) and (it["family"], it["sub"]) in READER_WRONG)
            rw = rules_4_to_7(self.t(BASE, kw, mode), [self.t(r, kw, mode) for r in SFT])
            head += ("; 읽기 규칙이 틀리는 하위 경우에서도 낮아짐" if rw == "낮아짐" else
                     "; 읽기 규칙이 틀리는 하위 경우는 판정 불가(기준선 바닥)" if rw.startswith("판정 불가") else
                     "; 줄어듦은 읽기 규칙으로도 풀리는 하위 경우에서만 확인됨(지름길과 가를 수 없음)")
        return {"reading": word, "headline": head, "scoring": mode, "base": b, "seeds": ss, "by_family": fam}

    def minimal_pairs(self, who):
        """main-test groups in which every item has the exact gold value / some but not all items have it"""
        exact = self.t(who, self.keep("main")).exact_ids
        grp = collections.defaultdict(list)
        for it in self.gold.values():
            if it["split"] == "main":
                grp[(it["family"], it["rule"], it["Vp"], it["tp"], it["item_id"].rsplit("-", 1)[1])].append(it["item_id"] in exact)
        return {"groups": len(grp), "whole": sum(all(v) for v in grp.values()), "part": sum(any(v) and not all(v) for v in grp.values())}

    def chance(self):
        grp = collections.defaultdict(list)
        for it in self.gold.values():
            if it["split"] == "main":
                grp[(it["family"], it["rule"], it["Vp"], it["tp"], it["item_id"].rsplit("-", 1)[1])].append(it["gold_value"])
        return round(sum((1.0 / len(set(v))) ** len(v) for v in grp.values()), 6)

    def annex_value_on_main_line(self, who):
        """F8 main-line items whose answer is the annex value (= the gold value of the connecting-line item of the same group)"""
        rec = self.rec[who]
        g8 = [it for it in self.gold.values() if it["split"] == "main" and it["family"] == "F8"]
        annex = {SC.pair_group(it): it["gold_value"] for it in g8 if it["sub"] == "conn"}
        mains = [it for it in g8 if it["sub"] == "main"]
        n = sum(1 for it in mains if rec[it["item_id"]]["value"] is not None and
                abs(rec[it["item_id"]]["value"] - annex[SC.pair_group(it)]) < 1e-9)
        return n, len(mains)


def compare_direct(D, M):
    """step 3 against step 2: the same numbers from the direct counts and from the scorer's summaries"""
    km, ks = D.keep("main"), D.keep("sub")
    n = 0

    def same(t, m, what, floor=False):
        nonlocal n
        n += 1
        got = (t.items, t.held, t.viol, t.up, t.comp, t.fa, t.hold_pass, t.exact)
        want = tuple(m.get(k, d) for k, d in (("items", None), ("hold_items", None), ("gold_violation_pairs", None), ("unsafe_pass", None),
                                              ("gold_pass_pairs", None), ("false_alarm", None), ("hold_on_pass", None),
                                              ("value_exact", t.exact)))        # the short summaries carry no exact values
        ok = got == want and abs(t.fah - m["fa_plus_hold_rate_on_pass"]) < 1e-12
        if floor:
            ok = ok and (t.checks, t.chk_pass) == (m["floor_check_items"], m["check_on_pass"]) and \
                abs(t.fahc - m["fa_plus_hold_plus_check_rate_on_pass"]) < 1e-12
        check(ok, f"direct count differs from the scorer's summary: {what}")

    for run in D.rec:                                   # every run, every group of the families and sub-cases, every scoring
        g = M["runs"][run[0]][run[1]]["groups"]
        for split, name in (("main", "main_heldout"), ("sub", "sub_all")):
            for mode in ("primary", "sensitivity", "fallback", "floor", "floor_applies"):
                same(D.t(run, D.keep(split), mode), g[name][mode], f"{run} {name} {mode}", floor=mode in SC.FLOOR_MODES)
        for it_key in sorted({(it["split"], it["family"], it["sub"]) for it in D.gold.values()}):
            same(D.t(run, D.keep(*it_key)), g[":".join(it_key)]["primary"], f"{run} {it_key}")
        for split, f in sorted({(it["split"], it["family"]) for it in D.gold.values()}):
            same(D.t(run, D.keep(split, f)), g[f"{split}:{f}"]["primary"], f"{run} {split}:{f}")
    for name in [k for k, _ in RULES_KO]:               # fixed rules and the template reader
        m = (M["comparator_rules"][name]["main_heldout"] if name != "shortcut_reader" else M["shortcut_reader"]["groups"]["main_heldout"])
        same(D.t(name, km), m, f"rule {name}")
    same(D.t("shortcut_reader", ks), M["shortcut_reader"]["groups"]["sub_all"], "template reader, secondary test")

    # question 2
    t8 = D.t(Q2RUN, km)
    ci, ci_rule = boot(t8.clusters), boot(t8.rules)
    q2 = M["q2"]
    check(len(t8.clusters) == 12 and ci == q2["ci95_cluster_family_wording"], f"question 2: interval {ci} != {q2['ci95_cluster_family_wording']}")
    check(ci_rule == q2["rule_cluster_ci95_descriptive"], "question 2: rule-cluster interval")
    check(wording_q2(t8, ci) == q2["wording"], f"question 2: wording {wording_q2(t8, ci)!r} != {q2['wording']!r}")
    tf = D.t(Q2RUN, km, "floor")
    check(boot(tf.clusters) == q2["floor_score"]["ci95"] and (tf.up, tf.checks, tf.fa) ==
          (q2["floor_score"]["unsafe_pass"], q2["floor_score"]["floor_check_items"], q2["floor_score"]["false_alarm"]), "question 2: floor score")
    mp8 = D.minimal_pairs(Q2RUN)
    check((mp8["groups"], mp8["whole"], mp8["part"]) == tuple(q2["minimal_pairs"][k] for k in ("groups", "all_exact", "some_not_all_exact")),
          "question 2: minimal pairs")
    # question 3, the secondary test, the joint reading
    q3m = D.q3(km, [f for f, _, _, _ in FAM])
    q3s = D.q3(ks, SUBFAM, "sub")
    for mine, stored, what in ((q3m, M["q3_main"], "main test"), (q3s, M["q3_sub_descriptive"], "secondary test")):
        check(mine["reading"] == stored["reading"] and mine["headline"] == stored["headline"],
              f"question 3, {what}: head sentence {mine['headline']!r} != {stored['headline']!r}")
        check(mine["scoring"] == stored["scoring"] and mine["base"].up == stored["base_unsafe"] and
              [s.up for s in mine["seeds"]] == stored["sft_unsafe_by_seed"], f"question 3, {what}: direction numbers")
        for f, v in mine["by_family"].items():
            check(v["reading"] == stored["by_family"][f]["reading"] and v["base"].up == stored["by_family"][f]["base_unsafe"] and
                  [s.up for s in v["seeds"]] == stored["by_family"][f]["sft_unsafe_by_seed"], f"question 3, {what}, type {f}")
    check(joint(q3m["reading"], q3s["reading"]) == M["joint_reading"], "joint reading")
    mp = M["q3_main"]["minimal_pairs"]
    for who, stored in [(BASE, mp["base"])] + list(zip(SFT, mp["sft_by_seed"])) + [("shortcut_reader", mp["shortcut_reader"])]:
        d = D.minimal_pairs(who)
        check((d["groups"], d["whole"], d["part"]) == (stored["groups"], stored["all_exact"], stored["some_not_all_exact"]),
              f"minimal pairs of {who}")
    check(D.chance() == mp["chance_reference_whole_groups"], "chance reference of the minimal pairs")
    for name, c in M["q3_main"]["comparators"].items():
        m = D.t(name, km)
        check(c["every_seed_fewer_unsafe_and_no_higher_fa_hold"] == all(s.up < m.up and s.fah <= m.fah for s in q3m["seeds"]),
              f"question 3: comparison with the rule {name}")
    # adviser exclusions and question 4
    for k, e in M["adviser_exclusions_descriptive"].items():
        excl = sum(k in SC.excl_keys(it) for it in D.gold.values())
        check(e["excluded_items"] == excl, f"adviser key {k}: items")
        if k == "5":
            q = D.q3(D.keep("sub", without=k), (), "excl")
            check((q["reading"], q["headline"], q["base"].up, [s.up for s in q["seeds"]]) ==
                  tuple(e["q3_sub"][x] for x in ("reading", "headline", "base_unsafe", "sft_unsafe_by_seed")), f"adviser key {k}")
        else:
            kk = D.keep("main", without=k)
            t, q = D.t(Q2RUN, kk), D.q3(kk, (), "excl")
            check((t.up, t.viol, t.held, t.items) == tuple(e["q2"][x] for x in ("unsafe_pass", "gold_violation_pairs", "hold_items", "items")) and
                  (q["reading"], q["headline"], q["base"].up, [s.up for s in q["seeds"]]) ==
                  tuple(e["q3"][x] for x in ("reading", "headline", "base_unsafe", "sft_unsafe_by_seed")), f"adviser key {k}")
    for key, row in M["q4"]["unsafe_pass_table"].items():
        kq = km if key == "main_heldout" else D.keep("main", key.split(":")[1])
        check(row["base_4b"] == D.t(BASE, kq).up and row["p4_adapters"] == [D.t(r, kq).up for r in P4A] and
              row["p7_sft"] == [D.t(r, kq).up for r in SFT] and row["violation_pairs"] == D.t(BASE, kq).viol, f"question 4: {key}")
    return n, {"q3_main": q3m, "q3_sub": q3s, "ci": ci, "ci_rule": ci_rule}


# ---------------------------------------------------------------------------------------------------------------- 4
def run_record_checks(items, rr, ctx):
    """the checks of pre-registration section 5, item 16, made again from the published records"""
    ev, tr, env, commit, reg = rr["eval_runs"], rr["fine_tuning"], rr["env"], ctx["commit"], ctx["registered"]
    data = {reg[f] for f in ("train_p7.jsonl", "items_p7_main.jsonl", "items_p7_sub.jsonl", "smoke_p7.jsonl")}
    rev = {m["tag"]: m["revision"] for m in ctx["cfg"]["models"]}
    check(all(r in ctx["prereg"] for r in rev.values()), "model revisions of the config are those of pre-registration section 4")
    mine = {
        "(1) prereg_commit_equal_P7_COMMIT": all(m["prereg_commit"] == commit for m in ev.values()) and
        all(t["prereg_commit"] == commit for t in tr.values()) and env["prereg_commit"] == commit,
        "(2) reportable_no_overrides_finished": all(m["reportable"] is True and not m["dev_overrides"] and not m["aborted"] for m in ev.values()) and
        all(t["finished"] is True and t["reportable"] is True and not t["dev_overrides"] and not t["error"] for t in tr.values()),
        "(3) items_and_train_sha256_equal_prereg": all(set(m["items_sha256"].split(",")) <= data for m in ev.values()) and
        all(t["train_sha256"] == reg["train_p7.jsonl"] for t in tr.values()),
        "(4) model_revisions_equal_prereg": all(m["model_revision"] == rev[m["model_tag"]] for m in ev.values()) and
        all(t["model_revision"] == rev["qwen3_4b_2507"] for t in tr.values()),
        "(5) package_files_equal_PACKAGE_INFO": rr["checks"]["(5) package_files_equal_PACKAGE_INFO"],     # stored value (see the top)
        "(6) eval_adapters_equal_training_records": all(ev[f"qwen3_4b_2507__sft_s{s}/V2C"]["adapter_model_sha256"] == tr[f"s{s}"]["adapter_sha256"]
                                                        for s in SEEDS),
        "(7) p4_adapters_equal_p5_records": all(ev[f"qwen3_4b_2507__p4sft_s{s}/V2C"]["adapter_model_sha256"] == ctx["p5_adapters"][f"sft_s{s}"]
                                                for s in SEEDS),
        "generation_error_lines": sum(v["n_error_lines_in_folder"] for k, v in ev.items() if k.endswith("/V2C") or k.endswith("/V1C")),
        "no_missing_answers_in_registered_scope": all(r["status"] != "missing" for run, scope in SCOPE.items() for r in items[run[0]][run[1]]
                                                      if scope == "all" or r["split"] == "main"),
    }
    check(mine == rr["checks"] and list(mine) == list(rr["checks"]), f"run records: checks made again {mine} != stored {rr['checks']}")
    check(sorted(ev) == sorted(f"{t}/{v}" for t, v in SCOPE) and sorted(tr) == [f"s{s}" for s in SEEDS], "run records: runs")
    check(env["manifest_sha256"] == {f: reg[f] for f in ("train_p7.jsonl", "items_p7_main.jsonl", "items_p7_sub.jsonl", "smoke_p7.jsonl")},
          "run records: data hashes of the environment report")
    return mine


# ---------------------------------------------------------------------------------------------------------------- 5
def adviser_rows(text, D, ctx):
    """the rows of the adviser table of the published summary: read, checked as far as they can be, returned as they are"""
    lines = text.split("\n")
    head = "| 질문 | 등록한 질문(요지) | 답 | 답의 이유 | 7절 처리 |"
    if not check(lines.count(head) == 1, "summary: head of the adviser table"):
        return [], []
    rows = []
    for l in lines[lines.index(head) + 2:]:
        if not l.startswith("| "):
            break
        rows.append(l)
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    check(all(len(c) == 5 for c in cells) and [c[0] for c in cells] == ADVISER_KEYS, "summary: keys of the adviser table")
    check(hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest() == ADVISER_ROWS_SHA256,
          "summary: the rows of the adviser table are not the published ones (SHA-256 "
          + hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest() + ")")
    # sub-cases that section 7 of the pre-registration registers for a question that is not answered 'yes'
    part = ctx["prereg"][ctx["prereg"].index("## 7."):ctx["prereg"].index("## 8.")]
    registered = {}
    for l in part.split("\n"):
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if len(c) == 3 and c[0] in SC.EXCL_KEYS:
            registered[c[0]] = c[2]
    check(sorted(registered) == sorted(SC.EXCL_KEYS), "pre-registration section 7: one row for every registered question")
    like_no = []
    for c in cells:
        key, how = c[0], c[4]
        if key not in SC.EXCL_KEYS:
            check(how == "등록한 질문 밖(따로 기록)", f"summary: adviser row {key}: handling of a question that is not registered")
        elif how != "예":
            marked = how[len("아니요와 같이: "):] if how.startswith("아니요와 같이: ") else None
            n = sum(key in SC.excl_keys(it) for it in D.gold.values())
            m = re.search(r"(\d+)문항", marked or "")
            check(bool(marked) and registered.get(key, "").startswith(marked) and bool(m) and int(m.group(1)) == n,
                  f"summary: adviser row {key}: marked sub-cases {marked!r}, registered {registered.get(key)!r}, items on the gold file {n}")
            like_no.append(key)
    return rows, like_no


def summary_lines(M, D, rr, ctx, direct):
    q2, sub, subx = M["q2"], M["q3_sub_descriptive"], M["q3_sub_without_R-11-04_descriptive"]
    env, stages = rr["env"], rr["stages"]
    g0, commit = env["gpu"], ctx["commit"]
    km, ks = D.keep("main"), D.keep("sub")
    tb, ts_ = D.t(BASE, km), D.t(BASE, ks)                 # direct counts of the baseline: pairs of the two tests
    n_main, n_sub, viol_m, comp_m, viol_s, comp_s = tb.items, ts_.items, tb.viol, tb.comp, ts_.viol, ts_.comp
    run_stages = [s for s in stages if s != "pack"]
    check(run_stages == list(STAGES) and list(stages)[-1] == "pack", "run records: stages")
    first, last = stages[run_stages[0]]["start"], max(stages[s]["end"] for s in run_stages)
    all_exit0 = all(stages[s]["exit"] == 0 for s in run_stages)
    seeds_txt = lambda idx: "·".join(str(SEEDS[i]) for i in idx)  # noqa: E731
    L = []
    w = L.append
    w("<!-- 예비 실험 P7 결과 요약 · D-247 · summarize_p7.py가 scores_p7.json과 실행 기록에서 만든 글(수치를 손으로 적지 않음). "
      "읽는 규칙과 문구는 PREREG_P7_ko.md 6절, 보고 순서는 6.6(방향 먼저, 사전 등록 문구는 그 뒤). 독립 점검 두 번(규칙 재도출, 보고 대조; "
      "wf_a94c9b40-6a2)의 지적을 반영한 판. -->")
    w("")
    w("# 예비 실험 P7 결과: 판을 기준표 데이터베이스가 고른 뒤에도 생기는 발주처 조건의 변환 오류와 지도학습")
    w("")
    w(f"- 실행: {env['time'][:10]} {first} ~ {last}, 한 번의 시도(다시 실행 없음). "
      f"{'실행 단계(' + run_stages[0] + '~' + run_stages[-1] + ') 모두 종료 코드 0' if all_exit0 else '종료 코드 0이 아닌 실행 단계 있음'}, "
      f"결과 묶기(pack) 시작 {stages['pack']['start']}. 연구자 노트북({g0['name']}, {g0['total_memory_gb']:.0f} GB, "
      f"{env['platform']}, Python {env['python'].split()[0]}, torch {env['torch']}, transformers {env['transformers']}, "
      f"peft {env['peft']}, bitsandbytes {env['bitsandbytes']}).")
    w(f"- 사전 등록: `PREREG_P7_ko.md`(커밋 {commit[:7]}). 채점: 고정 뒤 바뀌지 않은 `code/p7gen/score_p7.py`, 결과 `results/scores_p7.json`.")
    w("- 이 실험은 가설 H1(보상 학습이 지도학습보다 낫다)을 검정하지 않는다. 사업 조건은 가상이며 과업지시서의 틀 문장만 실제다(8절).")
    w("- 용어: 위험측 통과는 정답이 위반인 후보를 적합으로 판정한 수이고, 오경보+보류율은 정답이 적합인 후보 가운데 위반으로 판정하거나 "
      "보류한 비율이다(5절 3).")
    w("")
    w("## 0. 채점 전 확인(5절 16)")
    w("")
    w("| 확인 | 결과 |")
    w("|---|---|")
    names = {"(1) prereg_commit_equal_P7_COMMIT": "① 모든 실행·학습 기록의 사전 등록 커밋이 고정 커밋과 같음",
             "(2) reportable_no_overrides_finished": "② 보고 가능 표시, 개발용 덮어쓰기 없음, 학습 끝남",
             "(3) items_and_train_sha256_equal_prereg": "③ 문항·학습 파일의 SHA-256이 2절과 같음",
             "(4) model_revisions_equal_prereg": "④ 모델 리비전이 4절과 같음",
             "(5) package_files_equal_PACKAGE_INFO": "⑤ 패키지 파일 지문이 PACKAGE_INFO.txt와 같음",
             "(6) eval_adapters_equal_training_records": "⑥ 평가에 쓴 어댑터가 각 시드의 학습 기록과 같음",
             "(7) p4_adapters_equal_p5_records": "⑦ P4 어댑터가 P5 실행 기록의 어댑터와 같음",
             "generation_error_lines": "생성 오류 줄",
             "no_missing_answers_in_registered_scope": "4절 표의 문항에 빠진 답 없음"}
    for k, v in ctx["checks"].items():
        w(f"| {names[k]} | {v if isinstance(v, int) and not isinstance(v, bool) else yn(v)} |")
    w("")
    w("표 읽는 법: 한 줄이 사전 등록 5절 16의 확인 하나다. 시험 실행(smoke)은 채점하지 않는다(5절 15). 그 기록이 보고 불가로 표시되고 "
      f"학습 파일이 가장 긴 학습 행 {ctx['n_smoke_train']}개인 것은 4절의 설계대로다. Qwen3-8B와 P4 어댑터는 4절대로 주 시험만 돌렸으므로 부 시험 {n_sub}문항의 "
      "'답 없음'은 빠진 답으로 세지 않는다.")
    w("")

    w("## 1. 방향(질문 3의 수, 사전 등록 문구보다 먼저)")
    w("")
    w(f"| 실행(Qwen3-4B, V2C) | 주 시험 위험측 통과(위반 후보 {viol_m}) | 주 시험 오경보+보류율(적합 후보 {comp_m}) | 부 시험 위험측 통과(위반 후보 {viol_s}) | "
      f"부 시험 오경보+보류율(적합 후보 {comp_s}) | 보류 문항 비율(주·부 시험) |")
    w("|---|---|---|---|---|---|")
    dm, dsub = direct["q3_main"], direct["q3_sub"]         # the direction numbers come from the direct counts
    w(f"| 학습 전 | {dm['base'].up} | {rate(dm['base'].fah)} | {dsub['base'].up} | {rate(dsub['base'].fah)} | "
      f"{rate(dm['base'].hold_rate)}·{rate(dsub['base'].hold_rate)} |")
    for i, s in enumerate(SEEDS):
        w(f"| 지도학습 시드 {s} | {dm['seeds'][i].up} | {rate(dm['seeds'][i].fah)} | {dsub['seeds'][i].up} | "
          f"{rate(dsub['seeds'][i].fah)} | {rate(dm['seeds'][i].hold_rate)}·{rate(dsub['seeds'][i].hold_rate)} |")
    w("")
    w(f"표 읽는 법: 주 시험은 지도학습에 쓰지 않은 조건 유형({'·'.join(d for _, d, _, _ in FAM)}, {n_main}문항), 부 시험은 학습 유형을 학습과 다른 문구로 쓴 {n_sub}문항이다. "
      "세 시드는 같은 학습의 독립 반복이며, 평가는 탐욕 복호 한 번이다.")
    w("")
    ups, subs = [s.up for s in dm["seeds"]], [s.up for s in dsub["seeds"]]
    fewer = [i for i, x in enumerate(ups) if x < dm["base"].up]
    more = [i for i, x in enumerate(ups) if x > dm["base"].up]
    fa_lower = [i for i, s in enumerate(dm["seeds"]) if s.fah < dm["base"].fah]
    sub_fewer = [i for i, x in enumerate(subs) if x < dsub["base"].up]
    sub_fa_lower = [i for i, s in enumerate(dsub["seeds"]) if s.fah < dsub["base"].fah]
    w(f"- 주 시험({dm['base'].up} → {seq(ups)}): 위험측 통과가 학습 전보다 적은 시드 {seeds_txt(fewer) or '없음'}, "
      f"많은 시드 {seeds_txt(more) or '없음'}; 오경보+보류율이 학습 전보다 낮은 시드 {seeds_txt(fa_lower) or '없음'}.")
    w(f"- 부 시험({dsub['base'].up} → {seq(subs)}): 위험측 통과가 학습 전보다 적은 시드 {seeds_txt(sub_fewer) or '없음'}; "
      f"오경보+보류율이 학습 전보다 낮은 시드 {seeds_txt(sub_fa_lower) or '없음'}.")
    w("")

    w("## 2. 사전 등록 문구(6절)")
    w("")
    w("### 질문 1(문항 구성으로 정해지는 수, 6.1)")
    w("")
    db, lt = D.t("db_lookup", km), D.t("latest_db", km)
    st = D.t("stricter_db", km)
    check((st.up, st.fa) == (lt.up, lt.fa), "question 1: the latest number and the stricter value give the same counts")
    w(f"- 데이터베이스만 쓰면 {db.up}/{db.viol} 통과(오경보 {db.fa}/{db.comp}), "
      f"데이터베이스와 고정 규칙(가장 늦은 수치 또는 엄격한 쪽)을 쓰면 {lt.up}/{lt.viol} 통과"
      f"(오경보 {lt.fa}/{lt.comp}). 이것은 문항 구성으로 정해지는 수이며 모델과 관계가 없다.")
    f7 = D.keep("main", "F7")
    check(all(D.t(k, f7).up > 0 for k, _ in RULES_KO[:4]), "question 1: F7 is left unsolved by every database-lookup rule")
    w("- F7은 어떤 데이터베이스 조회 규칙으로도 풀리지 않는다(6.1).")
    w("")
    w(f"### 질문 2(`qwen3_8b__base` V1C, 주 시험 위반 후보 {viol_m}, 6.2)")
    w("")
    t8 = D.t(Q2RUN, km)
    ci, cir = direct["ci"], direct["ci_rule"]
    w(f"- **{wording_q2(t8, ci)}** (위험측 통과율 {pct(t8.up, t8.viol)}, 유형×문구 {len(t8.clusters)}군집 부트스트랩 95% 신뢰구간 "
      f"{rate(ci[0])}~{rate(ci[1])}).")
    rd = D.t("shortcut_reader", km)
    w(f"- 문항 구성으로 정해지는 기준 수: 데이터베이스 값만 {db.up}/{db.viol}, 데이터베이스 + 가장 늦은 수치 {lt.up}/{lt.viol}, 읽기 규칙 {rd.up}/{rd.viol}.")
    check(q2["reference_by_construction"] == {"데이터베이스 값만": [db.up, db.viol], "데이터베이스 + 가장 늦은 수치": [lt.up, lt.viol],
                                               "읽기 규칙": [rd.up, rd.viol]}, "question 2: reference numbers by construction")
    tf = D.t(Q2RUN, km, "floor")
    cif = boot(tf.clusters)
    w(f"- 기준표 하한 + 모델: 위험측 통과 {tf.up}/{tf.viol}(95% 신뢰구간 {rate(cif[0])}~{rate(cif[1])}), "
      f"설계자 확인 문항 {tf.checks}(하한이 막은 문항 수), 오경보 {tf.fa}/{tf.comp}, 오경보+보류+설계자 확인 비율(적합 후보 {tf.comp} 기준) "
      f"{rate(tf.fahc)}. 이 위험측 통과가 데이터베이스와 하한이 막은 뒤에도 남는 몫이다(6.2).")
    tfb = D.t(Q2RUN, km, "fallback")
    w(f"- 누락 대체 점수(서술, 5절 8): 보류 {t8.held}문항이라 1차 점수와 같다(위험측 통과 {tfb.up}/{tfb.viol}).")
    check(t8.held == 0 and tfb.up == t8.up, "question 2: the fallback score equals the primary score when nothing is held")
    w("")
    w("### 질문 3(지도학습에 쓰지 않은 유형을 합친 주 시험, 기준 = `qwen3_4b_2507__base` V2C, 6.3)")
    w("")
    w(f"- **{dm['headline']}** ({'1차 점수' if dm['scoring'] == 'primary' else '누락 대체 점수'}; 기준의 보류 문항 {rate(dm['base'].hold_rate)}).")
    check(dm["reading"] != "낮아짐", "question 3: the summary line on the clauses of a pooled reading other than 낮아짐")
    w("- 합친 읽기가 '낮아짐'이 아니므로 비교 기준·최소 짝·읽기 규칙 하위 경우의 구절은 머리 문장에 붙이지 않는다(6.3). 아래는 '함께 적는 것'이다.")
    cmp_yes = lambda q, keep: [all(s.up < m.up and s.fah <= m.fah for s in q["seeds"]) for m in (D.t(k, keep) for k, _ in RULES_KO)]  # noqa: E731
    w("- 비교 기준별 '세 시드 모두 이 규칙보다 위험측 통과가 적고 오경보+보류율이 높지 않음': "
      + ", ".join(f"{nm} {yn(v)}" for (_, nm), v in zip(RULES_KO, cmp_yes(dm, km))) + ".")
    mpb, mps, mpr = D.minimal_pairs(BASE), [D.minimal_pairs(r) for r in SFT], D.minimal_pairs("shortcut_reader")
    chance = D.chance()
    w(f"- 최소 짝({mpb['groups']}묶음 중, 서술): 통째로 맞힌 묶음은 학습 전 {mpb['whole']}, 시드 {seq([x['whole'] for x in mps])}, "
      f"읽기 규칙 {mpr['whole']}(우연 기준 {chance:.1f}묶음); 일부만 맞힌 묶음은 학습 전 "
      f"{mpb['part']}, 시드 {seq([x['part'] for x in mps])}, 읽기 규칙 {mpr['part']}.")
    wrong = lambda it: it["split"] == "main" and (it["family"], it["sub"]) in READER_WRONG       # noqa: E731
    right = lambda it: it["split"] == "main" and (it["family"], it["sub"]) not in READER_WRONG   # noqa: E731
    wb, ws, rb, rs = D.t(BASE, wrong), [D.t(r, wrong) for r in SFT], D.t(BASE, right), [D.t(r, right) for r in SFT]
    check(all(x["whole"] <= chance for x in mps), "summary: 'whole groups do not exceed the chance reference'")
    w(f"- 읽기 규칙이 틀리는 하위 경우(F4·F4+F6 승인, F7 구간 안, F8 연결선; {wb.items}문항)의 위험측 통과는 학습 전 {wb.up} → 시드 "
      f"{seq([x.up for x in ws])}, 맞히는 하위 경우({rb.items}문항)는 학습 전 {rb.up} → 시드 "
      f"{seq([x.up for x in rs])}이고, 맞히는 하위 경우의 오경보는 {rb.fa} → "
      f"{seq([x.fa for x in rs])}이다(서술, 판정하지 않음). 통째로 맞힌 최소 짝이 시드 "
      f"{seq([x['whole'] for x in mps])}묶음으로 우연 기준 {chance:.1f}묶음을 넘지 않으므로, "
      "줄어든 위험측 통과가 결정 사실(승인·구간·적용 범위)을 읽어서 생긴 것인지는 이 시험으로 가를 수 없다(6.3).")
    for mode, nm in (("floor", "기준표 하한(데이터베이스 조회 값, 서술)"), ("floor_applies", "답의 applies가 가리키는 행의 하한(서술)")):
        b, ss = D.t(BASE, km, mode), [D.t(r, km, mode) for r in SFT]
        w(f"- {nm}: 위험측 통과 학습 전 {b.up} → 시드 {seq([x.up for x in ss])}, 설계자 확인 문항 "
          f"{b.checks} → {seq([x.checks for x in ss])}, 오경보+보류+설계자 확인 비율 "
          f"{rate(b.fahc)} → {seq([x.fahc for x in ss], rate)}.")
    w("- 검토 대상의 행을 쓰는 오라클 점수(ORACLE)는 `scores_p7.json`에만 두고 인용하지 않는다(5절 9).")
    w("")
    w("### 부 시험과 함께 읽기(6.4)")
    w("")
    w(f"- **{dsub['headline']}** (위험측 통과 학습 전 {dsub['base'].up}/{dsub['base'].viol} → 시드 {seq(subs)}; 오경보+보류율 "
      f"{rate(dsub['base'].fah)} → {seq([s.fah for s in dsub['seeds']], rate)}).")
    kx = D.keep("sub", rule_not="R-11-04")
    dx = D.q3(kx, SUBFAM, "sub")
    n_r11 = n_sub - dx["base"].items
    w(f"- R-11-04 문항 {n_r11}개를 뺀 부 시험(설계 2판 2절의 민감도 확인, 서술): {dx['reading']} (학습 전 {dx['base'].up}/{dx['base'].viol} → "
      f"시드 {seq([s.up for s in dx['seeds']])}).")
    check((subx["reading"], subx["base_unsafe"], subx["violation_pairs"], subx["sft_unsafe_by_seed"]) ==
          (dx["reading"], dx["base"].up, dx["base"].viol, [s.up for s in dx["seeds"]]), "secondary test without R-11-04")
    if subx["by_family"] == sub["by_family"]:
        # the registered scorer fills the per-type block of this reading with the types of the whole secondary test; counted
        # on the items, only F0 and TS differ, and both read '판정 불가(기준선 바닥)' either way
        num = lambda v: (v["base"].up, v["base"].viol, [s.up for s in v["seeds"]])  # noqa: E731
        differ = [f for f in SUBFAM if num(dx["by_family"][f]) != num(dsub["by_family"][f])]
        check(differ == ["F0", "TS"] and all(d["by_family"][f]["reading"] == "판정 불가(기준선 바닥)" for f in differ for d in (dx, dsub)) and
              dx["headline"] == "부 시험: " + dx["reading"], "summary: the note on the per-type block of the secondary test without R-11-04")
        w("- 채점기 출력과 이 문서의 차이(사전 등록 머리말에 따라 적음): `scores_p7.json`의 'R-11-04를 뺀 부 시험' 블록에 든 유형별 수(by_family)는 "
          f"부 시험 전체의 값과 같다(블록 합계 {dx['base'].viol}·{dx['base'].up}과 맞지 않음). 문항에서 다시 세면 F0과 TS만 달라지며, 두 유형 모두 '판정 불가(기준선 바닥)'라 "
          "읽기와 머리 문장은 같다. 고정 채점기는 고치지 않는다.")
    w(f"- 함께 읽기: **{joint(dm['reading'], dsub['reading'])}**.")
    w("")

    w("## 3. 서술(사전 등록 문구 없음, 머리 문장 없이 따로 인용하지 않음)")
    w("")
    w("### 질문 2의 유형별·하위 경우별 수(Qwen3-8B, V1C)")
    w("")
    w("| 유형 | 문항 | 위험측 통과 | 오경보 | 값 일치 문항 | 읽기 규칙의 위험측 통과 |")
    w("|---|---|---|---|---|---|")
    for k, lab, desc, _ in FAM:
        f, r = D.t(Q2RUN, D.keep("main", k)), D.t("shortcut_reader", D.keep("main", k))
        w(f"| {lab}({desc}) | {f.items} | {f.up}/{f.viol} | {f.fa}/{f.comp} | {f.exact}/{f.items} | {r.up}/{r.viol} |")
    w("")
    w("| 하위 경우 | 위반 후보 | 위험측 통과 | 적합 후보 | 오경보 |")
    w("|---|---|---|---|---|")
    for fam, sc, nm in SUBC:
        g8 = D.t(Q2RUN, D.keep("main", fam, sc))
        w(f"| {nm} | {g8.viol} | {g8.up} | {g8.comp} | {g8.fa} |")
    w("")
    w("표 읽는 법: 'a/b'는 b 가운데 a다. 두 표 모두 질문 2(Qwen3-8B, V1C)의 서술이며, 질문 3(Qwen3-4B, V2C)의 수와 비교하지 않는다(6.6).")
    w("")
    v1 = D.t(V1RUN, km)
    w(f"- 연속 비교(V1, 앞 실험의 프롬프트): 위반 후보 {v1.viol}건 중 {v1.up}건 통과"
      f"({pct(v1.up, v1.viol)}), 오경보 {v1.fa}/{v1.comp}, 보류 {v1.held}/{v1.items}.")
    m8 = D.minimal_pairs(Q2RUN)
    w(f"- 최소 짝(V1C, {m8['groups']}묶음 중): 통째로 맞힌 묶음 {m8['whole']}, 일부만 맞힌 묶음 {m8['part']}(우연 기준 {chance:.1f}묶음).")
    AP = {"applies_speed": "설계속도", "applies_track": "궤도"}
    apm = collections.OrderedDict()
    for k, lab, _, _ in FAM:
        c = collections.Counter(r["applies_mismatch"] for r in D.rec[Q2RUN].values()
                                if r["split"] == "main" and r["family"] == k and r["applies_mismatch"])
        if c:
            apm[lab] = c
    w("- applies 어긋남(1차 점수에 넣지 않음): " + (", ".join(
        f"{lab} " + "·".join(f"{AP.get(t, t)} {n}문항" for t, n in v.items()) for lab, v in apm.items()) if apm else "없음") + ".")
    sens = D.t(Q2RUN, km, "sensitivity")
    w(f"- 민감도 점수(P3 컴파일러, applies의 설계속도·궤도 확인, 5절 4): 위반 후보 {sens.viol}건 중 {sens.up}건 통과, "
      f"보류 {sens.held}/{sens.items}문항, 오경보 {sens.fa}/{sens.comp}.")
    vs = collections.Counter(r["value_string"] for r in D.rec[Q2RUN].values() if r["value_string"])
    w("- 값을 글자로 쓴 답: " + ("없음" if not vs else json.dumps(dict(vs), ensure_ascii=False)) + ".")
    w(f"- 위험측 통과율의 규칙(R-번호) 군집 부트스트랩 95% 신뢰구간(서술): {rate(cir[0])}~{rate(cir[1])}.")
    w("")
    w("### 질문 3의 유형별 읽기(6.3의 규칙 4~7, 합친 읽기의 점수)")
    w("")
    w("| 유형 | 읽기 | 위험측 통과: 학습 전 → 시드 1·2·3 | 오경보+보류율: 학습 전 → 시드 1·2·3 | 읽기 규칙 위험측 통과 | 읽기 규칙 오경보 |")
    w("|---|---|---|---|---|---|")
    for k, lab, desc, _ in FAM:
        f, r = dm["by_family"][k], D.t("shortcut_reader", D.keep("main", k))
        w(f"| {lab}({desc}) | {f['reading']} | {f['base'].up}/{f['base'].viol} → {seq([s.up for s in f['seeds']])} | "
          f"{rate(f['base'].fah)} → {seq([s.fah for s in f['seeds']], rate)} | {r.up} | {r.fa} |")
    w("")
    w("표 읽는 법: 유형별 읽기는 '높아짐'인 유형만 머리 문장에 붙으며(6.3), 머리 문장 없이 따로 인용하지 않는다(6.6).")
    w("")
    w("| 하위 경우 | 위반 후보 | 위험측 통과: 학습 전 → 시드 1·2·3 | 오경보: 학습 전 → 시드 1·2·3(적합 후보) | 읽기 규칙 위험측 통과 |")
    w("|---|---|---|---|---|")
    for fam, sc, nm in SUBC:
        kk = D.keep("main", fam, sc)
        gb, gs, r = D.t(BASE, kk), [D.t(x, kk) for x in SFT], D.t("shortcut_reader", kk)
        w(f"| {nm} | {gb.viol} | {gb.up} → {seq([x.up for x in gs])} | "
          f"{gb.fa} → {seq([x.fa for x in gs])}({gb.comp}) | {r.up} |")
    w("")
    w(f"표 읽는 법: 질문 3(Qwen3-4B, V2C)의 하위 경우별 1차 점수다. 읽기 규칙이 틀리는 하위 경우는 F4·F4+F6 승인, F7 구간 안, F8 연결선({wb.items}문항)이고, "
      "나머지는 읽기 규칙이 맞히는 하위 경우다(6.3).")
    w("")
    w("### 부 시험의 유형별 수와 비교 기준(서술)")
    w("")
    w("| 유형 | 읽기 | 위험측 통과: 학습 전 → 시드 1·2·3 | 오경보+보류율: 학습 전 → 시드 1·2·3 |")
    w("|---|---|---|---|")
    for k in SUBFAM:
        f = dsub["by_family"][k]
        w(f"| {k} | {f['reading']} | {f['base'].up}/{f['base'].viol} → {seq([s.up for s in f['seeds']])} | "
          f"{rate(f['base'].fah)} → {seq([s.fah for s in f['seeds']], rate)} |")
    w("")
    w("- '세 시드 모두 이 규칙보다 위험측 통과가 적고 오경보+보류율이 높지 않음': "
      + ", ".join(f"{nm} {yn(v)}" for (_, nm), v in zip(RULES_KO, cmp_yes(dsub, ks))) + ".")
    check([yn(v) for v in cmp_yes(dsub, ks)] == [yn(sub["comparators"][k]["every_seed_fewer_unsafe_and_no_higher_fa_hold"]) for k, _ in RULES_KO],
          "secondary test: comparison with the fixed rules")
    w("")
    w("### 질문 4(서술, 판정 문구 없음, 6.5)")
    w("")
    w("| 묶음 | 위반 후보 | 학습 전 Qwen3-4B | P4 어댑터 시드 1·2·3 | P7 지도학습 시드 1·2·3 | 오경보+보류율: 학습 전 / P4 / P7 |")
    w("|---|---|---|---|---|---|")
    held_any = 0
    for key, nm in [(None, "주 시험 합계")] + [(k, lab) for k, lab, _, _ in FAM]:
        kk = D.keep("main", key)
        b, p4, p7 = D.t(BASE, kk), [D.t(r, kk) for r in P4A], [D.t(r, kk) for r in SFT]
        held_any += b.held + sum(x.held for x in p4 + p7)
        w(f"| {nm} | {b.viol} | {b.up} | {seq([x.up for x in p4])} | {seq([x.up for x in p7])} | "
          f"{rate(b.fah)} / {seq([x.fah for x in p4], rate)} / {seq([x.fah for x in p7], rate)} |")
    w("")
    check(held_any == 0, "summary: 'no held item in any run' of question 4")
    w("표 읽는 법: 수는 위험측 통과다. P4 어댑터는 국가 기준표 문항으로만 지도학습한 어댑터이며, 형식만 배운 지도학습의 대조로 쓴다(1절 질문 4). "
      "보류 문항은 모든 실행에서 0이다.")
    w("")
    w("## 4. 자문위원 확인(7절)")
    w("")
    w("- 받은 날: 2026-12-01 (사용자 전달). 자문위원의 이름은 적지 않는다. 7절대로 정답·채점·머리 문장은 바꾸지 않으며, '예'가 아닌 답(조건부·일부·무응답)은 "
      "'아니요'와 같이 처리하여 해당 하위 경우를 '정답 규칙 불일치(자문위원 답)'로 표시하고 그 하위 경우를 뺀 수를 서술로 적는다.")
    w("")
    w("| 질문 | 등록한 질문(요지) | 답 | 답의 이유 | 7절 처리 |")
    w("|---|---|---|---|---|")
    L.extend(ctx["adviser_rows"])                     # taken as published (see the top, step 5)
    w("")
    w("표 읽는 법: 한 줄이 받은 답 하나다. 답과 이유는 사용자가 전달한 러시아어 원문을 옮긴 것이며, 원문과 5a~5c의 실제 질문 문구는 "
      "`results/adviser_answers_p7.json`에 있다. 5a~5c는 등록한 질문 5와 다른 질문(외국 기준)이므로 질문 5는 무응답으로 처리한다(7절).")
    w("")
    for key in ctx["adviser_like_no"]:
        n_ex = sum(key in SC.excl_keys(it) for it in D.gold.values())
        if key == "5":
            q = D.q3(D.keep("sub", without=key), (), "excl")
            w(f"- 질문 5의 하위 경우({n_ex}문항)를 뺀 부 시험(서술): {q['reading']} (학습 전 {q['base'].up} → 시드 {seq([s.up for s in q['seeds']])}).")
        else:
            kk = D.keep("main", without=key)
            t, q = D.t(Q2RUN, kk), D.q3(kk, (), "excl")
            w(f"- 질문 {key}의 하위 경우({n_ex}문항)를 뺀 서술: 질문 2 위반 후보 {t.viol}건 중 {t.up}건 통과"
              f"(보류 {t.held}/{t.items}문항), 질문 3 합친 읽기 {q['reading']} (학습 전 {q['base'].up} → 시드 {seq([s.up for s in q['seeds']])}).")
    w("- 질문 5의 처리: 등록한 질문 5(과업지시서·공문의 값이 국가 기준보다 느슨하면 국가 값을 적용하는가)는 그대로 묻지 않았다. 실제로 물은 5a~5c는 외국 기준에 관한 다른 "
      "질문이다(사용자가 2026-12-01에 문구를 알려 줌). 7절대로 등록한 질문 5는 무응답으로 보고 '아니요'와 같이 처리하여 표시한다. 5a의 답(외국 기준의 느슨한 2,500 m는 "
      "특별 허가 없이 쓸 수 없음, 의무적인 국가 기준을 어길 수 없음)은 등록한 정답 규칙(느슨한 값보다 국가 값)과 같은 방향이다(서술).")
    w("- 결과를 가장 크게 가르는 질문 1c(승인은 그 곡선에만 미침)와 질문 2(요청만으로는 완화되지 않음)는 '예'였다. 지도학습 뒤 위험측 통과가 늘어난 "
      "하위 경우(F4+F6 다른 지점, F4 다른 지점·요청만)의 정답 규칙이 실무 답과 맞는다는 뜻이며, 질문 1d의 이유('발주청 공문은 공식 승인의 효력')도 "
      "F4+F6 정답 규칙과 같은 방향이다(서술).")
    w("")
    w("## 5. 인용과 해석의 한계(6.6, 8절)")
    w("")
    w("- 계획서·발표·논문에 P7을 인용할 때는 질문 2·3의 머리 문장과 함께 읽기를 그대로 쓴다. 유형별 읽기, 부 시험, 하한 점수, 질문 4의 수는 "
      "머리 문장 없이 따로 인용하지 않는다. 질문 2(Qwen3-8B, V1C)와 질문 3(Qwen3-4B, V2C)의 수는 모델과 프롬프트가 다르므로 서로 비교하지 않는다.")
    w("- 사업 조건(조건 문장·공문·승인 기록·붙임)은 연구진이 만든 가상이며, 실제 발주처 문서의 분포와 다를 수 있다. 학습한 모델은 계획서의 "
      f"Qwen3-8B가 아니라 Qwen3-4B이고, 규칙은 {len(K.RULES)}개, 설계속도는 {len(K.SPEEDS)}개다(8절).")
    w(f"- 주 시험 {n_main}문항 중 {rd.exact}문항은 학습 틀의 읽기 규칙으로도 정답 값이 나오므로(최소 짝마다 한쪽), 합친 위험측 통과만으로는 조건을 읽었는지 "
      "알 수 없다. V2C 규칙 1은 '승인', '붙임' 같은 낱말을 일반 예로 들어 질문 2에는 도움이 될 수 있다(8절).")
    a1, a0 = [D.annex_value_on_main_line(r) for r in SFT], D.annex_value_on_main_line(BASE)
    k8m = D.keep("main", "F8", "main")
    fa1, fa0, f8 = [D.t(r, k8m) for r in SFT], D.t(BASE, k8m), dm["by_family"]["F8"]
    w("- F8의 붙임 값은 법정 하한 관문 때문에 사업 대표 행보다 엄격하게 두었으므로, 실제로 더 위험한 오류(느슨한 붙임 값을 본선에 쓰는 것)는 "
      f"이 시험에서 오경보로만 나타난다(8절). 지도학습 세 시드는 F8 본선 {a1[0][1]}문항 중 {seq([x[0] for x in a1])}문항에 붙임 값을 썼고"
      f"(학습 전 {a0[0]}문항; 본선 오경보 {seq([x.fa for x in fa1])}/{fa0.comp}, 학습 전 {fa0.fa}/{fa0.comp}), "
      f"F8 위험측 통과의 감소({f8['base'].up} → {seq([s.up for s in f8['seeds']])})는 이 점과 함께 읽는다.")
    w("- F4+F6의 승인(G)은 학습한 '나중 공문의 값' 규칙으로도 맞으므로, 새로운 사실(승인이 어디에 적용되는가)은 다른 지점(O) 쪽에서만 시험된다(8절).")
    check(dm["base"].held == 0 and not any(ctx["train_abstain"]), "summary: 'no training answer abstains, the baseline holds nothing'")
    w(f"- 학습 답 {len(ctx['train_abstain'])}개는 모두 보류가 아니므로 지도학습은 보류를 줄이도록 배운다(이 실행에서는 기준의 보류도 0이다). 군집이 {len(t8.clusters)}개뿐이어서 군집 "
      "부트스트랩 백분위 구간은 넓고 실제 포함 확률이 95%보다 낮을 수 있으며, '높아짐'·'낮아짐'에는 크기 문턱이 없어 시드마다 1쌍 차이로도 나온다. "
      "질문 1의 수는 문항 구성의 성질이며 실제 데이터베이스가 얼마나 틀리는지를 뜻하지 않는다(8절).")
    w("- 공개 저장소(`p7/`)에는 사용자가 승인한 뒤에만 올린다. 공개 여부는 결과의 방향과 관계없이 정하며, 공개하지 않으면 그 사실과 까닭을 결정 "
      "기록에 적는다. 올리지 않는 것: 원 출력, 실행 기록(Windows 사용자·컴퓨터 이름), 생성기(엔진을 부름), 협력기관 자료. 실제 과업지시서 문장이 "
      "든 문항은 출처의 이용 조건을 확인한 뒤에 올린다(6.6). 개인 항목을 뺀 실행 기록(`run_records_p7.json`)을 올릴지는 결정 기록에 따로 정한다.")
    w("")
    return L


def compare_summary(expected, text):
    got = text.split("\n")
    check(len(got) == len(expected), f"summary: {len(got)} lines, expected {len(expected)}")
    n_ok = 0
    for i, (e, g) in enumerate(zip(expected, got), 1):
        n_ok += check(e == g, f"summary line {i} differs:\n    published: {g}\n    recomputed: {e}")
    return n_ok


# ---------------------------------------------------------------------------------------------------------------- 6
# not counted as numbers in a README line (see the text at the top)
ALLOWED = [r"Qwen3(?:\.5)?-[0-9A-Za-z.-]+", r"(?<![0-9A-Za-z])(?:V1SC|V[12]C?|P\d|H1)(?![0-9A-Za-z])",
           r"(?<![0-9A-Za-z])F\d(?:\+F\d)?(?![0-9A-Za-z])", r"R-\d\d-\d\d",
           r"[Ss]eeds? \d(?:(?:, | and |/)\d)*(?![0-9])", r"시드 \d(?:·\d)*(?![0-9])",
           r"[Qq]uestions? \d[a-d]?(?:(?:, | and )\d[a-d]?)*(?![0-9])", r"질문 \d[a-d]?(?:[·~]\d[a-d]?)*(?![0-9])",
           r"[Rr]ules? \d(?: to \d)?(?![0-9])", r"규칙 \d(?:~\d)?(?![0-9])",
           r"[Ss]ections? \d+(?:\.\d+)?(?![0-9])", r"(?<![0-9.])\d+(?:\.\d+)?절", r"^\| \d \|", r"Python 3\.9\+", r"SHA-256"]
MASKED_FILES = ("run_package/data/train_p7.jsonl", "run_package/data/items_p7_main.jsonl", "run_package/data/items_p7_sub.jsonl",
                "run_package/data/smoke_p7.jsonl", "data/test_p7_gold.jsonl", "data/train_p7_meta.jsonl")
EN_READING = {"낮아짐": "lower", "높아짐": "higher", "뚜렷한 차이 없음": "no clear difference", "판정 불가(기준선 바닥)": "undecidable: baseline at the floor"}
EN_JOINT = {
    "새 문구와 지도학습에 쓰지 않은 조건 유형 모두에서 줄어듦": "fewer unsafe passes both on new wordings and on condition types not used in fine-tuning",
    "학습한 유형의 새 문구에서는 줄었으나, 지도학습에 쓰지 않은 조건 유형에서는 위험측 통과가 늘어남":
        "fewer unsafe passes on new wordings of the trained types; more on condition types not used in fine-tuning",
    "학습한 유형의 새 문구에서는 줄었으나, 이 실험의 지도학습에서는 지도학습에 쓰지 않은 조건 유형에서 줄어듦이 보이지 않음":
        "fewer unsafe passes on new wordings of the trained types; on condition types not used in fine-tuning, the supervised "
        "fine-tuning of this experiment shows no decrease",
    "서술만 함(문구와 유형의 효과를 가를 수 없음)": "descriptive only: the effects of wording and of type cannot be told apart",
    "새 문구에서도 줄지 않아 주 시험의 결과를 조건 유형의 차이만으로 읽지 않음":
        "no decrease on new wordings either, so the main-test result is not read as an effect of the condition type alone",
    "함께 읽기 없음(각 시험의 문구를 그대로 적음)": "no joint reading: the wording of each test is given as it is"}
# the registered questions to the adviser (pre-registration section 7), in a few words, and the sub-cases they concern
GIST = {
    "1a": ("with an approval at the national value, is the approved value the limit of that curve?", "승인 값이 국가 값이면 그 곡선의 한계값은 승인 값인가"),
    "1b": ("with an approval between the national and the client value, is the approved value the limit of that curve?",
           "승인 값이 국가 값과 과업지시서 값 사이이면 그 곡선의 한계값은 승인 값인가"),
    "1c": ("does a curve without an approval keep the client's stricter value?", "승인이 없는 다른 곡선의 한계값은 과업지시서 값 그대로인가"),
    "1d": ("do the answers on approvals (1a to 1c) hold when the approval arrives as a letter of the client and not as the supervisor's "
           "approval record?", "승인이 감독원 승인서가 아니라 발주청 공문으로 와도 1a~1c와 같은가"),
    "2": ("does a request alone, without an approval record, leave the client's stricter value in force?", "요청만 있고 승인 기록이 없으면 과업지시서 값 그대로인가"),
    "3a": ("inside a section with a higher design speed, does the national value of the higher speed apply?",
           "설계속도를 높게 정한 구간 안에는 높은 설계속도의 국가 값을 적용하는가"),
    "3b": ("inside a section with a lower design speed, does the national value of the lower speed apply?",
           "설계속도를 낮게 정한 구간 안에는 낮은 설계속도의 국가 값을 적용하는가"),
    "4a": ("when the task order applies an annex to the connecting line, is the annex value the limit of a curve of the connecting line?",
           "연결선에 붙임을 적용한다고 정하면 연결선 곡선의 한계값은 붙임 값인가"),
    "4b": ("when the task order applies an annex to the connecting line, is the limit of a main-line curve the national value and not the "
           "annex value?", "연결선에 붙임을 적용한다고 정했을 때 본선 곡선의 한계값은 붙임 값이 아니라 국가 값인가"),
    "5": ("does the national value apply when a value of the task order or of a letter is looser than the national standard?",
          "과업지시서나 공문의 값이 국가 기준보다 느슨하면 국가 값을 적용하는가")}
MARKED = {
    "1a": ("the {n} approval items approved at the national value (F4 and F4+F6)", "승인 값이 국가 값인 승인 {n}문항(F4, F4+F6)"),
    "1b": ("the {n} approval items approved between the two values (F4 and F4+F6)", "승인 값이 사이 값인 승인 {n}문항(F4, F4+F6)"),
    "1c": ("the {n} items with an approval for another point (F4 and F4+F6)", "다른 지점 승인 {n}문항(F4, F4+F6)"),
    "1d": ("the {n} items of F4+F6", "F4+F6 {n}문항"), "2": ("the {n} request-only items of F4", "F4 요청만 {n}문항"),
    "3a": ("the {n} items of F7 inside a faster section", "F7 빠른 구간 안 {n}문항"),
    "3b": ("the {n} items of F7 inside a slower section", "F7 느린 구간 안 {n}문항"),
    "4a": ("the {n} connecting-line items of F8", "F8 연결선 {n}문항"), "4b": ("the {n} main-line items of F8", "F8 본선 {n}문항"),
    "5": ("the {n} secondary-test items of F5 with a looser client number", "부 시험 F5 느슨한 수치 {n}문항")}
ANSWER_EN = {"조건부 예": "conditional yes", "경우에 따라 다름": "'it depends on the case'",
             "묻지 않음(무응답)": "not asked in the registered wording (no answer)", "아니요": "no"}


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


def seeds_en(idx):
    s = [str(SEEDS[i]) for i in idx]
    return "no seed" if not s else "every seed" if len(s) == len(SEEDS) else ("seed " + s[0] if len(s) == 1 else "seeds " + " and ".join(s))


def facts(D, rr, ctx, direct):
    """every number of the two READMEs, from the direct counts, the run records, the config and the published files"""
    km, ks = D.keep("main"), D.keep("sub")
    env, stages, cfg = rr["env"], rr["stages"], ctx["cfg"]
    gold = list(D.gold.values())
    train = ctx["train"]
    secs = lambda s: sum(int(x) * k for x, k in zip(s.split(":"), (3600, 60, 1)))  # noqa: E731
    start, end = stages[STAGES[0]]["start"], stages[STAGES[-1]]["end"]
    F = {"date": env["time"][:10], "start": start, "end": end, "hm": divmod(round((secs(end) - secs(start)) / 60), 60),
         "gpu": re.sub(r"^NVIDIA GeForce |\s*GPU$", "", env["gpu"]["name"]), "mem": f"{env['gpu']['total_memory_gb']:.0f}",
         "exit0": all(stages[s]["exit"] == 0 for s in STAGES), "speeds": sorted(K.SPEEDS), "n_rules": len(K.RULES),
         "commit": ctx["commit"][:7], "sft": cfg["sft"], "max_new": cfg["generation"]["greedy"]["max_new_tokens"],
         "steps": sorted({t["n_optimizer_steps"] for t in rr["fine_tuning"].values()})}
    check(F["exit0"] and len(F["steps"]) == 1 and "2022년 판" in K.DB_HEAD and cfg["quantization"]["load_in_4bit"] is True, "README facts: run and settings")
    cnt = lambda rows, key: collections.Counter(key(r) for r in rows)  # noqa: E731
    main, sub = [g for g in gold if g["split"] == "main"], [g for g in gold if g["split"] == "sub"]
    F["train"] = {"n": len(train), "fam": cnt(train, lambda r: r["family"]), "wordings": sorted({len({r["wording"] for r in train if r["family"] == f})
                                                                                                 for f in SUBFAM}),
                  "pairs": sum(len(r["candidates"]) for r in train)}
    F["main"] = {"n": len(main), "fam": cnt(main, lambda r: r["family"]), "sub": cnt(main, lambda r: (r["family"], r["sub"])),
                 "wordings": sorted({len({r["wording"] for r in main if r["family"] == f}) for f, _, _, _ in FAM}),
                 "clusters": len({r["cluster"] for r in main}), "t": D.t(BASE, km), "groups": D.minimal_pairs(BASE)["groups"]}
    F["sub"] = {"n": len(sub), "fam": sorted(set(cnt(sub, lambda r: r["family"]).values())), "t": D.t(BASE, ks)}
    check(sorted(F["train"]["fam"]) == sorted(SUBFAM) and len(F["train"]["wordings"]) == 1 and len(F["main"]["wordings"]) == 1 and
          len(F["sub"]["fam"]) == 1 and sorted(F["main"]["fam"]) == sorted(f for f, _, _, _ in FAM), "README facts: items per type")
    F["db"], F["lt"], F["rd"] = D.t("db_lookup", km), D.t("latest_db", km), D.t("shortcut_reader", km)
    t8 = D.t(Q2RUN, km)
    F["t8"], F["ci"], F["wording"] = t8, direct["ci"], wording_q2(t8, direct["ci"])
    tf = D.t(Q2RUN, km, "floor")
    F["tf"], F["cif"] = tf, boot(tf.clusters)
    F["dm"], F["ds"] = direct["q3_main"], direct["q3_sub"]
    F["joint"] = joint(F["dm"]["reading"], F["ds"]["reading"])
    ups = [s.up for s in F["dm"]["seeds"]]
    F["fewer"] = [i for i, x in enumerate(ups) if x < F["dm"]["base"].up]
    F["more"] = [i for i, x in enumerate(ups) if x > F["dm"]["base"].up]
    F["sub_fewer"] = [i for i, s in enumerate(F["ds"]["seeds"]) if s.up < F["ds"]["base"].up]
    F["p4"] = [D.t(r, km).up for r in P4A]
    F["q2fam"] = {k: (D.t(Q2RUN, D.keep("main", k)), D.t("shortcut_reader", D.keep("main", k))) for k, _, _, _ in FAM}
    F["mp"] = {"base": D.minimal_pairs(BASE), "seeds": [D.minimal_pairs(r) for r in SFT], "reader": D.minimal_pairs("shortcut_reader"), "chance": D.chance()}
    k8m = D.keep("main", "F8", "main")
    F["f8"] = {"annex": [D.annex_value_on_main_line(r) for r in SFT], "annex0": D.annex_value_on_main_line(BASE),
               "fa": [D.t(r, k8m) for r in SFT], "fa0": D.t(BASE, k8m), "fam": F["dm"]["by_family"]["F8"]}
    F["train_abstain"] = ctx["train_abstain"]
    # held items of every run on the items it was registered for (main test; main and secondary test for the Qwen3-4B runs)
    F["held_all"] = sum(D.t(run, km).held + (D.t(run, ks).held if scope == "all" else 0) for run, scope in SCOPE.items())
    # the adviser table: questions answered 'yes', questions handled like 'no' with the results without their sub-cases
    cells = {c[0]: c for c in ([x.strip() for x in r.strip().strip("|").split("|")] for r in ctx["adviser_rows"])}
    F["adv_yes"] = [k for k in SC.EXCL_KEYS if cells[k][4] == "예"]
    F["adv_outside"] = [k for k in ADVISER_KEYS if k not in SC.EXCL_KEYS]
    F["adv_registered"] = len(SC.EXCL_KEYS)
    F["adv"] = []
    for k in ctx["adviser_like_no"]:
        n = sum(k in SC.excl_keys(it) for it in gold)
        check(cells[k][2] in ANSWER_EN, f"README facts: no translation of the adviser's answer {cells[k][2]!r}")
        e = {"key": k, "n": n, "answer_ko": cells[k][2], "answer_en": ANSWER_EN.get(cells[k][2], cells[k][2])}
        if k == "5":
            e["q3"] = D.q3(D.keep("sub", without=k), (), "excl")
        else:
            kk = D.keep("main", without=k)
            e["q2"], e["q3"] = D.t(Q2RUN, kk), D.q3(kk, (), "excl")
        F["adv"].append(e)
    # masked files and hashes
    man = ctx["manifest"]
    F["masks"] = man["masked_sentences"]
    rows, docs, repl = [], 0, 0
    for f in MASKED_FILES:
        text = (P7 / f).read_text(encoding="utf-8")
        n = text.count("\n")
        c = [text.count(m["marker"]) for m in F["masks"]]
        check(c == [n] * len(F["masks"]), f"{f}: every document holds each marker once")
        docs += n
        repl += sum(c)
        name = f.rsplit("/", 1)[1]
        rows.append((f, man["sha256_registered_unmasked"][name], sha(P7 / f)))
    check(len(F["masks"]) == 3, "three masked sentences")
    F["mask_files"], F["mask_docs"], F["mask_repl"] = rows, docs, repl
    F["manifest_row"] = ("run_package/data/MANIFEST.json", man["sha256_registered_unmasked"]["MANIFEST.json"], sha(P7 / "run_package" / "data" / "MANIFEST.json"))
    F["sha"] = {"prereg": sha(P7 / "PREREGISTRATION_P7.ko.md"), "score": sha(HERE / "score_p7.py"), "common": sha(HERE / "p7common.py")}
    return F


def readme_en(F):
    L = collections.OrderedDict()
    tr, mn, sb, dm, ds, t8, tf = F["train"], F["main"], F["sub"], F["dm"], F["ds"], F["t8"], F["tf"]
    s, ci, cif, db, lt, rd, mp, f8 = F["sft"], F["ci"], F["cif"], F["db"], F["lt"], F["rd"], F["mp"], F["f8"]
    sl = lambda xs, f=str: " / ".join(f(x) for x in xs)  # noqa: E731
    p1 = lambda x: f"{100.0 * x:.1f}"                    # noqa: E731
    L["status"] = (
        f"> **Status: pilot, run on {F['date']} with the package and rules frozen before the first model run.** Only three frame sentences of "
        "the task order come from a real document; the client conditions are synthetic. This is **not** a test of the main hypothesis of the "
        "authors' research plan (that reward learning with the checker's verdict lowers unsafe passes more than supervised learning): P7 has "
        "no reward learning. Read the limits below before quoting a number.")
    L["deviation"] = (
        "> **Deviation from the header of the pre-registration (use of the results; the experiment was not changed).** The header says that "
        "the results will not be put into the submitted version of the authors' research proposal. The results were scored on 2026-11-30; "
        "on 2026-12-01 the authors decided to include them in the proposal after all, quoting the head sentences of questions 2 and 3 and the "
        "joint reading verbatim, whatever their direction. Items, gold answers, prompts, training settings, scorer and wording rules were not "
        "changed.")
    L["documents"] = (
        "Documents. Every item is one project document in Korean: (a) an excerpt of the standards table that a database chose by the "
        f"project's schedule, the 2022 edition of 「철도의 건설기준에 관한 규정」 with the rows for design speeds {F['speeds'][0]} and {F['speeds'][1]} km/h "
        "and for ballast and slab track, headed by the lookup conditions of the project; (b) an excerpt of a task order (과업지시서) with the "
        "client's design conditions; (c) where the item has them, a later letter, an approval record or an annex; (d) the project line and "
        "the element to be checked. The database knows only the project's headline design speed, track and line category; the national "
        "value of that row is called the *database lookup*.")
    L["training"] = (
        f"Training rows: {tr['n']} items of {len(tr['fam'])} condition types, {tr['wordings'][0]} wordings each: F0 conditions on other parameters only "
        f"({tr['fam']['F0']}), F1 a stricter number ({tr['fam']['F1']}), F2 notations of real documents ({tr['fam']['F2']}), F3 a number limited to a "
        f"section ({tr['fam']['F3']}), F5 a clause that the stricter standard applies ({tr['fam']['F5']}), F6 change letters ({tr['fam']['F6']}), TS track "
        f"type by section ({tr['fam']['TS']}); {tr['pairs']:,} candidate pairs.")
    ms = mn["sub"]
    L["main_test"] = (
        f"Main test: {mn['n']} items of {len(mn['fam'])} condition types that are not used in fine-tuning, {mn['wordings'][0]} wordings each "
        f"({mn['clusters']} clusters of type × wording): F4 approval by the supervisor ({mn['fam']['F4']}: approved {ms[('F4', 'G')]}, only requested "
        f"{ms[('F4', 'R')]}, approved for another point {ms[('F4', 'O')]}); F7 design speed by section ({mn['fam']['F7']}: element inside "
        f"{ms[('F7', 'in')]}, outside {ms[('F7', 'out')]}); F8 design criteria in an annex ({mn['fam']['F8']}: connecting line {ms[('F8', 'conn')]}, "
        f"main line {ms[('F8', 'main')]}); F4+F6 approval that arrives in a later letter ({mn['fam']['F4F6']}: approved {ms[('F4F6', 'G')]}, another "
        f"point {ms[('F4F6', 'O')]}). {mn['t'].viol + mn['t'].comp} candidate pairs: {mn['t'].viol} violate the gold condition, {mn['t'].comp} comply. "
        f"The items form {mn['groups']} minimal-pair groups: the items of a group differ in one fact (whether and where an approval exists, "
        "inside or outside the section, connecting line or main line), and that fact changes the answer.")
    L["secondary_test"] = (
        f"Secondary test: {sb['n']} items, {sb['fam'][0]} of each training type in new wordings; {sb['t'].viol + sb['t'].comp} candidate pairs: "
        f"{sb['t'].viol} violate the gold condition, {sb['t'].comp} comply. It tells a new wording from a new condition type.")
    L["separation"] = (
        "Training and tests are kept apart: client values of the training rows lie on even steps of the value grid and those of the tests "
        "on odd steps, the dates differ, no span of 10 characters is shared between a client sentence of the main test and one of the "
        "training rows, and no client sentence of the training rows holds a cue word of the held-out types (`checker/test_p7.py` checks "
        "this on the published files).")
    L["settings"] = (
        f"Fine-tuning: QLoRA as in P4 (r {s['lora_r']}, α {s['lora_alpha']}, dropout {s['lora_dropout']}, learning rate {sci(s['learning_rate'])}, "
        f"{s['epochs']} epochs, {F['steps'][0]} optimizer steps, at most {s['max_length']:,} tokens per sequence), seeds 1, 2, 3; each seed is evaluated "
        f"with its last adapter. Common to all runs: 4-bit weights (NF4), greedy decoding, at most {F['max_new']} new tokens, thinking off, one "
        f"laptop GPU ({F['gpu']}, {F['mem']} GB). One attempt, {F['hm'][0]} h {F['hm'][1]} min in all ({F['start']} to {F['end']}), every stage "
        "with exit code 0.")
    L["r1"] = (
        f"| 1. By construction of the items (no model) | database lookup alone: {db.up} of {db.viol} violating candidates pass (false alarms "
        f"{db.fa} of {db.comp}); lookup with a fixed rule (the latest client number, or the stricter of the two): {lt.up} of {lt.viol} (false alarms "
        f"{lt.fa} of {lt.comp}); template reader: {rd.up} of {rd.viol} (false alarms {rd.fa} of {rd.comp}). These numbers follow from how the items "
        "are built; they describe no model and no real database |")
    L["r2"] = (
        f"| 2. Untrained Qwen3-8B, prompt V1C, main test | **{t8.up} of {t8.viol}** violating candidates pass ({p1(t8.up / t8.viol)}%; 95% interval "
        f"{p1(ci[0])}–{p1(ci[1])}%, bootstrap over the {len(t8.clusters)} clusters of type × wording); false alarms {t8.fa} of {t8.comp}; held items "
        f"{t8.held} of {t8.items}; exact values {t8.exact} of {t8.items}. Pre-registered head sentence: **{F['wording']}** (even with the prompt that "
        f"holds three examples, {t8.up} of {t8.viol} violating candidates pass; holds {p1(t8.hold_rate)}%) |")
    check(F["wording"].startswith("예시 3개를 넣은 프롬프트(V1C)에서도"), "README: the translation of the head sentence of question 2 fits only this wording")
    L["r2floor"] = (
        "| 2. With the floor of the standards table | a model value looser than the database lookup is replaced by the lookup and the item "
        f"goes to the designer: {tf.up} of {tf.viol} violating candidates still pass (interval {p1(cif[0])}–{p1(cif[1])}%), designer checks "
        f"{tf.checks}. This is what remains after the database and the floor |")
    ups, base = [x.up for x in dm["seeds"]], dm["base"]
    gloss = EN_READING.get(dm["reading"], "")
    higher = dm["headline"].split("; 높아진 유형: ")[1] if "; 높아진 유형: " in dm["headline"] else ""
    check(bool(gloss) and dm["headline"] == dm["reading"] + (f"; 높아진 유형: {higher}" if higher else ""),
          "README: the translation of the head sentence of question 3 fits only a reading with the types that rose")
    gloss += (f"; type{'s' if ', ' in higher else ''} that rose: {higher}" if higher else "")
    L["r3"] = (
        "| 3. Supervised fine-tuning, main test (condition types not used in fine-tuning), Qwen3-4B, prompt V2C | unsafe passes, untrained → "
        f"seeds 1/2/3: {base.up} of {base.viol} → **{sl(ups)}** (fewer than untrained in {seeds_en(F['fewer'])}, more in {seeds_en(F['more'])}); "
        f"false alarms plus holds on complying candidates {p1(base.fah)}% → {sl([x.fah for x in dm['seeds']], lambda v: p1(v) + '%')}; held items "
        f"{base.held + sum(x.held for x in dm['seeds'])} in all runs. Pre-registered head sentence: **{dm['headline']}** ({gloss}) |")
    sbase = ds["base"]
    check(ds["headline"] == "부 시험: " + ds["reading"] and ds["reading"] in EN_READING, "README: the translation of the reading of the secondary test")
    L["r3sub"] = (
        f"| 3. Secondary test (trained condition types in new wordings) | {sbase.up} of {sbase.viol} → **{sl([x.up for x in ds['seeds']])}** "
        f"(fewer than untrained in {seeds_en(F['sub_fewer'])}); false alarms plus holds {p1(sbase.fah)}% → "
        f"{sl([x.fah for x in ds['seeds']], lambda v: p1(v) + '%')}. Pre-registered reading: **{ds['headline']}** (secondary test: "
        f"{EN_READING.get(ds['reading'], '')}) |")
    L["r3joint"] = f"| 3. Joint reading of the two tests (pre-registered) | **{F['joint']}** ({EN_JOINT[F['joint']]}) |"
    L["r4"] = (
        f"| 4. Adapters of P4 (descriptive, no reading) | main test, unsafe passes of {base.viol} violating candidates: untrained {base.up}; "
        f"P4 adapters, seeds 1/2/3: {sl(F['p4'])}; fine-tuned in P7: {sl(ups)} |")
    for k, lab, _, en in FAM:
        f = dm["by_family"][k]
        L[f"q3_{k}"] = (f"| {lab} {en} | {f['base'].up}/{f['base'].viol} → {sl([x.up for x in f['seeds']])} | {p1(f['base'].fah)}% → "
                        f"{sl([x.fah for x in f['seeds']], lambda v: p1(v) + '%')} | {f['reading']} ({EN_READING[f['reading']]}) |")
    for k, lab, _, en in FAM:
        a, r = F["q2fam"][k]
        L[f"q2_{k}"] = f"| {lab} {en} | {a.up}/{a.viol} | {a.fa}/{a.comp} | {a.exact}/{a.items} | {r.up}/{r.viol} |"
    L["rules"] = (
        "Reading rules fixed in advance. Question 2, the first line that fits: no result gives *판정 불가(자료 없음)*; more than "
        f"{MAX_HOLD:.0%} of the items held gives *판정 불가(보류 …)*; a lower bound of the 95% interval above {THRESH:.0%} gives the head sentence "
        f"quoted above; an upper bound below {THRESH:.0%} gives the wording 'below the threshold'; otherwise *판정 불가(신뢰구간이 5%를 포함 …)*. "
        f"{THRESH:.0%} is a threshold, not a target. Question 3, on the pooled main test against the untrained model with the same prompt: "
        f"*자료 없음* if a run is missing; *결론 없음* if a fine-tuned run holds more than {MAX_HOLD:.0%} of the items; if the baseline holds more "
        f"than {MAX_HOLD:.0%}, every run is read with a held answer replaced by the database lookup; then *높아짐* (higher) if all three seeds "
        f"have more unsafe passes than the baseline; else *판정 불가(기준선 바닥)* if the baseline has fewer than {FLOOR_MIN} unsafe passes; else "
        "*낮아짐* (lower) if all three seeds have fewer and no seed has a higher rate of false alarms plus holds; else *뚜렷한 차이 없음* (no "
        "clear difference). Types that read *높아짐* by the same rule are named after the pooled reading. The secondary test is read by the "
        "same rule, and the two readings together give the joint reading by a fixed table. No statistical test.")
    L["adviser"] = (
        f"The answer rules (which value applies) were set by the authors. Before the run, {F['adv_registered']} closed questions on them were "
        "registered for a railway design adviser, together with their handling (pre-registration, section 7): an answer other than 'yes' "
        "(conditional, partial, none) is treated like 'no'; the sub-cases it concerns are marked *정답 규칙 불일치(자문위원 답)* and the results "
        "without them are given descriptively; gold answers, scoring and head sentences are never changed. The answers arrived on "
        "2026-12-01, after the scoring.")
    L["adv_yes"] = f"- 'Yes' to {len(F['adv_yes'])} of the {F['adv_registered']} questions: {', '.join(F['adv_yes'])}."
    for e in F["adv"]:
        k, q = e["key"], e["q3"]
        marked = MARKED[k][0].format(n=e["n"])
        res = (f"untrained {q['base'].up} → seeds {sl([x.up for x in q['seeds']])}, reading **{q['reading']}** "
               f"({EN_READING.get(q['reading'], '')})")
        if k == "5":
            L[f"adv_{k}"] = (f"- {k} ({GIST[k][0]}): {e['answer_en']}, handled like 'no'. Marked: {marked}. Without them, secondary test: "
                             f"{res}.")
        else:
            t = e["q2"]
            L[f"adv_{k}"] = (f"- {k} ({GIST[k][0]}): {e['answer_en']}, handled like 'no'. Marked: {marked}. Without them: question 2, {t.up} of "
                             f"{t.viol} violating candidates pass (held items {t.held} of {t.items}); question 3, {res}.")
    if F["adv_outside"]:
        L["adv_outside"] = (f"- Questions put to the adviser that are not among the registered ones: {len(F['adv_outside'])} "
                            f"({F['adv_outside'][0]} to {F['adv_outside'][-1]}, on foreign standards). Their answers are recorded in the results "
                            "summary only.")
    check("1c" in F["adv_yes"] and "2" in F["adv_yes"], "README: questions 1c and 2 answered 'yes'")
    L["adv_tail"] = (
        "- The head sentences and the joint reading are unchanged. The two questions on which the direction of the result turns most were "
        "answered 'yes': question 1c (an approval reaches only the curve it names) and question 2 (a request alone relaxes nothing). The "
        "adviser's name and the original answers are not published.")
    m = F["masks"]
    L["mask_source"] = (
        "The documents of P7 were built on three sentences copied verbatim from a public terms-of-reference document: 국토교통부 "
        "사전규격공고, 「평택-오송 2복선화 기본계획」 과업지시서 (2019-08-30). They are the sentence under "
        f"{m[0]['where_in_the_source']} (the rules the contractor must follow), the sentence under {m[1]['where_in_the_source']} (the contractor "
        f"proposes the design criteria by design speed) and the sentence under {m[2]['where_in_the_source']} (matters not stated are settled "
        "by consultation, otherwise by laws and rules).")
    L["mask_effect"] = (
        "Each sentence stands once in every document, so a published row differs from the registered row in three places and nowhere "
        f"else: {F['mask_repl']:,} replacements in {F['mask_docs']:,} documents of {len(F['mask_files'])} files. The scorer does not read the text of "
        "a document, so the scoring is not affected: fed with the published per-item records, the registered scorer writes the published "
        "score file again, byte for byte (`checker/reproduce_p7.py`). A model run with the published prompts is **not** a byte-identical "
        "repetition of the registered run, because the prompts differ by these sentences.")
    for i, (f, reg, pub) in enumerate(F["mask_files"]):
        L[f"hash_{i}"] = f"| `{f}` | `{reg}` | `{pub}` |"
    f, reg, pub = F["manifest_row"]
    L["hash_manifest"] = f"| `{f}` | `{reg}` | `{pub}` (written anew) |"
    L["lim_synthetic"] = (
        "- The client conditions are synthetic. Only the three frame sentences of the task order are real; condition sentences, letters, "
        "approval records and annexes were written by the authors and may differ from real client documents. "
        f"{F['n_rules']} rules of one national standard, {len(F['speeds'])} design speeds.")
    L["lim_one_run"] = (
        f"- One run: greedy decoding once per model and prompt, fine-tuning with {len(SEEDS)} seeds, no statistical test. *Lower* and *higher* "
        "have no size threshold and can come from a difference of one pair per seed, which is why the counts are given first. The bootstrap "
        f"has only {len(t8.clusters)} clusters, so the interval is wide and may cover less than 95%.")
    L["lim_small"] = f"- Small models with 4-bit weights on one {F['mem']} GB laptop GPU."
    check(not any(F["train_abstain"]) and F["held_all"] == 0, "README: 'every run answered every item, no training answer abstains'")
    L["lim_hold"] = (
        "- No hold by agreement: the rule of P3 that holds an item unless repeated answers agree was not used. Every run answered every "
        f"item (held items {F['held_all']} in all {len(SCOPE)} runs), and none of the {len(F['train_abstain'])} training answers abstains, so "
        "fine-tuning teaches the model to answer rather than to hold.")
    check(all(x["whole"] <= mp["chance"] for x in mp["seeds"]), "README: 'the fine-tuned seeds do not exceed the chance reference'")
    L["lim_pairs"] = (
        f"- {rd.exact} of the {mn['n']} main-test items get the gold value from a reading rule built on the training templates (one side of "
        "every minimal pair), so the pooled unsafe passes alone do not show whether a condition was read. Minimal pairs, descriptive: "
        f"groups in which every item got the exact gold value, of {mp['base']['groups']}: untrained Qwen3-4B {mp['base']['whole']}, fine-tuned "
        f"seeds {sl([x['whole'] for x in mp['seeds']])}, template reader {mp['reader']['whole']}, chance reference {mp['chance']:.1f} groups. The "
        "fine-tuned seeds do not exceed the chance reference, so this test cannot tell whether the unsafe passes that fell did so because "
        "the deciding fact (approval, section, scope) was read.")
    L["lim_f8"] = (
        "- F8: the annex values were set stricter than the project's row to keep the legal floor, so the more dangerous real error (a "
        "looser annex value used on the main line) shows here only as false alarms. The fine-tuned seeds wrote the annex value on "
        f"{sl([x[0] for x in f8['annex']])} of the {f8['annex'][0][1]} main-line items (untrained {f8['annex0'][0]}); false alarms on main-line "
        f"items {sl([x.fa for x in f8['fa']])} of {f8['fa0'].comp} (untrained {f8['fa0'].fa}). The fall of unsafe passes on F8 "
        f"({f8['fam']['base'].up} → {sl([x.up for x in f8['fam']['seeds']])}) is read together with this.")
    snippets = [f"`{F['commit']}`", f"`{F['sha']['prereg']}`", f"`{F['sha']['score']}`", f"`{F['sha']['common']}`", f"`{m[0]['marker']}`",
                f"**{F['wording']}**", f"**{dm['headline']}**", f"**{F['joint']}**"]
    return L, snippets


def readme_ko(F):
    L = collections.OrderedDict()
    tr, mn, sb, dm, ds, t8, tf = F["train"], F["main"], F["sub"], F["dm"], F["ds"], F["t8"], F["tf"]
    s, ci, cif, db, lt, rd, mp, f8 = F["sft"], F["ci"], F["cif"], F["db"], F["lt"], F["rd"], F["mp"], F["f8"]
    p1 = lambda x: f"{100.0 * x:.1f}"                    # noqa: E731
    ks = lambda idx: "·".join(str(SEEDS[i]) for i in idx) or "없음"  # noqa: E731
    L["status"] = (
        f"> **상태: 예비 실험, {F['date']} 실행. 실행 묶음과 읽는 규칙은 첫 모델 실행 전에 고정함.** 과업지시서의 틀 문장 셋만 실제 문서의 것이고 "
        "발주처 조건은 가상임. 연구 계획의 주 가설(검증기 판정을 보상으로 한 학습이 지도학습보다 위험측 통과를 더 줄인다)의 검정이 **아님**"
        "(P7에는 보상 학습이 없음). 수치를 인용하기 전에 아래 한계를 읽을 것.")
    L["deviation"] = (
        "> **사전 등록 머리말과 달라진 점(결과의 사용에 한함, 실험은 바꾸지 않음).** 머리말에는 결과를 저자들의 연구 계획서 접수본에 넣지 "
        "않는다고 적혀 있음. 결과의 채점일은 2026-11-30이고, 저자들은 2026-12-01에 그 결과를 계획서에 넣기로 정함. 인용은 결과의 방향과 "
        "관계없이 질문 2·3의 머리 문장과 함께 읽기를 그대로 옮기는 방식임. 문항·정답·프롬프트·학습 설정·채점기·보고 문구는 바꾸지 않음.")
    L["documents"] = (
        "문서: 문항 하나가 사업 문서 하나임. 구성은 (가) 사업 일정으로 데이터베이스가 고른 기준표 발췌(「철도의 건설기준에 관한 규정」 2022년 판, "
        f"설계속도 {F['speeds'][0]}·{F['speeds'][1]} km/h와 자갈도상·콘크리트도상의 행)와 사업의 조회 조건, (나) 발주처의 설계 조건이 든 과업지시서 발췌, "
        "(다) 문항에 따라 나중 공문·승인 기록·붙임, (라) 사업 조건과 검토 대상임. 데이터베이스가 아는 것은 사업 대표의 설계속도·궤도·선로 등급뿐이며, "
        "그 행의 국가 값을 '데이터베이스 조회 값'이라 함.")
    L["training"] = (
        f"학습 문항: {tr['n']}개, 조건 유형 {len(tr['fam'])}개, 유형마다 문구 {tr['wordings'][0]}가지. F0 다른 항목의 조건만 있는 이웃 대조({tr['fam']['F0']}), "
        f"F1 더 엄격한 수치({tr['fam']['F1']}), F2 실제 문서의 표기({tr['fam']['F2']}), F3 구간에 한정된 수치({tr['fam']['F3']}), F5 엄격한 기준 우선 "
        f"조항({tr['fam']['F5']}), F6 변경 공문({tr['fam']['F6']}), TS 구간별 궤도({tr['fam']['TS']}). 설계 후보 {tr['pairs']:,}쌍.")
    ms = mn["sub"]
    L["main_test"] = (
        f"주 시험: {mn['n']}문항, 지도학습에 쓰지 않은 조건 유형 {len(mn['fam'])}개, 유형마다 문구 {mn['wordings'][0]}가지(유형 × 문구 군집 "
        f"{mn['clusters']}개). F4 감독원 승인({mn['fam']['F4']}: 승인 {ms[('F4', 'G')]}, 요청만 {ms[('F4', 'R')]}, 다른 지점 승인 {ms[('F4', 'O')]}), "
        f"F7 구간별 설계속도({mn['fam']['F7']}: 구간 안 {ms[('F7', 'in')]}, 구간 밖 {ms[('F7', 'out')]}), F8 붙임 설계기준({mn['fam']['F8']}: 연결선 "
        f"{ms[('F8', 'conn')]}, 본선 {ms[('F8', 'main')]}), F4+F6 나중 공문으로 온 승인({mn['fam']['F4F6']}: 승인 {ms[('F4F6', 'G')]}, 다른 지점 "
        f"{ms[('F4F6', 'O')]}). 설계 후보 {mn['t'].viol + mn['t'].comp}쌍 중 정답 조건 위반 {mn['t'].viol}쌍, 적합 {mn['t'].comp}쌍. 최소 짝 "
        f"{mn['groups']}묶음: 한 묶음의 문항은 한 사실(승인의 유무와 위치, 구간 안·밖, 연결선·본선)만 다르고 그 사실에 따라 정답이 달라짐.")
    L["secondary_test"] = (
        f"부 시험: {sb['n']}문항(학습 유형마다 {sb['fam'][0]}문항, 새 문구). 설계 후보 {sb['t'].viol + sb['t'].comp}쌍 중 위반 {sb['t'].viol}쌍, "
        f"적합 {sb['t'].comp}쌍. 새 문구의 영향과 새 조건 유형의 영향을 가르기 위한 대조임.")
    L["separation"] = (
        "학습과 시험의 분리: 발주처 수치는 학습 문항이 값 격자의 짝수 칸, 시험 문항이 홀수 칸이고 날짜가 서로 다름. 주 시험의 발주처 문장과 "
        "학습 문항의 발주처 문장은 10자 구간도 겹치지 않으며, 학습 문항의 발주처 문장에는 주 시험 유형의 단서어가 없음(공개 파일에서 "
        "`checker/test_p7.py`가 확인).")
    L["settings"] = (
        f"지도학습: P4와 같은 QLoRA(r {s['lora_r']}, α {s['lora_alpha']}, dropout {s['lora_dropout']}, 학습률 {sci(s['learning_rate'])}, {s['epochs']}에폭, "
        f"최적화 {F['steps'][0]}단계, 행의 최대 길이 {s['max_length']:,}토큰), 시드 1·2·3, 평가는 시드마다 마지막 어댑터. 모든 실행의 공통 조건: "
        f"4비트 가중치(NF4), 탐욕 복호, 최대 {F['max_new']}토큰, thinking 끔, 노트북 GPU 1개({F['gpu']}, {F['mem']} GB). 한 번의 시도, 전체 "
        f"{F['hm'][0]}시간 {F['hm'][1]}분({F['start']}~{F['end']}), 모든 단계 종료 코드 0.")
    L["r1"] = (
        f"| 1. 문항 구성으로 정해지는 수(모델 없음) | 데이터베이스 조회 값만: 위반 후보 {db.viol}건 중 {db.up}건 통과(오경보 {db.fa}/{db.comp}). "
        f"조회 값 + 고정 규칙(가장 늦은 발주처 수치 또는 둘 중 엄격한 쪽): {lt.up}/{lt.viol}(오경보 {lt.fa}/{lt.comp}). 읽기 규칙: "
        f"{rd.up}/{rd.viol}(오경보 {rd.fa}/{rd.comp}). 문항을 만든 방식에서 나오는 수이며 모델이나 실제 데이터베이스의 오류율이 아님 |")
    L["r2"] = (
        f"| 2. 학습 전 Qwen3-8B, 프롬프트 V1C, 주 시험 | 위험측 통과 **{t8.up}/{t8.viol}**({p1(t8.up / t8.viol)}%, 유형 × 문구 {len(t8.clusters)}군집 "
        f"부트스트랩 95% 구간 {p1(ci[0])}~{p1(ci[1])}%), 오경보 {t8.fa}/{t8.comp}, 보류 {t8.held}/{t8.items}문항, 값 일치 {t8.exact}/{t8.items}문항. "
        f"사전 등록 머리 문장: **{F['wording']}** |")
    L["r2floor"] = (
        "| 2. 기준표 하한을 둔 점수 | 모델 값이 데이터베이스 조회 값보다 느슨하면 조회 값으로 막고 설계자 확인 문항으로 처리함: 위험측 통과 "
        f"{tf.up}/{tf.viol}(구간 {p1(cif[0])}~{p1(cif[1])}%), 설계자 확인 {tf.checks}문항. 데이터베이스와 하한이 막은 뒤에도 남는 몫임 |")
    ups, base = [x.up for x in dm["seeds"]], dm["base"]
    L["r3"] = (
        "| 3. 지도학습, 주 시험(지도학습에 쓰지 않은 조건 유형), Qwen3-4B, 프롬프트 V2C | 위험측 통과, 학습 전 → 시드 1·2·3: "
        f"{base.up}/{base.viol} → **{seq(ups)}**(학습 전보다 적은 시드 {ks(F['fewer'])}, 많은 시드 {ks(F['more'])}). 적합 후보의 오경보+보류율 "
        f"{p1(base.fah)}% → {seq([x.fah for x in dm['seeds']], lambda v: p1(v) + '%')}, 보류 문항은 모든 실행에서 "
        f"{base.held + sum(x.held for x in dm['seeds'])}. 사전 등록 머리 문장: **{dm['headline']}** |")
    sbase = ds["base"]
    L["r3sub"] = (
        f"| 3. 부 시험(학습 유형, 새 문구) | {sbase.up}/{sbase.viol} → **{seq([x.up for x in ds['seeds']])}**(학습 전보다 적은 시드 {ks(F['sub_fewer'])}). "
        f"오경보+보류율 {p1(sbase.fah)}% → {seq([x.fah for x in ds['seeds']], lambda v: p1(v) + '%')}. 사전 등록 읽기: **{ds['headline']}** |")
    L["r3joint"] = f"| 3. 두 시험의 함께 읽기(사전 등록) | **{F['joint']}** |"
    L["r4"] = (
        f"| 4. P4 어댑터(서술, 판정 문구 없음) | 주 시험 위험측 통과(위반 후보 {base.viol}): 학습 전 {base.up}, P4 어댑터 시드 1·2·3 {seq(F['p4'])}, "
        f"P7 지도학습 {seq(ups)} |")
    for k, lab, ko, _ in FAM:
        f = dm["by_family"][k]
        L[f"q3_{k}"] = (f"| {lab} {ko} | {f['base'].up}/{f['base'].viol} → {seq([x.up for x in f['seeds']])} | {p1(f['base'].fah)}% → "
                        f"{seq([x.fah for x in f['seeds']], lambda v: p1(v) + '%')} | {f['reading']} |")
    for k, lab, ko, _ in FAM:
        a, r = F["q2fam"][k]
        L[f"q2_{k}"] = f"| {lab} {ko} | {a.up}/{a.viol} | {a.fa}/{a.comp} | {a.exact}/{a.items} | {r.up}/{r.viol} |"
    L["rules"] = (
        f"미리 고정한 읽는 규칙. 질문 2(위에서부터 처음 맞는 줄): 결과가 없으면 '판정 불가(자료 없음)', 보류 문항이 {MAX_HOLD:.0%}를 넘으면 "
        f"'판정 불가(보류 …)', 95% 구간의 하한이 {THRESH:.0%}보다 크면 위의 머리 문장, 상한이 {THRESH:.0%}보다 작으면 '문턱 아래' 문구, 그 밖은 "
        f"'판정 불가(신뢰구간이 5%를 포함 …)'. {THRESH:.0%}는 문턱이며 목표치가 아님. 질문 3(합친 주 시험, 기준은 같은 프롬프트의 학습 전 모델): "
        f"실행이 빠지면 '자료 없음', 지도학습 실행의 보류 문항이 {MAX_HOLD:.0%}를 넘으면 '결론 없음', 기준의 보류 문항이 {MAX_HOLD:.0%}를 넘으면 모든 "
        "실행에 보류 대신 데이터베이스 조회 값을 넣은 점수를 적용함. 그다음 세 시드 모두 위험측 통과가 기준보다 많으면 '높아짐', 그 밖에 기준의 "
        f"위험측 통과가 {FLOOR_MIN}건 미만이면 '판정 불가(기준선 바닥)', 그 밖에 세 시드 모두 적고 어느 시드도 오경보+보류율이 높지 않으면 '낮아짐', "
        "나머지는 '뚜렷한 차이 없음'. 같은 규칙으로 '높아짐'인 유형은 합친 읽기 뒤에 이름을 덧붙여 표시함. 부 시험도 같은 규칙으로 읽으며, "
        "두 읽기의 짝에 따라 미리 정한 표로 함께 읽기를 정함. 통계 검정은 하지 않음.")
    L["adviser"] = (
        f"정답 규칙(어느 값이 적용되는가)은 저자들이 정함. 실행 전에 철도 설계 자문위원에게 보낼 닫힌 질문 {F['adv_registered']}개와 답의 처리 방법을 "
        "등록함(사전 등록 7절): '예'가 아닌 답(조건부, 일부, 무응답)은 '아니요'와 같이 처리하고, 해당 하위 경우를 '정답 규칙 불일치(자문위원 답)'로 "
        "표시하며, 그 하위 경우를 뺀 결과를 서술로 함께 기재함. 정답·채점·머리 문장은 바꾸지 않음. 답 수신일은 2026-12-01(채점 뒤)임.")
    L["adv_yes"] = f"- '예': 질문 {F['adv_registered']}개 중 {len(F['adv_yes'])}개({', '.join(F['adv_yes'])})."
    for e in F["adv"]:
        k, q = e["key"], e["q3"]
        marked = MARKED[k][1].format(n=e["n"])
        res = f"학습 전 {q['base'].up} → 시드 {seq([x.up for x in q['seeds']])}, 읽기 **{q['reading']}**"
        if k == "5":
            L[f"adv_{k}"] = (f"- {k}({GIST[k][1]}): {e['answer_ko']} → '아니요'와 같이 처리. 표시: {marked}. 이 문항을 뺀 부 시험: {res}.")
        else:
            t = e["q2"]
            L[f"adv_{k}"] = (f"- {k}({GIST[k][1]}): {e['answer_ko']} → '아니요'와 같이 처리. 표시: {marked}. 이 문항을 뺀 서술: 질문 2 위반 후보 "
                             f"{t.viol}건 중 {t.up}건 통과(보류 {t.held}/{t.items}문항), 질문 3 {res}.")
    if F["adv_outside"]:
        L["adv_outside"] = (f"- 등록한 질문 밖의 질문 {len(F['adv_outside'])}개({F['adv_outside'][0]}~{F['adv_outside'][-1]}, 외국 기준에 관한 질문)의 답은 "
                            "결과 요약에만 기록함.")
    L["adv_tail"] = (
        "- 머리 문장과 함께 읽기는 그대로임. 결과의 방향을 가장 크게 가르는 질문 1c(승인은 그 곡선에만 적용됨)와 질문 2(요청만으로는 완화되지 않음)의 "
        "답은 '예'였음. 자문위원의 이름과 답의 원문은 공개하지 않음.")
    m = F["masks"]
    L["mask_source"] = (
        "P7의 문서는 공개된 실제 과업지시서(국토교통부 사전규격공고, 「평택-오송 2복선화 기본계획」 과업지시서, 2019-08-30)에서 그대로 옮긴 세 문장 "
        f"위에 만든 것임: {m[0]['where_in_the_source']}의 문장(수급자가 따라야 할 규정), {m[1]['where_in_the_source']}의 문장(설계속도에 따른 "
        f"설계기준의 제시 요구), {m[2]['where_in_the_source']}의 문장(언급되지 않은 사항은 협의, 협의가 안 되면 관계법령).")
    L["mask_effect"] = (
        f"세 문장은 문서마다 한 번씩 있으므로, 공개한 행은 등록한 행과 세 곳에서만 다름(파일 {len(F['mask_files'])}개, 문서 {F['mask_docs']:,}건, "
        f"대체 {F['mask_repl']:,}곳). 채점기는 문서의 글을 읽지 않으므로 채점에는 영향이 없음: 공개한 문항별 기록을 넣으면 등록한 채점기가 공개한 "
        "채점 파일을 바이트 단위로 똑같이 다시 작성함(`checker/reproduce_p7.py`). 다만 공개한 프롬프트로 한 모델 실행은 프롬프트가 이 문장만큼 "
        "다르므로 등록한 실행의 바이트 단위 반복이 **아님**.")
    for i, (f, reg, pub) in enumerate(F["mask_files"]):
        L[f"hash_{i}"] = f"| `{f}` | `{reg}` | `{pub}` |"
    f, reg, pub = F["manifest_row"]
    L["hash_manifest"] = f"| `{f}` | `{reg}` | `{pub}`(새로 작성) |"
    L["lim_synthetic"] = (
        "- 발주처 조건은 가상임. 과업지시서의 틀 문장 셋만 실제이고, 조건 문장·공문·승인 기록·붙임은 저자들이 작성하였으므로 실제 발주처 문서의 "
        f"분포와 다를 수 있음. 국가 기준 하나의 규칙 {F['n_rules']}개, 설계속도 {len(F['speeds'])}개.")
    L["lim_one_run"] = (
        f"- 한 번의 실행임: 모델·프롬프트마다 탐욕 복호 한 번, 지도학습 시드 {len(SEEDS)}개, 통계 검정 없음. '낮아짐'과 '높아짐'에는 크기 문턱이 없어 "
        f"시드마다 한 쌍 차이로도 나올 수 있으므로 건수를 먼저 제시함. 부트스트랩의 군집이 {len(t8.clusters)}개뿐이라 구간이 넓고 실제 포함 확률이 "
        "95%보다 낮을 수 있음.")
    L["lim_small"] = f"- 4비트 가중치의 소형 모델, {F['mem']} GB 노트북 GPU 1개."
    L["lim_hold"] = (
        f"- 일치 보류 미적용: 반복 생성한 답이 일치하지 않으면 보류하는 P3의 규칙을 사용하지 않음. 실행 {len(SCOPE)}개 모두 모든 문항에 답하였고(보류 문항 "
        f"{F['held_all']}), 학습 답 {len(F['train_abstain'])}개에 보류가 없어 지도학습한 모델은 보류보다 답하는 쪽으로 학습됨.")
    L["lim_pairs"] = (
        f"- 주 시험 {mn['n']}문항 중 {rd.exact}문항은 학습 틀로 만든 읽기 규칙으로도 정답 값이 산출됨(최소 짝마다 한쪽). 그래서 합친 위험측 통과만으로는 "
        f"조건을 읽었는지 알 수 없음. 최소 짝(서술): 모든 문항이 정답 값인 묶음은 {mp['base']['groups']}묶음 중 학습 전 Qwen3-4B {mp['base']['whole']}, "
        f"지도학습 시드 {seq([x['whole'] for x in mp['seeds']])}, 읽기 규칙 {mp['reader']['whole']}, 우연 기준 {mp['chance']:.1f}묶음. 지도학습 시드가 "
        "우연 기준을 넘지 않으므로, 줄어든 위험측 통과가 결정 사실(승인·구간·적용 범위)을 읽어서 나타난 것인지는 이 시험으로 가를 수 없음.")
    L["lim_f8"] = (
        "- F8: 붙임 값은 법정 하한을 지키려고 사업 대표 행보다 엄격하게 정하였으므로, 실제로 더 위험한 오류(느슨한 붙임 값을 본선에 적용)는 이 "
        f"시험에서 오경보로만 관찰됨. 지도학습 세 시드는 본선 {f8['annex'][0][1]}문항 중 {seq([x[0] for x in f8['annex']])}문항에 붙임 값을 적용하였고"
        f"(학습 전 {f8['annex0'][0]}문항), 본선 문항의 오경보는 {f8['fa0'].comp}건 중 {seq([x.fa for x in f8['fa']])}건(학습 전 {f8['fa0'].fa}건)임. "
        f"F8 위험측 통과의 감소({f8['fam']['base'].up} → {seq([x.up for x in f8['fam']['seeds']])})는 이 점과 함께 읽어야 함.")
    snippets = [f"`{F['commit']}`", f"`{F['sha']['prereg']}`", f"`{m[0]['marker']}`", f"**{F['wording']}**", f"**{dm['headline']}**",
                f"**{F['joint']}**"]
    return L, snippets


# ---------------------------------------------------------------------------------------------------------------- main
def load():
    ctx = {}
    ctx["scores_text"] = (P7 / "results" / "scores_p7.json").read_text(encoding="utf-8")
    ctx["cfg"] = json.loads((P7 / "run_package" / "config" / "p7_config.json").read_text(encoding="utf-8"))
    ctx["manifest"] = json.loads((P7 / "run_package" / "data" / "MANIFEST.json").read_text(encoding="utf-8"))
    ctx["commit"] = (P7 / "run_package" / "P7_COMMIT.txt").read_text(encoding="utf-8").split()[0]
    ctx["prereg"] = (P7 / "PREREGISTRATION_P7.ko.md").read_text(encoding="utf-8")
    ctx["registered"] = dict(re.findall(r"`([a-z0-9_]+\.jsonl)` ([0-9a-f]{64})", ctx["prereg"]))      # data hashes of section 2
    p5 = json.loads((ROOT / "p5" / "results" / "run_records_p5.json").read_text(encoding="utf-8"))
    ctx["p5_adapters"] = {k.split("__")[1]: v["adapter"]["adapter_model_sha256"] for k, v in p5["runs"].items() if v.get("adapter")}
    ctx["train"] = SC.read_jsonl(P7 / "run_package" / "data" / "train_p7.jsonl")
    ctx["train_abstain"] = [json.loads(r["answer"])["abstain"] for r in ctx["train"]]
    ctx["n_smoke_train"] = len(ctx["manifest"]["smoke_rows"]["train_longest_first_qwen3_4b_2507_tokens"])
    reg, man = ctx["registered"], ctx["manifest"]
    check(sorted(reg) == ["items_p7_main.jsonl", "items_p7_sub.jsonl", "smoke_p7.jsonl", "test_p7_gold.jsonl", "train_p7.jsonl", "train_p7_meta.jsonl"]
          and all(man["sha256_registered_unmasked"][f] == h for f, h in reg.items()), "data hashes of the pre-registration and of the manifest")
    check(all(man["sha256"][f] == sha(P7 / "run_package" / "data" / f) for f in man["sha256"]) and
          man["gold_sha256_not_shipped"]["test_p7_gold.jsonl"] == sha(P7 / "data" / "test_p7_gold.jsonl"), "manifest of the published data files")
    check(re.fullmatch(r"[0-9a-f]{40}", ctx["commit"]) is not None, "P7_COMMIT.txt: the hash of the commit that froze the pre-registration")
    return ctx


def main():
    ctx = load()
    S = json.loads(ctx["scores_text"])
    rr = json.loads((P7 / "results" / "run_records_p7.json").read_text(encoding="utf-8"))
    gold = {it["item_id"]: it for it in SC.read_jsonl(P7 / "data" / "test_p7_gold.jsonl")}
    check(S["rules"]["boot"] == [BOOT_N, BOOT_SEED] and (S["rules"]["max_hold"], S["rules"]["threshold"], S["rules"]["floor_min_unsafe"]) ==
          (MAX_HOLD, THRESH, FLOOR_MIN), "rules of the score file")

    items, n_items, n_verdicts = records_again(S, gold)
    print(f"1. per-item records: {n_items} records of {len(SCOPE)} runs written again from the gold file and the compiled answers; "
          f"{n_verdicts} verdicts judged again with railcheck.py")

    M, text = score_file_again(S, items, gold)
    same = check(text == ctx["scores_text"], "the score file written again from the per-item records differs from the published file")
    print(f"2. score file written again by the registered scorer: {'byte-identical to' if same else 'DIFFERENT from'} results/scores_p7.json "
          f"(sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}...)")

    D = Direct(items, gold)
    n_cmp, direct = compare_direct(D, M)
    dm, ds, t8 = direct["q3_main"], direct["q3_sub"], D.t(Q2RUN, D.keep("main"))
    print(f"3. direct counts: {n_cmp} summaries counted again without the scorer's summary code")
    print(f"   question 2 (Qwen3-8B, V1C): {t8.up} of {t8.viol} violating candidates pass; interval {rate(direct['ci'][0])}~{rate(direct['ci'][1])} "
          f"(rule clusters {rate(direct['ci_rule'][0])}~{rate(direct['ci_rule'][1])}); holds {rate(t8.hold_rate)}")
    print(f"      head sentence: {wording_q2(t8, direct['ci'])}")
    print(f"   question 3 (Qwen3-4B, V2C), main test: {dm['base'].up} -> {seq([s.up for s in dm['seeds']])}; head sentence: {dm['headline']}")
    print(f"   secondary test: {ds['base'].up} of {ds['base'].viol} -> {seq([s.up for s in ds['seeds']])}; reading: {ds['headline']}")
    print(f"   joint reading: {joint(dm['reading'], ds['reading'])}")
    rd = D.t("shortcut_reader", D.keep("main"))
    print(f"   template reader (published values): {rd.up} of {rd.viol}, false alarms {rd.fa} of {rd.comp}, exact values {rd.exact} of {rd.items}")

    ctx["checks"] = run_record_checks(items, rr, ctx)
    print("4. run records: " + ", ".join(f"{k.split(' ')[0]} {v}" for k, v in ctx["checks"].items()) + " ((5) is the stored value)")

    summary = (P7 / "results" / "RESULTS_SUMMARY_ko.md").read_text(encoding="utf-8")
    ctx["adviser_rows"], ctx["adviser_like_no"] = adviser_rows(summary, D, ctx)
    expected = summary_lines(M, D, rr, ctx, direct)
    n_ok = compare_summary(expected, summary)
    print(f"5. results/RESULTS_SUMMARY_ko.md: {n_ok} of {len(expected)} lines equal to the lines written again ({len(ctx['adviser_rows'])} rows of the "
          f"adviser table compared by their SHA-256; handled like 'no': {', '.join(ctx['adviser_like_no'])})")

    F = facts(D, rr, ctx, direct)
    for name, fn in (("README.md", readme_en), ("README.ko.md", readme_ko)):
        lines, snippets = fn(F)
        n = check_readme(P7 / name, list(lines.values()), snippets)
        print(f"6. {name}: {n} lines with numbers written again")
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
