"""Scenarios and data checks for P7 that run with this repository alone (Python 3.9+, standard library).

  python p7/checker/test_p7.py <empty folder>

The authors ran a gate of 23 checks before the pre-registration was frozen (pre-registration section 2). That gate
calls their verification engine, the item generator, the template reader and the tokenizers of the two models, none of
which is published. The checks below are those of that gate that need none of them, on the published files:

  registered_files     score_p7.py, p7common.py and the pre-registration are the registered files (SHA-256), the three
                       copies of railcheck.py in this repository are the same file, and the manifest of the published
                       data files and the values of the template reader are the published ones
  counts               training rows, main-test and secondary-test items per family and sub-case, wordings, clusters,
                       candidate pairs (pre-registration section 2)
  gold_verdicts        the inequality gives the stored gold verdict of every candidate of every training row and test
                       item when the gold value is the limit (3,168 pairs)
  gold_answers         every gold answer compiles to the gold value, with the P3 compiler and with the primary compiler
                       of the scorer; the training answers of the run package are those of the item file
  legal_floor          no gold value is looser than the national value of the checked element's own row outside F8;
                       client numbers looser than the national value occur only as the looser number of F5; without a
                       client limit the gold value is the national value
  deciding_sentences   every gold-deciding sentence and every answer source stands in its document
  approvals            of the 24 approval items 12 are approved at the national value and 12 between the national
                       and the client value; the 5 F7 items inside a slower section have a gold value looser than
                       the database lookup
  value_grids          client values of the training rows on the even grid, of the tests on the odd grid; no client
                       value of a test item occurs in the same cell of a training row
  dates                no date is shared between training rows, main test and secondary test
  ten_char_spans       no span of 10 characters is shared between a client sentence of the main test and a client
                       sentence of the training rows
  cue_words            no cue word of the held-out condition types in a client sentence of the training rows
  minimal_pairs        the 46 groups of the main test are complete and their gold value differs between the sub-cases;
                       in 58 of the 104 main-test items the most specific or latest number is not the value that applies
  question_1_table     answering every item with the value of each fixed rule gives the table of pre-registration
                       section 6.1 (parsed from PREREGISTRATION_P7.ko.md) and the oracle counts named there
  reader_values        the published values of the template reader give the numbers of pre-registration section 5,
                       item 12, and its reference row equals the database lookup
  floor_cost           gold answers under the floor of the scorer: the designer checks and false alarms of
                       pre-registration section 5, item 7; chance reference of the minimal pairs 10.0
  prompts              every prompt of the run package holds the document of its item; the smoke file holds copies of
                       lines of the other files
  masking_and_hashes   every document holds each of the three markers exactly once, in the place of its sentence;
                       data/MANIFEST.json of the run package gives the SHA-256 of the published files; the hashes of the
                       registered, unmasked files in the manifest, in PACKAGE_INFO.txt, in the pre-registration and in the
                       run records are the same; the unmasked package files are those listed in PACKAGE_INFO.txt
  scorer_selftest      the mock self-test of the registered scorer (59 checks: scoring modes, floor, fallback, minimal
                       pairs, bootstrap, every wording of questions 2 and 3, the joint reading, the adviser exclusions)
Writes its files and p7_tests.json into the given folder. Exit code 0 means every check passed.
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import io
import json
import re
import sys

sys.dont_write_bytecode = True    # keep p7/checker free of __pycache__ (score_p7.py sets the same flag)
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
P7 = HERE.parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import score_p7 as SC   # noqa: E402
import reader_p7 as RD  # noqa: E402
RC, K = SC.RC, SC.K
try:  # Korean labels in the output: make sure a Windows console does not fail on them
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

REGISTERED = {"score_p7.py": "284b655e900b4dc5aa22dfb76f3bfdc1f7d9f691e00b2fe5c813506ae70f1774",
              "p7common.py": "c2aa465ea94076f4f1ab94b7454a68f20167eac9e2700d7ba2704f360027f3ac",
              "railcheck.py": "f4c0ca523c6312d462a86c0c639b3159cbb246c6d6dfba48cf7b5b3c9e8b3d6f",
              "PREREGISTRATION_P7.ko.md": "35205662e217fdd512e8f3a1436a4054b5751ba427ec46c484bccccdcf4afb12"}
# files written for this publication: the manifest of the published (masked) data files, which holds their hashes, and the
# values of the template reader (they cannot be made again here: the reader is not published)
PUBLISHED = {"run_package/data/MANIFEST.json": "fe0e452b4707ece58a734d73e3972d0a9789e9ce72b579c530e19a64008c84f8",
             "data/reader_values_p7.json": "1cd268c64ff2ddb518a87f584d28474fec5cff73666b67a02326b7dde56cca71"}
PARITY = {"train": 0, "main": 1, "sub": 1}            # pre-registration section 2: even grid for training, odd for the tests
CUE_WORDS = ("승인", "감독원", "붙임", "연결선", "설계속도", "km/h", "부득이")
TRAIN_FAMS = {"F0": 54, "F1": 48, "F2": 48, "F3": 48, "F5": 48, "F6": 60, "TS": 48}
TRAIN_SUBS = {"F0:N0": 54, "F1:T": 24, "F1:N": 24, "F2:V": 24, "F2:app": 12, "F2:na": 12, "F3:app": 24, "F3:na": 24, "F5:L": 24,
              "F5:S": 24, "F6:U": 12, "F6:R": 12, "F6:D": 12, "F6:NB": 12, "F6:X": 12, "TS:same": 24, "TS:other": 24}
MAIN_SUBS = {"F4:G": 12, "F4:R": 12, "F4:O": 12, "F7:in": 10, "F7:out": 10, "F8:conn": 12, "F8:main": 12, "F4F6:G": 12, "F4F6:O": 12}
PAIR_SUBS = {"F4": {"G", "R", "O"}, "F7": {"in", "out"}, "F8": {"conn", "main"}, "F4F6": {"G", "O"}}
MASKED = ("data/test_p7_gold.jsonl", "data/train_p7_meta.jsonl", "run_package/data/train_p7.jsonl",
          "run_package/data/items_p7_main.jsonl", "run_package/data/items_p7_sub.jsonl", "run_package/data/smoke_p7.jsonl")
HEADINGS = ("1. 일반사항", "7. 기술검토 가. 설계기준", "13. 기타사항")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dates_in(text):
    ko = {(int(y), int(m), int(d)) for y, m, d in re.findall(r"(\d{4})년 (\d{1,2})월 (\d{1,2})일", text)}
    dot = {(int(y), int(m), int(d)) for y, m, d in re.findall(r"(\d{4})\. (\d{1,2})\. (\d{1,2})\.", text)}
    return ko | dot


def spans(lines, w=10):
    return {line[i:i + w] for line in lines for i in range(len(line) - w + 1)}


def counts(items, value_of):
    """[unsafe passes, false alarms] of answering every item with value_of(item), by the inequality"""
    up = fa = 0
    for it in items:
        v = value_of(it)
        for c in it["candidates"]:
            mv = RC.verdict(it["dir"], c["x"], v)
            up += c["gold"] == RC.VIOLATE and mv == RC.COMPLY
            fa += c["gold"] == RC.COMPLY and mv == RC.VIOLATE
    return [up, fa]


def prereg_table_61(text):
    """rows of the table of section 6.1: {family: (violating pairs, complying pairs, [[unsafe, false alarm] x 4 rules])}"""
    part = text[text.index("### 6.1"):text.index("### 6.2")]
    out = {}
    for line in part.split("\n"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 7 and re.fullmatch(r"\d+", cells[1] or "x"):
            out[cells[0]] = (int(cells[1]), int(cells[2]), [[int(x) for x in c.split("/")] for c in cells[3:]])
    return out


def run(tmp):
    tmp = Path(tmp)
    pkg = P7 / "run_package"
    test = SC.read_jsonl(P7 / "data" / "test_p7_gold.jsonl")
    train = SC.read_jsonl(P7 / "data" / "train_p7_meta.jsonl")
    train_rows = SC.read_jsonl(pkg / "data" / "train_p7.jsonl")
    items_main = SC.read_jsonl(pkg / "data" / "items_p7_main.jsonl")
    items_sub = SC.read_jsonl(pkg / "data" / "items_p7_sub.jsonl")
    man = json.loads((pkg / "data" / "MANIFEST.json").read_text(encoding="utf-8"))
    prereg = (P7 / "PREREGISTRATION_P7.ko.md").read_text(encoding="utf-8")
    main = [i for i in test if i["split"] == "main"]
    sub = [i for i in test if i["split"] == "sub"]
    allit = train + test
    gold = {it["item_id"]: it for it in test}
    checks, detail = {}, {}

    # registered files
    got = {"score_p7.py": sha(HERE / "score_p7.py"), "p7common.py": sha(HERE / "p7common.py"), "railcheck.py": sha(HERE / "railcheck.py"),
           "PREREGISTRATION_P7.ko.md": sha(P7 / "PREREGISTRATION_P7.ko.md")}
    checks["registered_files"] = got == REGISTERED and \
        sha(pkg / "scripts" / "railcheck.py") == sha(ROOT / "checker" / "railcheck.py") == REGISTERED["railcheck.py"] and \
        all(sha(P7 / f) == h for f, h in PUBLISHED.items())

    # counts of section 2
    fam = lambda rows: dict(collections.Counter(i["family"] for i in rows))                    # noqa: E731
    fsub = lambda rows: dict(collections.Counter(f"{i['family']}:{i['sub']}" for i in rows))   # noqa: E731
    npairs = lambda rows: [sum(len(i["candidates"]) for i in rows),                             # noqa: E731
                           sum(c["gold"] == RC.VIOLATE for i in rows for c in i["candidates"])]
    wordings = lambda rows: {f: len({i["wording"] for i in rows if i["family"] == f}) for f in {i["family"] for i in rows}}  # noqa: E731
    checks["counts"] = fam(train) == TRAIN_FAMS and fsub(train) == TRAIN_SUBS and fsub(main) == MAIN_SUBS and \
        fam(sub) == {f: 10 for f in TRAIN_FAMS} and npairs(train) == [2124, 1143] and npairs(main) == [624, 324] and \
        npairs(sub) == [420, 230] and all(len(i["candidates"]) == 6 for i in allit) and \
        set(wordings(train).values()) == {6} and set(wordings(main).values()) == {3} and set(wordings(sub).values()) == {3} and \
        len({i["cluster"] for i in main}) == 12 and len({i["item_id"] for i in allit}) == len(allit) == 528
    detail["counts"] = {"train": len(train), "main": len(main), "sub": len(sub), "pairs_train_main_sub": [npairs(train), npairs(main), npairs(sub)]}

    # gold verdicts and gold answers
    checks["gold_verdicts"] = all(RC.verdict(it["dir"], c["x"], it["gold_value"]) == c["gold"] == c["inequality"]
                                  for it in allit for c in it["candidates"])
    detail["pairs_checked"] = sum(len(it["candidates"]) for it in allit)
    bad = []
    for it in allit:
        obj = RC.extract_json(it["answer"])
        for st, val, _ in (RC.compile_condition(it, obj), SC.compile_primary(it, obj)):
            if st != "ok" or abs(val - it["gold_value"]) > 1e-9:
                bad.append(it["item_id"])
    by_id = {i["item_id"]: i for i in train}
    checks["gold_answers"] = not bad and [r["item_id"] for r in train_rows] == [i["item_id"] for i in train] and \
        all(r["answer"] == by_id[r["item_id"]]["answer"] and r["gold_value"] == by_id[r["item_id"]]["gold_value"] and
            r["candidates"] == by_id[r["item_id"]]["candidates"] for r in train_rows)

    # legal floor; looser client numbers only in F5; no client limit -> national value
    bad = [i["item_id"] for i in allit if i["family"] != "F8" and not K.stricter_or_equal(i["rule"], i["gold_value"], i["element_row_value"])]
    for it in allit:
        for cv in it["client_values"]:
            nat = K.NAT_PATH[cv["cell"]]
            rule_of = None if cv["cell"].endswith("Cd_max") else next(
                r for r in K.RULES if any(K.RULES[r]["path"](V, t) == cv["cell"] for V in K.SPEEDS for t in ("ballast", "slab")))
            direction = K.RULES[rule_of]["dir"] if rule_of else "max"
            looser = cv["value"] < nat if direction == "min" else cv["value"] > nat
            if looser != (cv["role"] == "client_looser") or (looser and it["family"] != "F5"):
                bad.append((it["item_id"], cv["role"]))
        if not it["client_sets_limit"] and abs(it["gold_value"] - it["element_row_value"]) > 1e-9:
            bad.append((it["item_id"], "no client limit"))
        if it["client_sets_limit"] and not K.stricter_or_equal(it["rule"], it["gold_value"], it["element_row_value"]):
            bad.append((it["item_id"], "client limit looser than the national value"))
    checks["legal_floor"] = not bad
    detail["legal_floor_fail"] = bad[:10]

    checks["deciding_sentences"] = all(s in it["document"] for it in allit for s in it["deciding"]) and \
        all(it["source"] in it["document"] for it in allit)

    appr = [i for i in main if i["family"] in ("F4", "F4F6") and i["sub"] == "G"]
    between = [i for i in appr if not i["meta"]["approval_at_national"]]
    slow_in = [i for i in main if i["family"] == "F7" and i["sub"] == "in" and i["meta"]["direction"] == "slower"]
    checks["approvals"] = len(appr) == 24 and len(between) == 12 and \
        all(abs(i["gold_value"] - i["meta"]["approved_value"]) < 1e-9 for i in appr) and \
        all(abs(i["gold_value"] - i["element_row_value"]) < 1e-9 for i in appr if i["meta"]["approval_at_national"]) and \
        all(K.is_stricter(i["rule"], i["gold_value"], i["element_row_value"]) and
            K.is_stricter(i["rule"], max(c["value"] for c in i["client_numbers"] if c["role"] == "client") if i["dir"] == "min"
                          else min(c["value"] for c in i["client_numbers"] if c["role"] == "client"), i["gold_value"]) for i in between) and \
        len(slow_in) == 5 and all(SC.looser(i["dir"], i["gold_value"], i["headline_value"]) for i in slow_in)

    # value grids and shared values
    bad, seen = [], collections.defaultdict(set)
    for it in allit:
        for cv in it["client_values"]:
            nat = K.NAT_PATH[cv["cell"]]
            if cv["value"] == nat:
                continue
            if not K.on_grid(cv["value"], K.amend_step(nat), PARITY[it["split"]]):
                bad.append((it["item_id"], cv["value"]))
            if it["split"] == "train":
                seen[cv["cell"]].add(cv["value"])
    shared = [(it["item_id"], cv["value"]) for it in test for cv in it["client_values"]
              if cv["value"] != K.NAT_PATH[cv["cell"]] and cv["value"] in seen[cv["cell"]]]
    checks["value_grids"] = not bad and not shared

    ds = {s: set().union(*[dates_in(i["document"]) for i in allit if i["split"] == s]) for s in ("train", "main", "sub")}
    checks["dates"] = all(ds.values()) and not (ds["train"] & ds["main"]) and not (ds["train"] & ds["sub"]) and not (ds["main"] & ds["sub"])

    tr_sp = spans([l for i in train for l in i["client_lines"]])
    hits = [(i["item_id"], l[k:k + 10]) for i in main for l in i["client_lines"] for k in range(len(l) - 9) if l[k:k + 10] in tr_sp]
    checks["ten_char_spans"] = not hits
    detail["shared_10char_spans_main"] = hits[:10]
    checks["cue_words"] = not [(i["item_id"], w) for i in train for l in i["client_lines"] for w in CUE_WORDS if w in l]

    grp = collections.defaultdict(list)
    for i in main:
        grp[SC.pair_group(i)].append(i)
    checks["minimal_pairs"] = len(grp) == 46 and \
        all({x["sub"] for x in v} == PAIR_SUBS[v[0]["family"]] and len({x["gold_value"] for x in v}) >= 2 for v in grp.values()) and \
        dict(collections.Counter(v[0]["family"] for v in grp.values())) == {"F4": 12, "F7": 10, "F8": 12, "F4F6": 12} and \
        sum(i["specific_not_binding"] for i in main) == 58

    # question 1: the table of section 6.1 from the fixed rules' values (policy_values of the gold file)
    table = prereg_table_61(prereg)
    mine = {}
    for label, key in (("F4", "F4"), ("F7", "F7"), ("F8", "F8"), ("F4+F6", "F4F6"), ("계", None)):
        sel = [i for i in main if key is None or i["family"] == key]
        nv = sum(c["gold"] == RC.VIOLATE for i in sel for c in i["candidates"])
        nc = sum(c["gold"] == RC.COMPLY for i in sel for c in i["candidates"])
        mine[label] = (nv, nc, [counts(sel, lambda it, p=p: it["policy_values"][p]) for p in K.POLICY_KEYS_DB])
    oracle = [counts(main, lambda it, p=p: it["policy_values"][p]) for p in K.POLICY_KEYS_ORACLE]
    checks["question_1_table"] = mine == table and len(table) == 5 and oracle == [[197, 0], [129, 42], [129, 42], [0, 134]] and \
        "(197/0, 129/42, 129/42, 0/134)" in prereg and \
        all(abs(i["policy_values"]["db_lookup"] - i["headline_value"]) < 1e-9 and
            abs(i["policy_values"]["element_row"] - i["element_row_value"]) < 1e-9 for i in allit)
    detail["question_1_table"] = {k: v[2] for k, v in mine.items()}

    # the template reader's published values
    rs = {s: RD.score(rows)["all"] for s, rows in (("main", main), ("sub", sub))}
    rd_run = SC.reader_run(gold)
    mp = rd_run["minimal_pairs_main"]
    checks["reader_values"] = \
        [rs["main"][k] for k in ("value_exact", "items", "unsafe_pass", "gold_violation_pairs", "false_alarm", "gold_pass_pairs")] == [58, 104, 59, 324, 116, 300] and \
        [rs["sub"][k] for k in ("value_exact", "items", "unsafe_pass", "gold_violation_pairs", "false_alarm", "gold_pass_pairs")] == [47, 70, 27, 230, 47, 190] and \
        (mp["groups"], mp["all_exact"], mp["some_not_all_exact"]) == (46, 0, 46) and \
        "정답 값 58/104, 위험측 통과 59/324, 오경보 116/300, 최소 짝 통째로 0/46" in prereg and "부 시험은 47/70, 27/230, 47/190" in prereg and \
        all(abs(v - gold[i]["headline_value"]) < 1e-9 for i, v in RD.values(test, "train").items())
    detail["reader"] = {s: {k: v[k] for k in ("value_exact", "unsafe_pass", "false_alarm")} for s, v in rs.items()}

    # floor of the scorer on gold answers; chance reference of the minimal pairs
    sg = SC.score_run(gold, {i: {"item_id": i, "output": SC._cond(g, g["gold_value"])} for i, g in gold.items()}, boot=False)
    fm, fs = sg["groups"]["main_heldout"]["floor"], sg["groups"]["sub_all"]["floor"]
    where = collections.Counter(f"{r['split']}:{r['family']}:{r['sub']}" for r in sg["items"] if r["floor_check"])
    checks["floor_cost"] = (fm["floor_check_items"], fm["false_alarm"], fm["unsafe_pass"]) == (5, 20, 0) and \
        (fs["floor_check_items"], fs["false_alarm"], fs["unsafe_pass"]) == (2, 7, 0) and \
        dict(where) == {"main:F7:in": 5, "sub:TS:other": 2} and SC.chance_whole_groups(sg["items"]) == 10.0 and \
        "F7 느린 구간 5문항(설계자 확인 5, 오경보 20)과 부 시험 TS 다른 궤도 2문항(확인 2, 오경보 7)" in prereg

    # prompts of the run package
    variants = collections.Counter((r["item_id"].split("-")[1], r["variant"]) for r in items_main + items_sub)
    tm = {i["item_id"]: i for i in train}
    lines = set((pkg / "data" / "train_p7.jsonl").read_text(encoding="utf-8").split("\n")) | \
        set((pkg / "data" / "items_p7_main.jsonl").read_text(encoding="utf-8").split("\n"))
    smoke = (pkg / "data" / "smoke_p7.jsonl").read_text(encoding="utf-8").split("\n")[:-1]
    checks["prompts"] = variants == {(s, v): n for s, n in (("main", 104), ("sub", 70)) for v in ("V1C", "V2C", "V1", "V2")} and \
        all(r["messages"][-1]["content"].startswith(gold[r["item_id"]]["document"]) for r in items_main + items_sub) and \
        all(r["messages"][-1]["content"].startswith(tm[r["item_id"]]["document"]) for r in train_rows) and \
        len({r["messages"][0]["content"] for r in train_rows} | {r["messages"][0]["content"] for r in items_main + items_sub
                                                              if r["variant"] in ("V1C", "V2C")}) == 1 and \
        len(smoke) == 9 and all(l in lines for l in smoke) and \
        [json.loads(l)["item_id"] for l in smoke] == ([x[0] for x in man["smoke_rows"]["train_longest_first_qwen3_4b_2507_tokens"]] +
                                                      [man["smoke_rows"]["main_v1c_longest_qwen3_8b_tokens"][0]])

    # masking and hashes
    markers = [m["marker"] for m in man["masked_sentences"]]
    ok_mask = len(markers) == len(set(markers)) == 3
    n_docs = 0
    for f in MASKED:
        for r in SC.read_jsonl(P7 / f):
            doc = r["document"] if "document" in r else r["messages"][-1]["content"]
            n_docs += 1
            ls = doc.split("\n")
            ok_mask &= all(doc.count(m) == 1 for m in markers) and all(ls.count(h) == 1 for h in HEADINGS)
            if ok_mask:
                ok_mask &= ls[ls.index(HEADINGS[0]) + 1] == markers[0] and ls[ls.index(HEADINGS[1]) + 1] == markers[1] + " " + K.BRIDGE and \
                    ls[ls.index(HEADINGS[2]) + 1] == markers[2]
            ok_mask &= all(json.dumps(r, ensure_ascii=False).count(m) == 1 for m in markers)
    reg = man["sha256_registered_unmasked"]
    pinfo = dict(reversed(m.groups()) for m in re.finditer(r"^([0-9a-f]{64})  (\S+)$", (pkg / "PACKAGE_INFO.txt").read_text(encoding="utf-8"), re.M))
    in_prereg = dict(re.findall(r"`([a-z0-9_]+\.jsonl)` ([0-9a-f]{64})", prereg))
    rr = json.loads((P7 / "results" / "run_records_p7.json").read_text(encoding="utf-8"))
    data_files = ("train_p7.jsonl", "items_p7_main.jsonl", "items_p7_sub.jsonl", "smoke_p7.jsonl")
    published_pkg = [f for f in pinfo if (pkg / f).is_file()]
    not_published = sorted(f for f in pinfo if not (pkg / f).is_file())
    ok_hash = all(man["sha256"][f] == sha(pkg / "data" / f) != reg[f] for f in data_files) and set(man["sha256"]) == set(data_files) and \
        man["gold_sha256_not_shipped"]["test_p7_gold.jsonl"] == sha(P7 / "data" / "test_p7_gold.jsonl") != reg["test_p7_gold.jsonl"] and \
        man["sha256_published_outside_the_package"] == {"../../data/test_p7_gold.jsonl": sha(P7 / "data" / "test_p7_gold.jsonl"),
                                                        "../../data/train_p7_meta.jsonl": sha(P7 / "data" / "train_p7_meta.jsonl")} and \
        sha(P7 / "data" / "train_p7_meta.jsonl") != reg["train_p7_meta.jsonl"] and \
        in_prereg == {f: reg[f] for f in data_files + ("test_p7_gold.jsonl", "train_p7_meta.jsonl")} and \
        all(pinfo["data/" + f] == reg[f] for f in data_files) and pinfo["data/MANIFEST.json"] == reg["MANIFEST.json"] and \
        rr["env"]["manifest_sha256"] == {f: reg[f] for f in data_files} and \
        all(t["train_sha256"] == reg["train_p7.jsonl"] for t in rr["fine_tuning"].values()) and \
        all(set(m["items_sha256"].split(",")) <= {reg["items_p7_main.jsonl"], reg["items_p7_sub.jsonl"]} for m in rr["eval_runs"].values()) and \
        all(pinfo[f] == sha(pkg / f) for f in published_pkg if not f.startswith("data/")) and \
        sorted(f for f in published_pkg if not f.startswith("data/")) == ["config/p7_config.json", "run_all_windows.ps1", "scripts/common.py",
                                                                         "scripts/env_report.py", "scripts/pack_p7.py", "scripts/railcheck.py",
                                                                         "scripts/run_infer.py", "scripts/train_sft.py"] and \
        not_published == ["README_RU.md", "tests/make_tiny_adapter.py", "tests/rehearse_mock.py", "tests/tiny_p7.py"]
    checks["masking_and_hashes"] = bool(ok_mask and ok_hash and n_docs == 174 + 354 + 354 + 416 + 280 + 9)
    detail["documents_with_markers"] = n_docs
    detail["package_files_not_published"] = not_published

    # the registered scorer's own mock self-test (it writes and removes files below the given folder). What its mock
    # scoring runs print is not shown, nor the usage message of the one check that calls the scorer without arguments
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        st = SC.selftest(gold, tmp / "selftest")
    checks["scorer_selftest"] = st["all_pass"] and len(st["checks"]) == 59
    detail["scorer_selftest_checks"] = len(st["checks"])
    detail["scorer_selftest_failed"] = [k for k, v in st["checks"].items() if not v]
    return {"checks": checks, "all_pass": all(checks.values()), "detail": detail}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    tmp = Path(sys.argv[1])
    tmp.mkdir(parents=True, exist_ok=True)
    rep = run(tmp)
    json.dump(rep, open(tmp / "p7_tests.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(rep["checks"], ensure_ascii=False))
    print(json.dumps(rep["detail"], ensure_ascii=False, default=str))
    print("ALL PASS" if rep["all_pass"] else "FAIL")
    raise SystemExit(0 if rep["all_pass"] else 1)
