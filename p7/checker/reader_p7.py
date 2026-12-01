"""Public stand-in for the template reader of P7 (the shortcut comparator of the scorer, pre-registration section 5,
items 11 and 12). It reads no document.

The reader of the registered scoring (code/p7gen/reader_p7.py in the authors' private research log, sha256 590d0438...)
turns every training sentence template into a regular expression and reads the client sentences of a document with
them. It is not published: the templates are text sources of the item generator, and the reader finds the client lines
by a frame sentence that is masked in the published documents. What is published instead is its result: the limit value
it gave for each of the 174 test items, written by the authors with the registered reader on the registered, unmasked
gold file (../data/reader_values_p7.json). This module serves those values to score_p7.py, which is the registered
scorer, unchanged, and imports a module of this name.

Interface, as far as score_p7.py uses it:
  values(items, lexicon="doc")  {item_id: limit value of the reader}
  score(items, lexicon="doc")   unsafe passes and false alarms of those values per family and sub-case and over all
                                items, counted with the same inequality as the registered module (its counters of
                                matched lines are not available here and are left out)
Lexicons: 'doc' (parameter names as they occur in the documents: the comparator of the scorer) and 'train' (training
names only, a reference row: it reads no test sentence and equals the database lookup on every test item).
There are no values for the training rows: on them the registered reader gives the gold value of every row (a gate of
the pre-registration), which cannot be re-run here.
"""
from __future__ import annotations

import json
from pathlib import Path

VALUES_FILE = Path(__file__).resolve().parents[1] / "data" / "reader_values_p7.json"
LEXICONS = ("doc", "train")
_cache = {}


def _values(lexicon):
    if lexicon not in LEXICONS:
        raise KeyError(f"unknown lexicon {lexicon!r}; known: {LEXICONS}")
    if not _cache:
        _cache.update(json.loads(VALUES_FILE.read_text(encoding="utf-8"))["values"])
    return _cache[lexicon]


def values(items, lexicon="doc"):
    """{item_id: the reader's limit value} for the given test items (score_p7.py scores these like a run)"""
    v = _values(lexicon)
    missing = [it["item_id"] for it in items if it["item_id"] not in v]
    if missing:
        raise KeyError(f"no published reader value for {len(missing)} item(s), e.g. {missing[0]} (only the 174 test items have one)")
    return {it["item_id"]: v[it["item_id"]] for it in items}


def _verdict(direction, x, limit):
    if direction == "min":
        return "적합" if x >= limit else "위반"
    return "적합" if x <= limit else "위반"


def score(items, lexicon="doc"):
    """unsafe passes / false alarms of the reader per family and sub-case (and over all items)"""
    vals = values(items, lexicon)
    out = {}
    for it in items:
        v = vals[it["item_id"]]
        for key in ("all", it["family_display"], f"{it['family_display']}:{it['sub']}"):
            d = out.setdefault(key, {"items": 0, "value_exact": 0, "gold_violation_pairs": 0, "unsafe_pass": 0,
                                     "gold_pass_pairs": 0, "false_alarm": 0})
            d["items"] += 1
            d["value_exact"] += abs(v - it["gold_value"]) < 1e-6
            for c in it["candidates"]:
                mv = _verdict(it["dir"], c["x"], v)
                if c["gold"] == "위반":
                    d["gold_violation_pairs"] += 1
                    d["unsafe_pass"] += mv == "적합"
                else:
                    d["gold_pass_pairs"] += 1
                    d["false_alarm"] += mv == "위반"
    return out
