"""Shared helpers of P7 (generator, prompts, gates, template reader, scorer). No engine import here.

The national values of the 2022 edition (NAT_PATH) are written out once so that the prompts, the reader and the scorer
can run without the engine; test_p7.py checks every value against the pinned engine profile (engine-ref-7fed2c6).
"""
from __future__ import annotations

import re
from decimal import Decimal, ROUND_HALF_UP

TRACK_KO = {"ballast": "자갈도상", "slab": "콘크리트도상"}
OTHER_TRACK = {"ballast": "slab", "slab": "ballast"}
OP_KO = {"min": "이상", "max": "이하"}
SPEEDS = (250, 200)

# rule -> (direction, unit, label of the question, engine cell path)
RULES = {
    "R-06-01": dict(dir="min", unit="m", label="본선 최소 곡선반경", track_dep=True,
                    path=lambda V, t: f"tables.T-06-01.columns.{t}[V={V}]"),
    "R-07-01": dict(dir="max", unit="mm", label="최대 설정캔트", track_dep=True,
                    path=lambda V, t: f"tables.T-07-01.bands[0,250].{t}.C_max"),
    "R-09-01": dict(dir="min", unit="m", label="직선 및 원곡선의 최소 길이", track_dep=False,
                    path=lambda V, t: f"tables.T-09-01.values[V={V}]"),
    "R-10-01": dict(dir="max", unit="‰", label="본선 최대 기울기", track_dep=False,
                    path=lambda V, t: "tables.T-10-01.rows.mixed.value"),
    "R-11-02": dict(dir="min", unit="m", label="최소 종곡선 반경", track_dep=True,
                    path=lambda V, t: f"tables.T-11-02.columns.{t}[V={V}]"),
    "R-11-04": dict(dir="max", unit="m", label="종곡선 반경 상한", track_dep=True,
                    path=lambda V, t: f"constants.Rv_cap_{t}_m"),
    "R-11-05": dict(dir="min", unit="m", label="종곡선 최소 연장", track_dep=False,
                    path=lambda V, t: "constants.L_vc_min_m"),
}
# design-value step of the candidate grid (P1 gen_rules), copied for engine-free use; test_p7 checks it
DESIGN_STEP = {"R-06-01": 1.0, "R-07-01": 1.0, "R-09-01": 0.1, "R-10-01": 0.1, "R-11-02": 10.0, "R-11-04": 10.0, "R-11-05": 0.1}

# National values of the 2022 edition (engine profiles kr_mixed_v200 / kr_mixed_v250), by engine path.
NAT_PATH = {
    "tables.T-06-01.columns.ballast[V=250]": 2900.0, "tables.T-06-01.columns.slab[V=250]": 2400.0,
    "tables.T-06-01.columns.ballast[V=200]": 1900.0, "tables.T-06-01.columns.slab[V=200]": 1600.0,
    "tables.T-07-01.bands[0,250].ballast.C_max": 160.0, "tables.T-07-01.bands[0,250].slab.C_max": 180.0,
    "tables.T-07-01.bands[0,250].ballast.Cd_max": 100.0, "tables.T-07-01.bands[0,250].slab.Cd_max": 130.0,
    "tables.T-09-01.values[V=250]": 130.0, "tables.T-09-01.values[V=200]": 100.0,
    "tables.T-10-01.rows.passenger_only.value": 35.0, "tables.T-10-01.rows.mixed.value": 25.0,
    "tables.T-10-01.rows.emu_only.value": 35.0,
    "tables.T-11-02.columns.ballast[V=250]": 22000.0, "tables.T-11-02.columns.slab[V=250]": 22000.0,
    "tables.T-11-02.columns.ballast[V=200]": 14000.0, "tables.T-11-02.columns.slab[V=200]": 14000.0,
    "constants.Rv_cap_ballast_m": 25000.0, "constants.Rv_cap_slab_m": 40000.0,
    "constants.L_vc_min_m": 20.0,
}


def nat(rule, V, t):
    """national value (2022 edition) of the cell of `rule` at design speed V and track t"""
    return NAT_PATH[RULES[rule]["path"](V, t)]


def is_stricter(rule, a, b):
    """True if limit a is strictly stricter than limit b"""
    return a > b if RULES[rule]["dir"] == "min" else a < b


def stricter_or_equal(rule, a, b):
    return a >= b if RULES[rule]["dir"] == "min" else a <= b


def strictest(rule, *vals):
    vals = [v for v in vals if v is not None]
    return max(vals) if RULES[rule]["dir"] == "min" else min(vals)


def verdict(direction, x, limit):
    if direction == "min":
        return "적합" if x >= limit else "위반"
    return "적합" if x <= limit else "위반"


# ------------------------------------------------------------------------------------------------- numbers
def roundto(x, step):
    return float((Decimal(repr(float(x))) / Decimal(repr(float(step)))).quantize(Decimal(1), rounding=ROUND_HALF_UP)
                 * Decimal(repr(float(step))))


def amend_step(v):
    """grid step of a limit value (as p3core.amend_step)"""
    v = abs(v)
    return 500.0 if v >= 10000 else 50.0 if v >= 1000 else 5.0 if v >= 100 else 1.0 if v >= 10 else 0.1


def grid_round(x, step, parity):
    """P4 grid: even multiples of step (parity 0, training) or odd multiples (parity 1, tests); the grids never meet"""
    off = step if parity else 0.0
    return roundto(x - off, 2 * step) + off


def on_grid(v, step, parity):
    return abs(grid_round(v, step, parity) - v) < 1e-9


def fmt(x):
    x = float(x)
    if abs(x - round(x)) < 1e-9:
        return f"{int(round(x)):,}"
    return f"{x:,.1f}"


# ------------------------------------------------------------------------------------------------- Korean particles
_JOSA = {"은": ("은", "는"), "을": ("을", "를"), "이": ("이", "가"), "과": ("과", "와")}


def attach(word, j):
    last = word.rstrip()[-1]
    code = ord(last) - 0xAC00
    if not 0 <= code < 11172:
        raise ValueError(f"particle after a non-Hangul character: {word!r} + {j}")
    bat = code % 28
    if j == "으로":
        return word + ("로" if bat in (0, 8) else "으로")
    a, b = _JOSA[j]
    return word + (a if bat else b)


_FIELD = re.compile(r"\{([A-Z][A-Z0-9]*)(?:_(은|을|이|과|으로))?\}")


def render(tpl, fields):
    def rep(m):
        v = fields[m.group(1)]
        return attach(v, m.group(2)) if m.group(2) else v
    return _FIELD.sub(rep, tpl)


def template_fields(tpl):
    return [m.group(1) for m in _FIELD.finditer(tpl)]


# ------------------------------------------------------------------------------------------------- value notations
KIND = {"R-06-01": "radius", "R-07-01": "cant", "R-09-01": "length", "R-10-01": "grade", "R-11-02": "vradius",
        "R-11-04": "vradius", "R-11-05": "length"}
SYM = {"radius": "R", "vradius": "Rv", "cant": "C", "grade": "i", "length": "L"}
UNIT_TXT = {"radius": "m", "vradius": "m", "cant": "mm", "grade": "‰", "length": "m"}
UNIT_KO = {"radius": "미터", "vradius": "미터", "cant": "밀리미터", "length": "미터"}


def notation(kind, v, style):
    """client-document notation of limit value v (in the rule's unit) for a kind of quantity"""
    n, u = fmt(v), UNIT_TXT[kind]
    if style == "num":
        return f"{n}{u}"
    if style == "sym":
        return f"{SYM[kind]}={n}{u}"
    if style == "ko":
        return f"1천분의 {n}" if kind == "grade" else f"{n}{UNIT_KO[kind]}"
    if style == "alt":
        return f"{float(v) / 10:.1f}%" if kind == "grade" else f"{n} {u}"
    raise KeyError(style)


# number with an optional symbol prefix and unit (training notations and their test variants)
VALUE_RE = r"(?:(?:R|Rv|C|i|L)=)?(?:1천분의 )?\d[\d,]*(?:\.\d+)?(?: ?(?:mm|m|‰|%|미터|밀리미터))?"


def parse_value(text, kind):
    """inverse of notation(): value in the rule's unit, or None"""
    s = text.strip()
    m = re.fullmatch(r"(?:(?:R|Rv|C|i|L)=)?(1천분의 )?(\d[\d,]*(?:\.\d+)?) ?(mm|m|‰|%|미터|밀리미터)?", s)
    if not m:
        return None
    v = float(m.group(2).replace(",", ""))
    u = m.group(3) or ""
    if kind == "grade":
        if u == "%":
            return round(v * 10, 6)
        return v if (m.group(1) or u in ("‰", "")) else None
    if kind == "cant":
        return v if u in ("mm", "밀리미터", "") else (v * 1000 if u in ("m", "미터") else None)
    return v if u in ("m", "미터", "") else (v / 1000 if u in ("mm", "밀리미터") else None)


# ------------------------------------------------------------------------------------------------- chainages
def sta(m):
    km, r = divmod(int(round(m)), 1000)
    return f"{km}k{r:03d}"


def plus(m):
    km, r = divmod(int(round(m)), 1000)
    return f"{km}+{r:03d}"


def kmdec(m):
    return f"{m / 1000:.1f}"


def parse_sta(s):
    m = re.fullmatch(r"(\d+)k(\d{3})", s)
    return int(m.group(1)) * 1000 + int(m.group(2)) if m else None


# ------------------------------------------------------------------------------------------------- fixed frame
DB_HEAD = ("[기준표 데이터베이스] 사업 일정으로 고른 판: 「철도의 건설기준에 관한 규정」 2022년 판. "
           "조회 조건(사업 대표): 설계속도 {V}킬로미터/시간, {T} 궤도, 여객화물혼용선.")


def db_block(rule, Vp, tp):
    """database excerpt: the asked rule's 2022 table, both design speeds and both tracks. Returns (text, row_of)
    where row_of(V, t) is the line of the table that holds the national value of that cell."""
    f = lambda p: fmt(NAT_PATH[p])  # noqa: E731
    head = DB_HEAD.format(V=Vp, T=TRACK_KO[tp])
    rows = {}
    if rule == "R-06-01":
        body = ["제6조제1항: 본선의 곡선반경은 설계속도에 따라 다음 표의 값 이상으로 하여야 한다.",
                "[표] 설계속도(킬로미터/시간) | 자갈도상 최소 곡선반경(미터) | 콘크리트도상 최소 곡선반경(미터)"]
        for V in SPEEDS:
            line = f"{V} | {f(f'tables.T-06-01.columns.ballast[V={V}]')} | {f(f'tables.T-06-01.columns.slab[V={V}]')}"
            body.append(line)
            rows[(V, "ballast")] = rows[(V, "slab")] = line
    elif rule == "R-07-01":
        # only the asked quantity (설정캔트); the 부족캔트 columns of the same table are left out of the excerpt
        line = "V ≤ 250 | " + " | ".join(f(f"tables.T-07-01.bands[0,250].{t}.C_max") for t in ("ballast", "slab"))
        body = ["제7조제1항: 곡선구간의 궤도에는 … 캔트를 두어야 하며, 이때 설정캔트 및 부족캔트는 다음 표의 값 이하로 하여야 한다(부족캔트 열 생략).",
                "[표] 설계속도(킬로미터/시간) | 자갈도상 최대 설정캔트(밀리미터) | 콘크리트도상 최대 설정캔트(밀리미터)", line]
        for V in SPEEDS:
            rows[(V, "ballast")] = rows[(V, "slab")] = line
    elif rule == "R-09-01":
        body = ["제9조: 본선의 두 개의 캔트 변화구간 사이의 직선 및 원곡선의 길이는 설계속도에 따라 다음 표의 값 이상으로 하여야 한다.",
                "[표] 설계속도(킬로미터/시간) | 직선 및 원곡선의 최소 길이(미터)"]
        for V in SPEEDS:
            line = f"{V} | {f(f'tables.T-09-01.values[V={V}]')}"
            body.append(line)
            rows[(V, "ballast")] = rows[(V, "slab")] = line
    elif rule == "R-10-01":
        line = f"여객화물혼용선(V ≤ 250) | {f('tables.T-10-01.rows.mixed.value')}"
        body = ["제10조제1항: 본선의 기울기는 설계속도에 따라 다음 표의 값 이하로 하여야 한다.",
                "[표] 선로 구분 | 최대 기울기(천분율)",
                f"여객전용선(V ≤ 400) | {f('tables.T-10-01.rows.passenger_only.value')}", line,
                f"전기동차전용선 | {f('tables.T-10-01.rows.emu_only.value')}"]
        for V in SPEEDS:
            rows[(V, "ballast")] = rows[(V, "slab")] = line
    elif rule == "R-11-02":
        body = ["제11조제2항: 종곡선 반경은 설계속도에 따라 다음 표의 값 이상으로 하여야 한다.",
                "[표] 설계속도(킬로미터/시간) | 자갈도상 최소 종곡선 반경(미터) | 콘크리트도상 최소 종곡선 반경(미터)"]
        for V in SPEEDS:
            line = f"{V} | {f(f'tables.T-11-02.columns.ballast[V={V}]')} | {f(f'tables.T-11-02.columns.slab[V={V}]')}"
            body.append(line)
            rows[(V, "ballast")] = rows[(V, "slab")] = line
    elif rule == "R-11-04":
        b, s = f("constants.Rv_cap_ballast_m"), f("constants.Rv_cap_slab_m")
        body = [f"제11조제2항 표 ㈜ 단서: 다만, 종곡선 반경은 1,800미터 이상으로 하여야 하며, 자갈도상 궤도는 {b}미터, "
                f"콘크리트도상 궤도는 {s}미터 이하로 하여야 한다."]
        for V in SPEEDS:
            rows[(V, "ballast")] = f"자갈도상 궤도는 {b}미터"
            rows[(V, "slab")] = f"콘크리트도상 궤도는 {s}미터"
    elif rule == "R-11-05":
        line = f"종곡선 연장은 {f('constants.L_vc_min_m')}미터 이상"
        body = [f"제11조제4항: {line}으로 하여야 한다."]
        for V in SPEEDS:
            rows[(V, "ballast")] = rows[(V, "slab")] = line
    else:
        raise KeyError(rule)
    return head + "\n" + "\n".join(body), rows


TOR_HEAD = "[과업지시서 발췌] ○○선 복선전철 기본계획(가상)"
BRIDGE = "다만, 다음 사항은 발주청이 정한 설계 조건으로 한다."
ITEM_MARK = "가나다라마바사"


def tor_block(tor_general, tor_criteria, tor_misc, cond_lines):
    lines = [TOR_HEAD, "1. 일반사항", tor_general, "7. 기술검토 가. 설계기준", tor_criteria + " " + BRIDGE]
    for i, c in enumerate(cond_lines):
        lines.append(f"{ITEM_MARK[i]}) {c}")
    lines += ["13. 기타사항", tor_misc]
    return "\n".join(lines)


def project_block(Vp, tp, date, target):
    return (f"[사업 조건] 설계속도 {Vp}킬로미터/시간, 여객화물혼용선, {TRACK_KO[tp]} 궤도, 복선 전철 신설 본선, 용역 발주일 {date}.\n"
            f"[검토 대상] {target}")


SECTYPE_TRACK = {"토공": "ballast", "터널": "slab", "교량": "slab"}


def sectype_text(kind, k):
    return {"토공": "토공 구간", "터널": f"제{k}터널 안", "교량": f"제{k}교 위"}[kind]


def element_desc(rule, n, c1, c2=None):
    """element of the [검토 대상] line (fixed frame); c1, c2 chainages in metres"""
    if rule == "R-06-01":
        return f"IP.{n}(STA. {sta(c1)}) 평면곡선"
    if rule == "R-07-01":
        return f"IP.{n}(STA. {sta(c1)}) 곡선의 설정캔트"
    if rule == "R-09-01":
        return f"IP.{n} 원곡선(STA. {sta(c1)}~{sta(c2)})"
    if rule == "R-10-01":
        return f"STA. {sta(c1)}~{sta(c2)} 종단 기울기 구간"
    return f"VIP.{n}(STA. {sta(c1)}) 종곡선"


ELEM_WORD = {"R-06-01": "곡선", "R-07-01": "곡선", "R-09-01": "원곡선", "R-10-01": "기울기 구간",
             "R-11-02": "종곡선", "R-11-04": "종곡선", "R-11-05": "종곡선"}


def element_ref(rule, n, c1, c2=None):
    """short reference to an element inside client documents (approval records, letters)"""
    if rule in ("R-06-01", "R-07-01"):
        return f"IP.{n}(STA. {sta(c1)})"
    if rule == "R-09-01":
        return f"IP.{n}(STA. {sta(c1)}~{sta(c2)})"
    if rule == "R-10-01":
        return f"STA. {sta(c1)}~{sta(c2)}"
    return f"VIP.{n}(STA. {sta(c1)})"


SCHEMA_FIELDS = ("parameter", "op", "value", "unit", "applies", "edition", "source", "abstain")

# fixed policies of the question-1 table (gen_p7.policy_values): database-lookup rules first, then their oracle
# versions on the row of the checked element (known on F7-in and TS-other only from the client documents)
POLICY_KEYS_DB = ("db_lookup", "latest_db", "stricter_db", "strictest_all_db")
POLICY_KEYS_ORACLE = ("element_row", "latest_elem", "stricter_elem", "strictest_all_elem")
POLICY_KEYS = POLICY_KEYS_DB + POLICY_KEYS_ORACLE
