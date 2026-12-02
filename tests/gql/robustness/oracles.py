"""Result oracles: literal folding on against off, and ternary logic partitioning of WHERE.

Optimization oracle: the same query on a server that folds constants and on one that does not
(MDB_GQL_LITERAL_SIMPLIFICATION=0) must end the same way, the same rows as a multiset or an error
on both sides. Folding evaluates constant subexpressions while planning, so an error there becomes
a planning error (HTTP 500) even where the other side never evaluates it; that difference is
accepted only when one of the query's constant subexpressions fails on its own when it is
evaluated. A constant refused before evaluation (400) does not excuse it, and one that takes the
server down alone is a transport finding.

TLP: for a predicate p, the rows of MATCH ... RETURN ... are the multiset union of the rows with
WHERE p, WHERE NOT (p) and WHERE (p) IS NULL. A case where any of the four queries ends in an
error is skipped. A difference that disappears when WHERE p is written as WHERE NOT (NOT (p)),
which the rewriter never pushes into the pattern, comes from pushing p and is reported apart.

Everything here reads server answers, which are hostile input. An answer whose CSV did not parse
has rows None: it compares with nothing, so a comparison that needs its rows is skipped, never
taken for agreement. A caller that passes a Counter as `skipped` gets every skipped comparison
counted by reason ("not_comparable", and "error" for a TLP case), so a run that compared nothing
does not look clean.
"""
from __future__ import annotations

import math
import re
from collections import Counter

TRANSPORT = ("crash", "closed", "timeout")
ERRORS = ("error", "exec_error")

# Numbers as the server prints them: integers in decimal, floating point in the shortest form that
# reads back (1.5E0, 1E1), INF, -INF and NaN. float() alone would also read padded text, digit
# separators and non-ASCII digits, which are text here; [0-9] because \d matches those digits.
_INTEGER = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[+-]?(?:inf|infinity|nan)",
                    re.IGNORECASE)

# Rows left after exact matches that are paired one against all; above this, only in sorted order.
_MATCH_LIMIT = 500


def _cell(text: str) -> tuple[str, float, str]:
    """(kind, value for ordering, canonical text): equal values give equal tuples."""
    if _INTEGER.fullmatch(text):
        # Compared as text, not int(): int() refuses more than 4300 digits.
        digits = text.lstrip("+-").lstrip("0") or "0"
        canonical = "-" + digits if text.startswith("-") and digits != "0" else digits
        return ("i", float(canonical), canonical)
    if _FLOAT.fullmatch(text):
        value = float(text)
        if math.isnan(value):
            return ("n", 0.0, "NaN")  # NaN would break the ordering
        return ("f", value, repr(value))
    return ("t", 0.0, text)


def _cells_close(x: tuple, y: tuple) -> bool:
    if x[0] != y[0]:
        return False  # an integer and a float are different values, even when they read alike
    if x[0] == "f":
        return x[1] == y[1] or math.isclose(x[1], y[1], rel_tol=1e-9, abs_tol=1e-12)
    return x[2] == y[2]


def _rows_close(x: tuple, y: tuple) -> bool:
    return len(x) == len(y) and all(_cells_close(c, d) for c, d in zip(x, y))


def rows_equal(a: list[list[str]], b: list[list[str]]) -> bool:
    """Same multiset of rows, integers exactly and floating point within a relative 1e-9."""
    if len(a) != len(b):
        return False
    left = Counter(tuple(_cell(c) for c in row) for row in a)
    right = Counter(tuple(_cell(c) for c in row) for row in b)
    common = left & right
    rest_a = sorted((left - common).elements())
    rest_b = sorted((right - common).elements())
    # Sorting by value puts close floats side by side; a later column can still order two such
    # rows the other way, so a failed pairing is retried one against all while that is cheap.
    if all(_rows_close(x, y) for x, y in zip(rest_a, rest_b)):
        return True
    if len(rest_a) > _MATCH_LIMIT:
        return False
    unused = list(rest_b)
    for row in rest_a:
        for i, other in enumerate(unused):
            if _rows_close(row, other):
                del unused[i]
                break
        else:
            return False
    return True


def _finding(kind: str, **details) -> dict:
    return {"kind": kind, **details}


def _describe(o) -> dict:
    return {"kind": o.kind, "http_status": o.http_status, "q_end": o.q_end_status, "body": o.body[:500],
            "detail": o.detail[:500]}


def _skip(skipped: Counter | None, reason: str) -> None:
    if skipped is not None:
        skipped[reason] += 1


def _fails_when_evaluated(o) -> bool:
    return o.kind == "exec_error" or (o.kind == "error" and o.http_status == 500)


def compare_optimization(on, off, query, *, skipped: Counter | None = None) -> dict | None:
    a = on.query(query.text)
    b = off.query(query.text)
    if a.kind in TRANSPORT or b.kind in TRANSPORT:
        return _finding("transport", query=query.text, on=_describe(a), off=_describe(b))
    if a.kind == "result" and b.kind == "result":
        if a.rows is None or b.rows is None:
            # Only the same bytes agree; any other pair is not compared at all.
            if a.body != b.body:
                _skip(skipped, "not_comparable")
            return None
        if a.header == b.header and rows_equal(a.rows, b.rows):
            return None
        return _finding("result_difference", query=query.text, on=_describe(a), off=_describe(b))
    if a.kind in ERRORS and b.kind in ERRORS:
        return None
    parts = []
    if a.kind == "error" and a.http_status == 500:
        for part in query.constant_parts():
            alone = off.query(f"RETURN {part} AS v")
            if alone.kind in TRANSPORT:
                return _finding("transport", query=query.text, part=part, alone=_describe(alone))
            if _fails_when_evaluated(alone):
                return None
            parts.append({"part": part, "alone": f"{alone.kind}:{alone.http_status}"})
    return _finding("outcome_difference", query=query.text, on=_describe(a), off=_describe(b), parts=parts)


def _partition_holds(base: list[list[str]], parts: list[list[list[str]]]) -> bool:
    union = [row for rows in parts for row in rows]
    return Counter(map(tuple, base)) == Counter(map(tuple, union))


def check_tlp(server, case, *, skipped: Counter | None = None) -> dict | None:
    texts = case.queries()
    outcomes = [server.query(t) for t in texts]
    if any(o.kind in TRANSPORT for o in outcomes):
        return _finding("transport", queries=texts, outcomes=[_describe(o) for o in outcomes])
    if any(o.kind != "result" for o in outcomes):
        _skip(skipped, "error")
        return None
    if any(o.rows is None for o in outcomes):
        _skip(skipped, "not_comparable")
        return None
    base, *parts = (o.rows for o in outcomes)
    if _partition_holds(base, parts):
        return None
    unpushed_text = case.unpushed_query()
    unpushed = server.query(unpushed_text)
    if unpushed.kind in TRANSPORT:
        return _finding("transport", queries=texts, unpushed=unpushed_text, outcome=_describe(unpushed))
    unpushed_rows = unpushed.rows if unpushed.kind == "result" else None
    details = {"queries": texts, "unpushed": unpushed_text, "rows": [len(r) for r in (base, *parts)],
               "unpushed_rows": None if unpushed_rows is None else len(unpushed_rows)}
    if unpushed_rows is not None and _partition_holds(base, [unpushed_rows, *parts[1:]]):
        return _finding("tlp_push_difference", **details)
    return _finding("tlp_difference", **details)
