"""Single condition evaluator shared by tree segmentation, policy analysis and
the rules engine – so the same rule always produces the same decision.

Condition format: {"field": str, "op": str, "value": scalar | list}
Supported ops: <, <=, >, >=, ==, !=, in, not_in.
Missing values never satisfy a condition (fail-closed: the loan falls through
to later / default rules).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OPS = ("<", "<=", ">", ">=", "==", "!=", "in", "not_in")


def validate_condition(c: dict) -> None:
    if not isinstance(c, dict) or {"field", "op", "value"} - set(c):
        raise ValueError(f"Malformed condition: {c}")
    if c["op"] not in OPS:
        raise ValueError(f"Unsupported operator '{c['op']}' in {c}")
    if c["op"] in ("in", "not_in") and not isinstance(c["value"], (list, tuple, set)):
        raise ValueError(f"Operator {c['op']} requires a list value: {c}")


def condition_mask(df: pd.DataFrame, c: dict) -> pd.Series:
    validate_condition(c)
    if c["field"] not in df.columns:
        raise KeyError(f"Field '{c['field']}' not present in input data")
    s = df[c["field"]]
    op, v = c["op"], c["value"]
    present = s.notna()
    if op in ("in", "not_in"):
        m = s.astype("string").isin([str(x) for x in v])
        m = m if op == "in" else ~m
    else:
        num = pd.to_numeric(s, errors="coerce") if not isinstance(v, str) else s
        m = {"<": num < v, "<=": num <= v, ">": num > v, ">=": num >= v, "==": num == v, "!=": num != v}[op]
    return (m.fillna(False).astype(bool)) & present


def conditions_mask(df: pd.DataFrame, conds: list[dict]) -> pd.Series:
    m = pd.Series(True, index=df.index)
    for c in conds:
        m &= condition_mask(df, c)
    return m


def evaluate_row(row: dict, conds: list[dict]) -> bool:
    return bool(conditions_mask(pd.DataFrame([row]), conds).iloc[0])


def merge_conditions(conds: list[dict]) -> tuple[list[dict], bool]:
    """Combine a conjunction of conditions into the tightest equivalent form.

    Numeric bounds keep the tightest lower/upper bound per field; `in` lists are
    intersected (order of the first list kept) and `not_in` values removed.
    Returns (merged_conditions, satisfiable). satisfiable=False means the
    conjunction can never be true (e.g. score >= 700 AND score < 650)."""
    order: list[str] = []
    lower: dict[str, tuple[str, float]] = {}
    upper: dict[str, tuple[str, float]] = {}
    ins: dict[str, list] = {}
    nots: dict[str, set] = {}
    eqs: dict[str, list[dict]] = {}
    for c in conds:
        validate_condition(c)
        f, op, v = c["field"], c["op"], c["value"]
        if f not in order:
            order.append(f)
        if op in (">", ">="):
            cur = lower.get(f)
            if cur is None or v > cur[1] or (v == cur[1] and op == ">"):
                lower[f] = (op, v)
        elif op in ("<", "<="):
            cur = upper.get(f)
            if cur is None or v < cur[1] or (v == cur[1] and op == "<"):
                upper[f] = (op, v)
        elif op == "in":
            ins[f] = [x for x in ins[f] if x in set(v)] if f in ins else list(v)
        elif op == "not_in":
            nots.setdefault(f, set()).update(v)
        else:
            eqs.setdefault(f, []).append(c)
    out: list[dict] = []
    ok = True
    for f in order:
        lo, hi = lower.get(f), upper.get(f)
        if lo and hi and (lo[1] > hi[1] or (lo[1] == hi[1] and (lo[0] == ">" or hi[0] == "<"))):
            ok = False
        if lo:
            out.append({"field": f, "op": lo[0], "value": lo[1]})
        if hi:
            out.append({"field": f, "op": hi[0], "value": hi[1]})
        if f in ins:
            vals = [x for x in ins[f] if x not in nots.get(f, set())]
            ok &= bool(vals)
            out.append({"field": f, "op": "in", "value": vals})
        elif f in nots:
            out.append({"field": f, "op": "not_in", "value": sorted(nots[f], key=str)})
        out.extend(eqs.get(f, []))
    return out, ok
