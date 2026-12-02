"""Policy leakage analysis: tree segments × existing (parent) policy rules.

Each scored loan is run through the baseline policy with the rules engine to
find the rule that decided it (its *parent rule*). Cross-tabulating tree
segments against parent rules shows where high-risk customers are still
receiving standard processing – the "policy leakage".

Default rates use only loans whose cohort window is complete (target known);
the training split and the held-out split are always reported separately.
"""
from __future__ import annotations

import pandas as pd

from policy.rules_engine import Rule, evaluate, ordered
from utils.constants import STANDARD_TRACK
from utils.helpers import safe_div

SPLITS = ("train", "validation")


def group_stats(g: pd.DataFrame) -> dict:
    """Loans, observed loans, defaults, default rate and exposure for a group of scored loans."""
    y = g["target"]
    obs = int(y.notna().sum())
    d = int((y == 1).sum())
    return {"loans": int(len(g)), "observed_loans": obs, "defaults": d,
            "default_rate": safe_div(d, obs), "loan_amount": float(g["loan_amount"].sum()),
            "defaulted_amount": float(g.loc[y == 1, "loan_amount"].sum())}


def assign_parent_rules(scores: pd.DataFrame, rules: list[Rule]) -> pd.DataFrame:
    """scores + parent_rule / parent_treatment / parent_standard_track (engine output)."""
    dec = evaluate(scores, rules)
    out = scores.copy()
    out["parent_rule"] = dec["matched_rule"]
    out["parent_treatment"] = dec["treatment"]
    out["parent_standard_track"] = dec["standard_track"]
    return out


def parent_rule_stats(assigned: pd.DataFrame, rules: list[Rule]) -> list[dict]:
    n_train = int((assigned["split"] == "train").sum())
    rows = []
    for r in ordered(rules):
        g = assigned[assigned["parent_rule"] == r.rule_code]
        row = {"rule_code": r.rule_code, "execution_order": r.execution_order, "treatment": r.treatment,
               "standard_track": r.treatment in STANDARD_TRACK, "condition_text": r.text,
               "description": r.description, "all_loans": int(len(g))}
        for sp in SPLITS:
            row[sp] = group_stats(g[g["split"] == sp])
        row["train_share"] = safe_div(row["train"]["loans"], n_train)
        rows.append(row)
    return rows


def leakage_matrix(assigned: pd.DataFrame, rules: list[Rule], segments: list[dict]) -> list[dict]:
    """One row per (segment, parent rule) cell that contains at least one loan."""
    parent = {r["rule_code"]: r for r in parent_rule_stats(assigned, rules)}
    seg_text = {s["segment_id"]: s["path_text"] for s in segments}
    rows = []
    for (sid, code), g in assigned.groupby(["segment_id", "parent_rule"], dropna=True):
        p = parent[code]
        row = {"segment_id": int(sid), "segment_path": seg_text.get(int(sid)), "parent_rule": code,
               "parent_treatment": p["treatment"], "parent_standard_track": p["standard_track"],
               "all_loans": int(len(g))}
        for sp in SPLITS:
            st = group_stats(g[g["split"] == sp])
            pr = p[sp]["default_rate"]
            st["parent_rule_rate"] = pr
            st["lift_vs_parent"] = safe_div(st["default_rate"], pr) if st["default_rate"] is not None else None
            row[sp] = st
        lt = row["train"]["lift_vs_parent"]
        row["leakage_signal"] = bool(p["standard_track"] and lt is not None and lt > 1)
        rows.append(row)
    rows.sort(key=lambda r: (r["parent_rule"], r["segment_id"]))
    return rows


def segment_rule_pivot(matrix: list[dict], split: str = "train", value: str = "default_rate") -> dict:
    """Heat-map friendly pivot: {segments, rules, z[segment][rule]}."""
    segs = sorted({r["segment_id"] for r in matrix})
    rules = sorted({r["parent_rule"] for r in matrix})
    lookup = {(r["segment_id"], r["parent_rule"]): r[split][value] for r in matrix}
    return {"segments": segs, "rules": rules, "split": split, "value": value,
            "z": [[lookup.get((s, c)) for c in rules] for s in segs]}
