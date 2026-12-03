"""Policy replay: run scored historical loans through several policy versions
with the production rules engine and lay the decisions side by side.

Output frame (one row per loan) contains the loan's outcome columns plus, for
each version label L:
    L__rule, L__treatment, L__flagged (True = sent for enhanced checks /
    full underwriting, i.e. not on the standard track), L__explanation
"""
from __future__ import annotations

import pandas as pd

from policy.rules_engine import Rule, evaluate

BASE_COLUMNS = ["loan_account_no", "disbursal_quarter", "split", "target", "loan_amount", "segment_id",
                "probability_of_default", "credit_score", "income_band", "enquiries_6m"]

SCOPES = {
    "holdout": ("validation",),                 # primary evidence – never seen by the tree
    "train": ("train",),                        # in-sample, reference only
    "all_mature": ("train", "validation"),
}


def replay(scores: pd.DataFrame, versions: dict[str, tuple[str, list[Rule]]]) -> pd.DataFrame:
    """versions: {label: (version_number, rules)} e.g. {"baseline": ("v1.0", [...]), "proposed": ("v2.0", [...])}"""
    out = scores[[c for c in BASE_COLUMNS if c in scores.columns]].copy()
    for label, (_, rules) in versions.items():
        d = evaluate(scores, rules)
        out[f"{label}__rule"] = d["matched_rule"]
        out[f"{label}__treatment"] = d["treatment"]
        out[f"{label}__flagged"] = ~d["standard_track"]
        out[f"{label}__explanation"] = d["explanation"]
    out.attrs["versions"] = {k: v[0] for k, v in versions.items()}
    return out


def scope_frame(dec: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Loans in a scope with a known outcome (immature loans are never counted as good)."""
    if scope.startswith("quarter:"):
        q = scope.split(":", 1)[1]
        sub = dec[(dec["disbursal_quarter"] == q) & dec["split"].isin(SCOPES["all_mature"])]
    else:
        sub = dec[dec["split"].isin(SCOPES[scope])]
    return sub[sub["target"].notna()]


def decisions_long(dec: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """Long format for persistence (policy_decisions table)."""
    versions = dec.attrs.get("versions", {})
    frames = []
    for lb in labels:
        frames.append(pd.DataFrame({
            "version_number": versions.get(lb, lb), "loan_account_no": dec["loan_account_no"].astype(str),
            "matched_rule": dec[f"{lb}__rule"], "treatment": dec[f"{lb}__treatment"],
            "risk_segment": dec["segment_id"].astype("Int64") if "segment_id" in dec else None,
            "probability_of_default": dec.get("probability_of_default"),
            "explanation": dec[f"{lb}__explanation"]}))
    return pd.concat(frames, ignore_index=True)
