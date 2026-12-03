"""Swap matrix, quarter-wise and segment-wise comparisons, customer audit trail."""
from __future__ import annotations

import pandas as pd

from backtesting.metrics import compare_metrics, policy_metrics
from backtesting.simulator import scope_frame
from utils.constants import TREATMENTS


def swap_matrix(sub: pd.DataFrame, base: str, cand: str) -> dict:
    """Old treatment × new treatment with total / bad / good counts, plus the
    flagged swap-in / swap-out summary."""
    y = sub["target"] == 1
    cells = []
    for (bt, ct), g in sub.groupby([f"{base}__treatment", f"{cand}__treatment"]):
        gy = g["target"] == 1
        cells.append({"existing_treatment": bt, "new_treatment": ct, "loans": int(len(g)), "bad": int(gy.sum()),
                      "good": int((~gy).sum()), "loan_amount": float(g["loan_amount"].sum()),
                      "changed": bt != ct})
    fb, fc = sub[f"{base}__flagged"].astype(bool), sub[f"{cand}__flagged"].astype(bool)
    def blk(m):
        return {"loans": int(m.sum()), "bad": int((m & y).sum()), "good": int((m & ~y).sum()),
                "loan_amount": float(sub.loc[m, "loan_amount"].sum())}
    present = [t for t in TREATMENTS if t in set(sub[f"{base}__treatment"]) | set(sub[f"{cand}__treatment"])]
    return {"cells": cells, "treatments": present,
            "swap_in": blk(~fb & fc),        # newly sent for enhanced checks
            "swap_out": blk(fb & ~fc),       # no longer checked
            "unchanged_flagged": blk(fb & fc), "unchanged_standard": blk(~fb & ~fc)}


def quarter_comparison(dec: pd.DataFrame, base: str, cand: str, quarter_split: dict[str, str]) -> list[dict]:
    rows = []
    for q in sorted(quarter_split):
        sub = scope_frame(dec, f"quarter:{q}")
        if sub.empty:
            continue
        b, c = policy_metrics(sub, base), policy_metrics(sub, cand)
        rows.append({"quarter": q, "split": quarter_split[q], "existing": b, "new": c, "delta": compare_metrics(b, c)})
    return rows


def segment_comparison(sub: pd.DataFrame, base: str, cand: str) -> list[dict]:
    rows = []
    for sid, g in sub.groupby("segment_id"):
        b, c = policy_metrics(g, base), policy_metrics(g, cand)
        rows.append({"segment_id": int(sid), "loans": b["loans"], "bad_loans": b["bad_loans"],
                     "default_rate": b["bad_loans"] / b["loans"] if b["loans"] else None,
                     "existing": b, "new": c, "delta": compare_metrics(b, c)})
    return rows


def audit_trail(dec: pd.DataFrame, labels: list[str], changed_only: bool = True, limit: int | None = None) -> pd.DataFrame:
    """Customer-level decisions under each version with explanations and the actual outcome."""
    cols = ["loan_account_no", "disbursal_quarter", "split", "target", "loan_amount", "segment_id",
            "probability_of_default"]
    for lb in labels:
        cols += [f"{lb}__rule", f"{lb}__treatment", f"{lb}__explanation"]
    out = dec[[c for c in cols if c in dec.columns]]
    if changed_only and len(labels) > 1:
        base = labels[0]
        m = pd.Series(False, index=out.index)
        for lb in labels[1:]:
            m |= out[f"{lb}__rule"] != out[f"{base}__rule"]
        out = out[m]
    return out.head(limit) if limit else out
