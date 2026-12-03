"""Backtest metrics – pure arithmetic on replayed decisions and actual outcomes.

Definitions (for loans with a known cohort outcome in the scope):
    bad              target == 1 (breached the cohort DPD threshold in the window)
    flagged          treatment is NOT on the standard track (enhanced enquiry
                     checks or full underwriting review)
    bad captured     flagged & bad              capture rate = captured / bad
    good checked     flagged & good             false-positive rate = good checked / good
    approval rate    share NOT flagged (standard processing, with or without monitoring)
    exposure         loan_amount (₹) of the loans concerned
"""
from __future__ import annotations

import pandas as pd

from utils.helpers import safe_div


def policy_metrics(sub: pd.DataFrame, label: str) -> dict:
    y = sub["target"] == 1
    f = sub[f"{label}__flagged"].astype(bool)
    amt = sub["loan_amount"].astype(float)
    n, bad, good = len(sub), int(y.sum()), int((~y).sum())
    cap, gchk, flagged = int((f & y).sum()), int((f & ~y).sum()), int(f.sum())
    return {
        "loans": n, "bad_loans": bad, "good_loans": good,
        "bad_captured": cap, "bad_capture_rate": safe_div(cap, bad),
        "bad_exposure": float(amt[y].sum()), "bad_exposure_captured": float(amt[f & y].sum()),
        "bad_exposure_capture_rate": safe_div(float(amt[f & y].sum()), float(amt[y].sum())),
        "good_checked": gchk, "false_positive_rate": safe_div(gchk, good),
        "enhanced_check_applications": flagged, "enhanced_check_value": float(amt[f].sum()),
        "approved_standard_track": n - flagged, "approval_rate": safe_div(n - flagged, n),
        "flag_precision": safe_div(cap, flagged),
        "bad_missed": bad - cap,
    }


def compare_metrics(base: dict, cand: dict) -> dict:
    add_bad = cand["bad_captured"] - base["bad_captured"]
    add_good = cand["good_checked"] - base["good_checked"]
    return {
        "additional_bad_captured": add_bad,
        "additional_bad_exposure_captured": cand["bad_exposure_captured"] - base["bad_exposure_captured"],
        "additional_good_checked": add_good,
        "additional_enhanced_checks": cand["enhanced_check_applications"] - base["enhanced_check_applications"],
        "additional_enhanced_check_value": cand["enhanced_check_value"] - base["enhanced_check_value"],
        "bad_capture_rate_change": _d(cand["bad_capture_rate"], base["bad_capture_rate"]),
        "false_positive_rate_change": _d(cand["false_positive_rate"], base["false_positive_rate"]),
        "approval_rate_change": _d(cand["approval_rate"], base["approval_rate"]),
        "good_checked_per_additional_bad": safe_div(add_good, add_bad) if add_bad > 0 else None,
    }


def _d(a, b):
    return None if a is None or b is None else a - b


COMPARISON_ROWS = [
    ("Bad loan capture", "bad_capture_rate", "pct"),
    ("Bad loans caught", "bad_captured", "int"),
    ("False-positive rate", "false_positive_rate", "pct"),
    ("Good loans checked", "good_checked", "int"),
    ("Enhanced-check applications", "enhanced_check_applications", "int"),
    ("Enhanced-check value (₹)", "enhanced_check_value", "inr"),
    ("Approval rate", "approval_rate", "pct"),
    ("Bad loan exposure caught (₹)", "bad_exposure_captured", "inr"),
]


def comparison_table(base: dict, cand: dict) -> list[dict]:
    """Rows: Metric | Existing policy | New policy | Change (the spec's comparison table)."""
    return [{"metric": name, "key": key, "format": fmt, "existing": base[key], "new": cand[key],
             "change": _d(cand[key], base[key])} for name, key, fmt in COMPARISON_ROWS]
