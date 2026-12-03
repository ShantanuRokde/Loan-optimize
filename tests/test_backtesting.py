"""Day 5 tests: backtest metric arithmetic, swap matrix, scopes, engine/analysis reconciliation."""
from __future__ import annotations

import pandas as pd
import pytest

from backtesting.metrics import compare_metrics, comparison_table, policy_metrics
from backtesting.simulator import replay, scope_frame
from backtesting.swap_matrix import audit_trail, quarter_comparison, segment_comparison, swap_matrix
from backtesting.validation import reconcile
from policy.rules_engine import Rule, baseline_rules, insert_above
from utils.constants import TREATMENT_ENHANCED
from utils.helpers import stable_hash


def book() -> pd.DataFrame:
    """10 held-out + 4 train + 2 immature loans with hand-checkable outcomes."""
    rows = [
        # id, split, q, target, amount, score, band, enq
        ("A1", "validation", "2025Q2", 1, 100, 780, "<5L", 8),     # R1 -> R1a (caught by new rule)
        ("A2", "validation", "2025Q2", 0, 200, 790, "<5L", 7),     # R1 -> R1a (good checked)
        ("A3", "validation", "2025Q2", 0, 300, 800, "25L+", 1),    # R1
        ("A4", "validation", "2025Q2", 1, 400, 700, "25L+", 0),    # R2 (bad missed by both)
        ("A5", "validation", "2025Q2", 0, 500, 700, "<5L", 2),     # R3
        ("A6", "validation", "2025Q2", 1, 600, 600, "<5L", 9),     # R4 (caught by both)
        ("A7", "validation", "2025Q2", 0, 700, 610, "5L-10L", 1),  # R4 (good checked by both)
        ("A8", "validation", "2025Q2", 0, 800, 760, "10L-25L", 6), # R1 -> R1a (good checked)
        ("A9", "validation", "2025Q2", 1, 900, 755, "5L-10L", 6),  # R1 -> R1a (caught)
        ("A10", "validation", "2025Q2", 0, 1000, 690, "10L-25L", 3),  # R2
        ("T1", "train", "2025Q1", 1, 100, 770, "<5L", 9),
        ("T2", "train", "2025Q1", 0, 100, 640, "<5L", 0),
        ("T3", "train", "2025Q1", 0, 100, 700, "25L+", 0),
        ("T4", "train", "2025Q1", 1, 100, 720, "<5L", 1),
        ("U1", "unobserved", "2026Q1", None, 100, 780, "<5L", 9),
        ("U2", "partial_quarter", "2025Q3", None, 100, 600, "<5L", 0),
    ]
    df = pd.DataFrame(rows, columns=["loan_account_no", "split", "disbursal_quarter", "target", "loan_amount",
                                     "credit_score", "income_band", "enquiries_6m"])
    df["target"] = df["target"].astype(float)
    df["segment_id"] = [1, 1, 2, 2, 2, 3, 3, 1, 1, 2, 1, 3, 2, 2, 1, 3]
    df["probability_of_default"] = 0.1
    return df


R1A = Rule("R1a", 0, [{"field": "credit_score", "op": ">=", "value": 750},
                      {"field": "enquiries_6m", "op": ">=", "value": 6}], TREATMENT_ENHANCED, parent_rule="R1")


def versions():
    return {"v1.0": ("v1.0", baseline_rules()), "v2.0": ("v2.0", insert_above(baseline_rules(), R1A, "R1"))}


def test_metric_arithmetic_holdout():
    dec = replay(book(), versions())
    hold = scope_frame(dec, "holdout")
    assert len(hold) == 10
    b, c = policy_metrics(hold, "v1.0"), policy_metrics(hold, "v2.0")
    # baseline: only R4 (A6, A7) flagged
    assert (b["bad_loans"], b["good_loans"], b["bad_captured"], b["good_checked"]) == (4, 6, 1, 1)
    assert b["bad_capture_rate"] == pytest.approx(0.25) and b["false_positive_rate"] == pytest.approx(1 / 6)
    assert b["approval_rate"] == pytest.approx(0.8) and b["enhanced_check_value"] == 1300
    assert b["bad_exposure"] == 100 + 400 + 600 + 900 and b["bad_exposure_captured"] == 600
    # new: + A1, A9 (bad), A2, A8 (good)
    assert (c["bad_captured"], c["good_checked"], c["enhanced_check_applications"]) == (3, 3, 6)
    assert c["approval_rate"] == pytest.approx(0.4) and c["bad_exposure_captured"] == 1600
    d = compare_metrics(b, c)
    assert d["additional_bad_captured"] == 2 and d["additional_good_checked"] == 2
    assert d["good_checked_per_additional_bad"] == pytest.approx(1.0)
    assert d["approval_rate_change"] == pytest.approx(-0.4)
    tbl = {r["key"]: r for r in comparison_table(b, c)}
    assert tbl["bad_captured"]["change"] == 2 and tbl["approval_rate"]["existing"] == pytest.approx(0.8)


def test_scopes_exclude_immature_loans():
    dec = replay(book(), versions())
    assert set(scope_frame(dec, "all_mature")["split"]) == {"train", "validation"}
    assert len(scope_frame(dec, "all_mature")) == 14
    assert scope_frame(dec, "holdout")["target"].notna().all()
    assert len(scope_frame(dec, "quarter:2025Q1")) == 4
    assert scope_frame(dec, "quarter:2026Q1").empty       # unobserved quarter never counted


def test_no_additional_bad_gives_no_ratio():
    dec = replay(book(), versions())
    tr = scope_frame(dec, "train")
    b, c = policy_metrics(tr, "v1.0"), policy_metrics(tr, "v2.0")
    d = compare_metrics(b, b)
    assert d["additional_bad_captured"] == 0 and d["good_checked_per_additional_bad"] is None
    assert compare_metrics(b, c)["additional_bad_captured"] == 1      # T1 caught by R1a


def test_swap_matrix_and_segments():
    dec = replay(book(), versions())
    hold = scope_frame(dec, "holdout")
    sm = swap_matrix(hold, "v1.0", "v2.0")
    assert sm["swap_in"] == {"loans": 4, "bad": 2, "good": 2, "loan_amount": 100 + 200 + 800 + 900}
    assert sm["swap_out"]["loans"] == 0 and sm["unchanged_flagged"]["loans"] == 2
    assert sum(c["loans"] for c in sm["cells"]) == len(hold)
    segs = {s["segment_id"]: s for s in segment_comparison(hold, "v1.0", "v2.0")}
    assert segs[1]["delta"]["additional_bad_captured"] == 2 and segs[2]["delta"]["additional_bad_captured"] == 0
    qs = quarter_comparison(dec, "v1.0", "v2.0", {"2025Q1": "train", "2025Q2": "validation"})
    assert [q["quarter"] for q in qs] == ["2025Q1", "2025Q2"]
    trail = audit_trail(dec, ["v1.0", "v2.0"])
    assert set(trail["loan_account_no"]) == {"A1", "A2", "A8", "A9", "T1", "U1"}
    assert (trail["v2.0__rule"] == "R1a").all()


def test_reconciliation_detects_population_mismatch():
    df = book()
    vs = versions()
    dec = replay(df, vs)
    good_hash = stable_hash(sorted(df.loc[dec["v2.0__rule"] == "R1a", "loan_account_no"].astype(str)))
    ok_rule = Rule("R1a", 0, R1A.conditions, R1A.treatment, parent_rule="R1", evidence={"population_hash": good_hash})
    vs_ok = {"v1.0": vs["v1.0"], "v2.0": ("v2.0", insert_above(baseline_rules(), ok_rule, "R1"))}
    assert reconcile(replay(df, vs_ok), "v1.0", vs_ok)["passed"]
    bad_rule = Rule("R1a", 0, R1A.conditions, R1A.treatment, parent_rule="R1", evidence={"population_hash": "x"})
    vs_bad = {"v1.0": vs["v1.0"], "v2.0": ("v2.0", insert_above(baseline_rules(), bad_rule, "R1"))}
    rec = reconcile(replay(df, vs_bad), "v1.0", vs_bad)
    assert not rec["passed"] and any(c["check"] == "population_R1a" and not c["passed"] for c in rec["checks"])
