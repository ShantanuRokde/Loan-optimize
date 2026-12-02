"""Day 4 tests: rules engine, leakage analysis, rule extraction + gates, versioning,
immutability and the approval workflow."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.config import QualificationThresholds
from policy.conditions import merge_conditions
from policy.policy_comparison import assign_parent_rules, leakage_matrix, parent_rule_stats
from policy.rule_extraction import extract_rules
from policy.rules_engine import (
    Rule,
    RuleValidationError,
    baseline_rules,
    decide,
    evaluate,
    insert_above,
    validate_rules,
)
from utils.constants import TREATMENT_ENHANCED, TREATMENT_FULL_REVIEW, TREATMENT_MONITOR, TREATMENT_STANDARD


# ------------------------------------------------------------ rules engine
@pytest.mark.parametrize("app,expected", [
    ({"credit_score": 800, "income_band": "<5L"}, "R1"),
    ({"credit_score": 750, "income_band": "5L-10L"}, "R1"),          # boundary: >= 750
    ({"credit_score": 749, "income_band": "25L+"}, "R2"),
    ({"credit_score": 650, "income_band": "10L-25L"}, "R2"),         # boundary: >= 650
    ({"credit_score": 700, "income_band": "<5L"}, "R3"),
    ({"credit_score": 700, "income_band": "5L-10L"}, "R3"),
    ({"credit_score": 649, "income_band": "25L+"}, "R4"),
    ({"credit_score": None, "income_band": "25L+"}, "R4"),           # missing score fails closed
    ({"credit_score": 700, "income_band": None}, "R4"),              # missing income fails closed
])
def test_baseline_first_match(app, expected):
    rules = baseline_rules()
    assert decide(app, rules)["matched_rule"] == expected
    assert evaluate(pd.DataFrame([app]), rules)["matched_rule"].iloc[0] == expected


def test_baseline_has_no_decline_and_documented_treatments():
    t = {r.rule_code: r.treatment for r in baseline_rules()}
    assert t == {"R1": TREATMENT_STANDARD, "R2": TREATMENT_STANDARD, "R3": TREATMENT_MONITOR, "R4": TREATMENT_ENHANCED}


@pytest.mark.parametrize("rules,msg", [
    ([Rule("A", 1, [{"field": "x", "op": ">", "value": 1}], TREATMENT_STANDARD)], "catch-all"),
    ([Rule("A", 1, [], TREATMENT_STANDARD), Rule("B", 2, [], TREATMENT_STANDARD)], "catch-all"),
    ([Rule("A", 1, [], "Decline")], "auto-decline"),
    ([Rule("A", 1, [{"field": "x", "op": "~", "value": 1}], TREATMENT_STANDARD), Rule("B", 2, [], TREATMENT_STANDARD)], "Unsupported"),
    ([Rule("A", 1, [], TREATMENT_STANDARD), Rule("A", 2, [], TREATMENT_STANDARD)], "Duplicate"),
])
def test_invalid_policies_rejected(rules, msg):
    with pytest.raises(RuleValidationError, match=msg):
        validate_rules(rules)


def test_rule_order_matters_and_insert_above():
    base = baseline_rules()
    new = Rule("R3a", 0, [{"field": "credit_score", "op": ">=", "value": 650},
                          {"field": "income_band", "op": "in", "value": ["<5L", "5L-10L"]},
                          {"field": "enquiries_6m", "op": ">=", "value": 6}], TREATMENT_ENHANCED, parent_rule="R3")
    above = insert_above(base, new, "R3")
    assert [r.rule_code for r in sorted(above, key=lambda r: r.execution_order)] == ["R1", "R2", "R3a", "R3", "R4"]
    app = {"credit_score": 700, "income_band": "<5L", "enquiries_6m": 7}
    assert decide(app, above)["matched_rule"] == "R3a"
    # placed *below* its parent it can never fire: R3 catches the loan first
    below = insert_above(base, new, "R4")
    assert decide(app, below)["matched_rule"] == "R3"
    # R1 still precedes R3a: a 760 score with 7 enquiries stays on R1
    assert decide({**app, "credit_score": 760}, above)["matched_rule"] == "R1"


def test_decide_explains_and_matches_vectorised():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"credit_score": rng.integers(550, 850, 300).astype(float),
                       "income_band": rng.choice(["<5L", "5L-10L", "10L-25L", "25L+"], 300),
                       "enquiries_6m": rng.integers(0, 12, 300)})
    df.loc[::17, "credit_score"] = np.nan
    rules = insert_above(baseline_rules(), Rule("R3a", 0, [{"field": "enquiries_6m", "op": ">=", "value": 6}],
                                                TREATMENT_ENHANCED, parent_rule="R3"), "R3")
    vec = evaluate(df, rules)
    for i in range(len(df)):
        row = {k: (None if pd.isna(v) else v) for k, v in df.iloc[i].to_dict().items()}
        d = decide(row, rules)
        assert d["matched_rule"] == vec["matched_rule"].iloc[i]
    d = decide({"credit_score": 600, "income_band": "<5L", "enquiries_6m": 1}, rules)
    assert d["matched_rule"] == "R4" and "Did not meet R1, R2, R3a, R3" in d["explanation"]
    assert d["trace"][0]["checks"][0] == {"condition": "credit_score >= 750", "actual": 600, "passed": False}


def test_merge_conditions():
    m, ok = merge_conditions([{"field": "credit_score", "op": ">=", "value": 650},
                              {"field": "credit_score", "op": "<", "value": 677},
                              {"field": "credit_score", "op": ">=", "value": 600},
                              {"field": "income_band", "op": "in", "value": ["<5L", "5L-10L"]},
                              {"field": "income_band", "op": "in", "value": ["5L-10L", "10L-25L"]}])
    assert ok and m == [{"field": "credit_score", "op": ">=", "value": 650},
                        {"field": "credit_score", "op": "<", "value": 677},
                        {"field": "income_band", "op": "in", "value": ["5L-10L"]}]
    assert merge_conditions([{"field": "c", "op": ">=", "value": 750}, {"field": "c", "op": "<", "value": 677}])[1] is False
    assert merge_conditions([{"field": "c", "op": ">=", "value": 5}, {"field": "c", "op": "<", "value": 5}])[1] is False
    assert merge_conditions([{"field": "b", "op": "in", "value": ["x"]}, {"field": "b", "op": "not_in", "value": ["x"]}])[1] is False


# ------------------------------------------------ leakage + rule extraction
def planted_scores(seed: int = 3) -> tuple[pd.DataFrame, list[dict]]:
    """R3-type customers (650 <= score < 750, income < 10L) with >= 6 enquiries default at ~40%."""
    rng = np.random.default_rng(seed)
    n = 3000
    df = pd.DataFrame({
        "loan_account_no": [f"L{i:05d}" for i in range(n)],
        "split": np.where(np.arange(n) < 2200, "train", "validation"),
        "credit_score": rng.integers(600, 850, n).astype(float),
        "income_band": rng.choice(["<5L", "5L-10L", "10L-25L", "25L+"], n),
        "enquiries_6m": rng.integers(0, 12, n).astype(float),
        "loan_amount": rng.integers(1, 50, n) * 1e5,
    })
    risky = (df["credit_score"].between(650, 749) & df["income_band"].isin(["<5L", "5L-10L"])
             & (df["enquiries_6m"] >= 6))
    df["target"] = (rng.random(n) < np.where(risky, 0.40, 0.04)).astype(float)
    hi = df["enquiries_6m"] >= 6
    df["segment_id"] = np.where(hi, 2, 1)
    nodes = [
        {"node_id": 0, "depth": 0, "is_leaf": False, "path_conditions": [], "path_text": "ALL LOANS"},
        {"node_id": 1, "depth": 1, "is_leaf": True, "segment_id": 1,
         "path_conditions": [{"field": "enquiries_6m", "op": "<", "value": 6}], "path_text": "enquiries_6m < 6"},
        {"node_id": 2, "depth": 1, "is_leaf": True, "segment_id": 2,
         "path_conditions": [{"field": "enquiries_6m", "op": ">=", "value": 6}], "path_text": "enquiries_6m >= 6"},
    ]
    return df, nodes


PROFILES = {"production": QualificationThresholds(),
            "demo": QualificationThresholds(min_loans=20, min_portfolio_share=0.01, min_defaults=3, min_lift=1.3,
                                            min_holdout_loans=5)}


def test_leakage_matrix_reconciles():
    df, nodes = planted_scores()
    rules = baseline_rules()
    a = assign_parent_rules(df, rules)
    ps = parent_rule_stats(a, rules)
    assert sum(p["train"]["loans"] for p in ps) == (df["split"] == "train").sum()
    mx = leakage_matrix(a, rules, [{"segment_id": 1, "path_text": "lo"}, {"segment_id": 2, "path_text": "hi"}])
    assert sum(r["all_loans"] for r in mx) == len(df)
    cell = next(r for r in mx if r["segment_id"] == 2 and r["parent_rule"] == "R3")
    assert cell["leakage_signal"] and cell["train"]["lift_vs_parent"] > 1.5


def test_extraction_finds_planted_rule_with_reasons():
    df, nodes = planted_scores()
    rules = baseline_rules()
    a = assign_parent_rules(df, rules)
    res = extract_rules(a, rules, nodes, PROFILES, "production")
    assert res["decision"] == "RECOMMEND"
    best = next(c for c in res["candidates"] if c["candidate_id"] == res["recommended_id"])
    assert best["candidate_id"] == "N02-R3" and best["parent_rule"] == "R3"
    assert {"field": "enquiries_6m", "op": ">=", "value": 6} in best["conditions"]
    assert best["treatment"] == TREATMENT_ENHANCED
    # analysis population == engine population after insertion
    new = Rule("R3a", 0, best["conditions"], best["treatment"], parent_rule="R3")
    assert (evaluate(a, insert_above(rules, new, "R3"))["matched_rule"] == "R3a").sum() == best["all_loans"]
    # R4 is never a parent (already enhanced); every rejected candidate carries reasons
    assert all(c["parent_rule"] != "R4" for c in res["candidates"])
    for c in res["candidates"]:
        assert c["status"] == "QUALIFIED" or c["rejection_reasons"]
        assert {g["gate"] for g in c["gates"]["production"]} == {"min_loans", "min_portfolio_share", "min_defaults",
                                                                   "min_lift", "holdout_sample", "holdout_lift"}
    low = next(c for c in res["candidates"] if c["candidate_id"] == "N01-R3")
    assert low["status"] == "REJECTED" and any("Lift" in r for r in low["rejection_reasons"])


def test_extraction_no_change_when_gates_strict():
    df, nodes = planted_scores()
    rules = baseline_rules()
    strict = {"production": QualificationThresholds(min_loans=5000), "demo": PROFILES["demo"]}
    res = extract_rules(assign_parent_rules(df, rules), rules, nodes, strict, "production")
    assert res["decision"] == "NO_CHANGE" and res["recommended_id"] is None
    assert res["explanation"].startswith("NO CHANGE") and "demo profile" in res["explanation"]
    assert res["qualified_by_profile"]["demo"]


def test_treatment_escalation_choice():
    from policy.rule_extraction import escalated_treatment

    assert escalated_treatment([{"field": "enquiries_6m", "op": ">=", "value": 6}])[0] == TREATMENT_ENHANCED
    assert escalated_treatment([{"field": "enquiries_6m", "op": "<", "value": 6},
                                {"field": "interest_rate", "op": ">", "value": 13}])[0] == TREATMENT_FULL_REVIEW


# ---------------------------------------------- versioning + immutability
def _r3a() -> list[Rule]:
    return insert_above(baseline_rules(), Rule("R3a", 0, [{"field": "enquiries_6m", "op": ">=", "value": 6}],
                                                TREATMENT_ENHANCED, "test rule", parent_rule="R3"), "R3")


def test_versioning_seed_idempotent_and_diff(synthetic_env):
    from policy import policy_versioning as pv

    v1 = pv.seed_baseline()
    assert v1["version_number"] == "v1.0" and v1["status"] == "Deployed" and v1["is_locked"]
    assert pv.seed_baseline()["id"] == v1["id"]
    v2, created = pv.create_version(_r3a(), "v1.0", "proposed", "production", "policy_management")
    assert created and v2["version_number"] == "v2.0" and v2["status"] == "Draft" and v2["editable"]
    again, created2 = pv.create_version(_r3a(), "v1.0", "proposed", "production", "policy_management")
    assert not created2 and again["version_number"] == "v2.0"
    assert len(pv.list_versions()) == 2
    d = pv.diff_versions("v1.0", "v2.0")
    assert [r["rule_code"] for r in d["added"]] == ["R3a"]
    assert {m["rule_code"] for m in d["reordered"]} == {"R3", "R4"} and not d["changed"]


def test_locked_versions_are_immutable(synthetic_env):
    from sqlalchemy import select

    from backend.database import session_scope
    from database.models import PolicyImmutableError, PolicyRule, PolicyVersion
    from policy import policy_versioning as pv

    pv.seed_baseline()
    with pytest.raises(PolicyImmutableError):
        pv.update_draft("v1.0", _r3a(), "alice")
    with pytest.raises(PolicyImmutableError):            # direct ORM edit of a locked rule
        with session_scope() as s:
            r = s.scalar(select(PolicyRule).join(PolicyVersion).where(PolicyVersion.version_number == "v1.0",
                                                                        PolicyRule.rule_code == "R1"))
            r.conditions_json = [{"field": "credit_score", "op": ">=", "value": 700}]
    with pytest.raises(PolicyImmutableError):            # unlocking is also blocked
        with session_scope() as s:
            s.scalar(select(PolicyVersion).where(PolicyVersion.version_number == "v1.0")).is_locked = False
    assert pv.get_rules("v1.0")[0].conditions == [{"field": "credit_score", "op": ">=", "value": 750}]
    # drafts can be edited
    pv.create_version(_r3a(), "v1.0", "proposed", "production", "policy_management")
    edited = pv.update_draft("v2.0", baseline_rules(), "alice", "revert")
    assert [r["rule_code"] for r in edited["rules"]] == ["R1", "R2", "R3", "R4"]


# ------------------------------------------------------- approval workflow
def test_workflow_full_path_and_rules(synthetic_env):
    from database import repository as repo
    from database.models import PolicyImmutableError
    from policy import approval_workflow as wf
    from policy import policy_versioning as pv

    pv.seed_baseline()
    pv.create_version(_r3a(), "v1.0", "proposed", "production", "policy_management")
    with pytest.raises(wf.WorkflowError, match="Cannot approve"):
        wf.approve("v2.0", "alice", "ok")                                   # Draft -> Approved is illegal
    with pytest.raises(wf.WorkflowError, match="Cannot deploy"):
        wf.deploy("v2.0", "alice")
    wf.submit("v2.0", "analyst1")
    with pytest.raises(wf.WorkflowError, match="human"):
        wf.approve("v2.0", "policy_management", "auto")                     # agents never approve
    with pytest.raises(wf.WorkflowError, match="comment"):
        wf.approve("v2.0", "alice", "")
    with pytest.raises(wf.WorkflowError, match="human"):
        wf.approve("v2.0", "system", "auto")
    v = wf.approve("v2.0", "alice", "Evidence reviewed")
    assert v["status"] == "Approved" and v["is_locked"] and v["approved_by"] == "alice"
    assert pv.deployed_version()["version_number"] == "v1.0"            # approval does not deploy
    with pytest.raises(PolicyImmutableError):
        pv.update_draft("v2.0", baseline_rules(), "alice")
    wf.mark_deployment_ready("v2.0", "bob")
    v = wf.deploy("v2.0", "bob", "go live")
    assert v["status"] == "Deployed" and v["deployment_status"] == "Deployed"
    assert pv.get_version("v1.0")["status"] == "Superseded"
    assert [x["version_number"] for x in pv.list_versions() if x["status"] == "Deployed"] == ["v2.0"]
    actions = [h["action"] for h in reversed(wf.history("v2.0"))]
    assert actions == ["create", "submit", "approve", "mark_ready", "deploy"]
    events = {a["event_type"] for a in repo.list_audit()}
    assert {"POLICY_SEEDED", "POLICY_DRAFT_CREATED", "POLICY_SUBMITTED", "POLICY_APPROVED",
            "POLICY_DEPLOYMENT_READY", "POLICY_DEPLOYED", "POLICY_SUPERSEDED"} <= events


def test_workflow_reject_return_and_four_eyes(synthetic_env):
    from policy import approval_workflow as wf
    from policy import policy_versioning as pv

    pv.seed_baseline()
    pv.create_version(_r3a(), "v1.0", "proposed", "production", "carol")
    wf.submit("v2.0", "carol")
    with pytest.raises(wf.WorkflowError, match="Four-eyes"):
        wf.approve("v2.0", "carol", "self approval")
    v = wf.return_for_modification("v2.0", "alice", "Tighten the enquiry threshold")
    assert v["status"] == "Returned" and v["editable"]
    pv.update_draft("v2.0", _r3a(), "carol", "resubmitting")
    wf.submit("v2.0", "carol")
    v = wf.reject("v2.0", "alice", "Insufficient held-out evidence")
    assert v["status"] == "Rejected" and v["is_locked"]
    assert wf.available_actions("Rejected") == []
    with pytest.raises(wf.WorkflowError):
        wf.submit("v2.0", "carol")


# --------------------------------------------------------- real pipeline
def test_real_policy_agents(real_env):
    from agents.cohort_agent import CohortAnalysisAgent
    from agents.data_agent import DataIntelligenceAgent
    from agents.policy_management_agent import PolicyManagementAgent
    from agents.policy_optimization_agent import PolicyOptimizationAgent
    from agents.risk_discovery_agent import RiskDiscoveryAgent, load_scores
    from agents.base import load_report
    from policy import policy_versioning as pv

    ctx: dict = {}
    for agent in (DataIntelligenceAgent(), CohortAnalysisAgent(), RiskDiscoveryAgent()):
        assert agent.run(ctx).ok
    r5 = PolicyOptimizationAgent().run(ctx)
    assert r5.ok, r5.error
    rep = load_report("policy_optimization")
    assert rep["baseline_version"] == "v1.0" and rep["profile"] == "production"
    assert sum(p["all_loans"] for p in rep["parent_rules"]) == len(load_scores())
    for c in rep["candidates"]:
        assert c["parent_rule"] in ("R1", "R2", "R3") and (c["status"] == "QUALIFIED" or c["rejection_reasons"])
    r6 = PolicyManagementAgent().run(ctx)
    assert r6.ok, r6.error
    if rep["decision"] == "RECOMMEND":
        assert r6.output["created"] and pv.get_version(r6.output["created"][0])["status"] == "Draft"
        assert pv.deployed_version()["version_number"] == "v1.0"             # nothing auto-deployed
    else:
        assert r6.status == "NO_CHANGE" and len(pv.list_versions()) == 1
    n_versions = len(pv.list_versions())
    again = PolicyManagementAgent().run({})
    assert again.ok and not again.output["created"] and len(pv.list_versions()) == n_versions
