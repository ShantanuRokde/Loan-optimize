"""Rule extraction: turn tree paths into candidate policy rules and qualify them.

Candidate generation
--------------------
For every non-root node of the fitted decision tree (internal nodes *and*
leaves – an internal node is the union of its leaves and is itself a tree
path) and every baseline rule whose treatment is on the standard track:

    candidate conditions = parent-rule conditions AND node path conditions

The candidate rule is inserted directly above its parent rule and the whole
policy is re-evaluated with the rules engine; the loans that the candidate
captures are *exactly* the loans the rule would catch in production. Nothing
is computed from the tree's own counts, so analysis = engine behaviour.

Candidates with an unsatisfiable condition set or no loans are dropped (counted);
candidates capturing an identical loan population are de-duplicated (simplest
rule kept, duplicates reported).

Qualification gates (per named profile, production and demo)
------------------------------------------------------------
    min_loans            training loans captured
    min_portfolio_share  captured / all training loans
    min_defaults         training defaults captured
    min_lift             captured default rate / parent-rule default rate (train)
    holdout_sample       held-out loans captured >= min_holdout_loans
    holdout_lift         held-out rate > parent held-out rate and lift >= min_holdout_lift

Every candidate is returned with each gate's actual value, threshold and a
pass/fail message. Ranking ("strength") = excess training defaults, i.e.
defaults captured minus the defaults expected at the parent rule's rate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backend.config import QualificationThresholds
from models.feature_engineering import conditions_text
from policy.conditions import merge_conditions
from policy.policy_comparison import SPLITS, group_stats, parent_rule_stats
from policy.rules_engine import Rule, evaluate, insert_above, ordered
from utils.constants import STANDARD_TRACK, TREATMENT_ENHANCED, TREATMENT_FULL_REVIEW
from utils.helpers import safe_div, stable_hash

CANDIDATE_CODE = "__CANDIDATE__"
ENQUIRY_FIELDS = {"enquiries_6m"}


def escalated_treatment(conditions: list[dict]) -> tuple[str, str]:
    """High recent-enquiry paths (a lower bound on enquiries) get enhanced enquiry
    checks; every other risky path gets a full underwriting review."""
    if any(c["field"] in ENQUIRY_FIELDS and c["op"] in (">", ">=") for c in conditions):
        return TREATMENT_ENHANCED, "path is driven by a high number of recent credit enquiries → enhanced enquiry checks"
    return TREATMENT_FULL_REVIEW, "path is not driven by high enquiries → full underwriting review"


def binomial_evidence(defaults: int, n: int, parent_rate: float | None) -> dict:
    """Informational significance (not a gate): one-sided P(X >= defaults | n, parent rate)
    and the Wilson 95% interval of the captured default rate."""
    from scipy.stats import binomtest

    from analytics.statistical_analysis import wilson_interval

    if not n or parent_rate is None:
        return {"p_value": None, "wilson_low": None, "wilson_high": None}
    lo, hi = wilson_interval(defaults, n)
    p = binomtest(int(defaults), int(n), float(min(max(parent_rate, 1e-9), 1 - 1e-9)), alternative="greater").pvalue
    return {"p_value": float(p), "wilson_low": lo, "wilson_high": hi}


def _gate(gate: str, label: str, passed: bool, actual, threshold, message: str) -> dict:
    return {"gate": gate, "label": label, "passed": bool(passed), "actual": actual, "threshold": threshold,
            "message": message}


def qualification_gates(c: dict, th: QualificationThresholds) -> list[dict]:
    tr, va = c["train"], c["validation"]
    share = c["train_share"]
    lift = tr["lift_vs_parent"]
    gates = [
        _gate("min_loans", "Minimum loans", tr["loans"] >= th.min_loans, tr["loans"], th.min_loans,
              f"{tr['loans']} training loans captured (need ≥ {th.min_loans})"),
        _gate("min_portfolio_share", "Minimum portfolio share", (share or 0) >= th.min_portfolio_share, share,
              th.min_portfolio_share,
              f"{(share or 0):.2%} of training portfolio (need ≥ {th.min_portfolio_share:.2%})"),
        _gate("min_defaults", "Minimum defaults", tr["defaults"] >= th.min_defaults, tr["defaults"], th.min_defaults,
              f"{tr['defaults']} training defaults (need ≥ {th.min_defaults})"),
        _gate("min_lift", "Lift vs parent rule", lift is not None and lift >= th.min_lift, lift, th.min_lift,
              ("lift not computable (parent rule has no defaults)" if lift is None else
               f"{tr['default_rate']:.2%} vs parent {c['parent_rule']} {tr['parent_rule_rate']:.2%} = "
               f"{lift:.2f}× (need ≥ {th.min_lift:.2f}×)")),
    ]
    if th.require_holdout:
        vl, vlift = va["loans"], va["lift_vs_parent"]
        gates.append(_gate("holdout_sample", "Held-out sample", vl >= th.min_holdout_loans, vl, th.min_holdout_loans,
                           f"{vl} held-out loans captured (need ≥ {th.min_holdout_loans})"))
        ok = (va["default_rate"] is not None and va["parent_rule_rate"] is not None
              and va["default_rate"] > va["parent_rule_rate"] and vlift is not None and vlift >= th.min_holdout_lift)
        gates.append(_gate(
            "holdout_lift", "Holds on held-out quarter", ok, vlift, th.min_holdout_lift,
            "no held-out observations" if va["default_rate"] is None else
            f"held-out {va['default_rate']:.2%} vs parent {va['parent_rule_rate']:.2%} "
            f"(lift {vlift:.2f}×; need > parent and ≥ {th.min_holdout_lift:.2f}×)" if vlift is not None else
            f"held-out {va['default_rate']:.2%}; parent rate unavailable"))
    return gates


def _fingerprint(mask: np.ndarray, ids: np.ndarray) -> str:
    return stable_hash(sorted(ids[mask].tolist()))


def generate_candidates(assigned: pd.DataFrame, rules: list[Rule], nodes: list[dict]) -> tuple[list[dict], dict, dict]:
    """Returns (candidates, masks{candidate_id: bool array over assigned}, generation stats)."""
    parents = {p["rule_code"]: p for p in parent_rule_stats(assigned, rules)}
    n_train = int((assigned["split"] == "train").sum())
    ids = assigned["loan_account_no"].astype(str).to_numpy()
    splits = assigned["split"].to_numpy()
    stats = {"tree_nodes_considered": 0, "parent_rules_considered": [], "combinations": 0, "unsatisfiable": 0,
             "empty": 0, "duplicates": 0, "excluded_parent_rules": []}
    eligible_parents = [r for r in ordered(rules) if r.treatment in STANDARD_TRACK and not r.is_catch_all]
    stats["parent_rules_considered"] = [r.rule_code for r in eligible_parents]
    stats["excluded_parent_rules"] = [{"rule_code": r.rule_code, "treatment": r.treatment,
                                       "reason": "already outside the standard track – no leakage possible"}
                                      for r in ordered(rules) if r not in eligible_parents]
    cands, masks, seen = [], {}, {}
    tree_nodes = [n for n in nodes if n.get("depth", 0) >= 1]
    stats["tree_nodes_considered"] = len(tree_nodes)
    for node in tree_nodes:
        for pr in eligible_parents:
            stats["combinations"] += 1
            conds, ok = merge_conditions(list(pr.conditions) + list(node["path_conditions"]))
            if not ok:
                stats["unsatisfiable"] += 1
                continue
            treatment, why = escalated_treatment(node["path_conditions"])
            cand_rule = Rule(CANDIDATE_CODE, 0, conds, treatment, parent_rule=pr.rule_code)
            dec = evaluate(assigned, insert_above(rules, cand_rule, pr.rule_code))
            mask = (dec["matched_rule"] == CANDIDATE_CODE).to_numpy()
            if not mask.any():
                stats["empty"] += 1
                continue
            cid = f"N{node['node_id']:02d}-{pr.rule_code}"
            fp = _fingerprint(mask, ids)
            if fp in seen:
                stats["duplicates"] += 1
                seen[fp]["equivalent_candidates"].append({"candidate_id": cid, "node_id": node["node_id"],
                                                          "condition_text": conditions_text(conds)})
                continue
            p = parents[pr.rule_code]
            c = {"candidate_id": cid, "node_id": int(node["node_id"]), "node_depth": int(node["depth"]),
                 "is_leaf": bool(node["is_leaf"]), "segment_id": node.get("segment_id"),
                 "tree_path_conditions": node["path_conditions"], "tree_path_text": node["path_text"],
                 "parent_rule": pr.rule_code, "parent_treatment": pr.treatment,
                 "parent_condition_text": pr.text, "conditions": conds, "condition_text": conditions_text(conds),
                 "treatment": treatment, "treatment_reason": why, "population_hash": fp,
                 "all_loans": int(mask.sum()), "equivalent_candidates": []}
            for sp in SPLITS:
                st = group_stats(assigned[mask & (splits == sp)])
                st["parent_rule_rate"] = p[sp]["default_rate"]
                st["parent_rule_loans"] = p[sp]["loans"]
                st["lift_vs_parent"] = (safe_div(st["default_rate"], st["parent_rule_rate"])
                                        if st["default_rate"] is not None else None)
                st.update(binomial_evidence(st["defaults"], st["observed_loans"], st["parent_rule_rate"]))
                c[sp] = st
            c["train_share"] = safe_div(c["train"]["loans"], n_train)
            c["share_of_parent_rule"] = safe_div(c["train"]["loans"], p["train"]["loans"])
            pr_rate = p["train"]["default_rate"] or 0.0
            c["excess_defaults_train"] = c["train"]["defaults"] - c["train"]["observed_loans"] * pr_rate
            seen[fp] = c
            cands.append(c)
            masks[cid] = mask
    return cands, masks, stats


def qualify(cands: list[dict], profiles: dict[str, QualificationThresholds], active_profile: str) -> None:
    """Attach gate results per profile and the active-profile status (in place)."""
    for c in cands:
        c["gates"] = {name: qualification_gates(c, th) for name, th in profiles.items()}
        c["qualified"] = {name: all(g["passed"] for g in gs) for name, gs in c["gates"].items()}
        failed = [g for g in c["gates"][active_profile] if not g["passed"]]
        c["status"] = "QUALIFIED" if not failed else "REJECTED"
        c["rejection_reasons"] = [f"{g['label']}: {g['message']}" for g in failed]
    cands.sort(key=lambda c: (c["status"] != "QUALIFIED", -c["excess_defaults_train"], c["node_depth"]))
    for i, c in enumerate(cands, 1):
        c["rank"] = i


def select_non_overlapping(qualified: list[dict], masks: dict[str, np.ndarray]) -> tuple[list[dict], list[dict]]:
    """Greedy by strength: keep a rule only if it shares no loans with rules already kept."""
    chosen, skipped = [], []
    union = None
    for c in qualified:
        m = masks[c["candidate_id"]]
        if union is not None and (m & union).any():
            over = [x["candidate_id"] for x in chosen if (masks[x["candidate_id"]] & m).any()]
            skipped.append({"candidate_id": c["candidate_id"], "reason": f"overlaps stronger rule(s) {over}"})
            continue
        chosen.append(c)
        union = m.copy() if union is None else (union | m)
    return chosen, skipped


def extract_rules(assigned: pd.DataFrame, rules: list[Rule], nodes: list[dict],
                  profiles: dict[str, QualificationThresholds], active_profile: str) -> dict:
    cands, masks, gen = generate_candidates(assigned, rules, nodes)
    qualify(cands, profiles, active_profile)
    qualified = [c for c in cands if c["status"] == "QUALIFIED"]
    challenger_set, overlap_skipped = select_non_overlapping(qualified, masks)
    other = {name: [c["candidate_id"] for c in cands if c["qualified"][name]] for name in profiles}
    decision = "RECOMMEND" if qualified else "NO_CHANGE"
    if qualified:
        best = qualified[0]
        explanation = (f"{len(qualified)} candidate rule(s) pass every {active_profile} gate. Strongest: "
                       f"{best['candidate_id']} ({best['condition_text']}) captures {best['train']['loans']} training loans "
                       f"at {best['train']['default_rate']:.2%} vs {best['parent_rule']} {best['train']['parent_rule_rate']:.2%} "
                       f"({best['train']['lift_vs_parent']:.2f}×), held-out {best['validation']['default_rate']:.2%} vs "
                       f"{best['validation']['parent_rule_rate']:.2%}.")
    else:
        near = sorted(cands, key=lambda c: (sum(not g["passed"] for g in c["gates"][active_profile]),
                                            -c["excess_defaults_train"]))[:3]
        explanation = (f"NO CHANGE: none of the {len(cands)} candidate rules passes all {active_profile} qualification "
                       "gates, so the current policy is retained. Closest candidates: " +
                       "; ".join(f"{c['candidate_id']} failed {', '.join(g['gate'] for g in c['gates'][active_profile] if not g['passed'])}"
                                 for c in near) + ".")
        demo_q = [n for n, ids in other.items() if n != active_profile and ids]
        if demo_q:
            explanation += (" Under the " + ", ".join(demo_q) + " profile some candidates would qualify; these are "
                            "shown for information only and are not applied.")
    return {"decision": decision, "explanation": explanation, "active_profile": active_profile,
            "thresholds": {n: th.model_dump() for n, th in profiles.items()},
            "generation": gen, "candidates": cands,
            "qualified_ids": [c["candidate_id"] for c in qualified],
            "rejected_ids": [c["candidate_id"] for c in cands if c["status"] != "QUALIFIED"],
            "qualified_by_profile": other,
            "recommended_id": qualified[0]["candidate_id"] if qualified else None,
            "challenger_ids": [c["candidate_id"] for c in challenger_set],
            "challenger_overlap_skipped": overlap_skipped}
