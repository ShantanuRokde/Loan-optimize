"""Reconcile the decision engine's output with the analytical results.

Checks (refresh stage 10):
1. every loan receives exactly one decision under every version;
2. each new rule captures exactly the loan population measured by the
   leakage analysis (stored as rule evidence: population hash + loan count);
3. loans not captured by a new rule get the same rule and treatment as under
   the baseline – adding a rule above its parent cannot change anything else.
"""
from __future__ import annotations

import pandas as pd

from policy.rules_engine import NO_MATCH, Rule
from utils.helpers import stable_hash


def reconcile(dec: pd.DataFrame, base_label: str, versions: dict[str, tuple[str, list[Rule]]]) -> dict:
    checks = []
    ids = dec["loan_account_no"].astype(str)
    for label, (vn, rules) in versions.items():
        unmatched = int((dec[f"{label}__rule"] == NO_MATCH).sum())
        checks.append({"version": vn, "check": "one_decision_per_loan", "passed": unmatched == 0,
                       "detail": f"{len(dec)} loans, {unmatched} without a decision"})
        if label == base_label:
            continue
        base_codes = {r.rule_code for r in versions[base_label][1]}
        new_rules = [r for r in rules if r.rule_code not in base_codes]
        for r in new_rules:
            m = dec[f"{label}__rule"] == r.rule_code
            ev = r.evidence or {}
            exp_hash = ev.get("population_hash")
            if exp_hash is None:
                checks.append({"version": vn, "check": f"population_{r.rule_code}", "passed": True,
                               "detail": "rule has no analysis evidence (manually authored) – population not compared"})
                continue
            got = stable_hash(sorted(ids[m].tolist()))
            checks.append({"version": vn, "check": f"population_{r.rule_code}", "passed": got == exp_hash,
                           "detail": f"engine captured {int(m.sum())} loans; "
                                     + ("identical to analysis population" if got == exp_hash else
                                        "DIFFERENT from the analysis population")})
        new_codes = {r.rule_code for r in new_rules}
        rest = ~dec[f"{label}__rule"].isin(new_codes)
        diff = int((dec.loc[rest, f"{label}__rule"] != dec.loc[rest, f"{base_label}__rule"]).sum())
        checks.append({"version": vn, "check": "other_loans_unchanged", "passed": diff == 0,
                       "detail": f"{int(rest.sum())} loans outside new rules; {diff} changed decision vs baseline"})
    return {"passed": all(c["passed"] for c in checks), "checks": checks}
