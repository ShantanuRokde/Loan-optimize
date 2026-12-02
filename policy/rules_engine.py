"""Credit policy rules engine.

A policy is an ordered list of rules. Each rule is a conjunction of conditions in
the shared format {field, op, value} (see policy/conditions.py) plus a
treatment. Evaluation is **first match wins** in `execution_order`; the last
rule must be a catch-all (no conditions) so every application gets exactly one
decision. The same engine is used by:

* policy analysis (assigning each historical loan to its v1 parent rule),
* rule extraction (measuring a candidate rule's real population),
* backtesting (replaying loans through v1 / v2 / v3),
* the single-application decision API.

There is deliberately no "decline" treatment: the platform recommends
additional checks, it never auto-declines.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from models.feature_engineering import condition_text, conditions_text
from policy.conditions import condition_mask, validate_condition
from utils.constants import (
    INCOME_BAND_ORDER,
    INCOME_BANDS_GE_10L,
    INCOME_BANDS_LT_10L,
    STANDARD_TRACK,
    TREATMENT_ENHANCED,
    TREATMENT_MONITOR,
    TREATMENT_STANDARD,
    TREATMENTS,
)

NO_MATCH = "NO_MATCH"


class RuleValidationError(ValueError):
    """Raised when a rule set is not a valid, complete policy."""


@dataclass
class Rule:
    rule_code: str
    execution_order: int
    conditions: list[dict]
    treatment: str
    description: str = ""
    parent_rule: str | None = None
    evidence: dict | None = field(default=None, repr=False)

    @property
    def is_catch_all(self) -> bool:
        return not self.conditions

    @property
    def text(self) -> str:
        return conditions_text(self.conditions) if self.conditions else "ELSE (all remaining applications)"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["condition_text"] = self.text
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Rule":
        return cls(rule_code=d["rule_code"], execution_order=int(d["execution_order"]),
                   conditions=list(d.get("conditions") or d.get("conditions_json") or []),
                   treatment=d["treatment"], description=d.get("description") or "",
                   parent_rule=d.get("parent_rule"), evidence=d.get("evidence") or d.get("evidence_json"))


def ordered(rules: list[Rule]) -> list[Rule]:
    return sorted(rules, key=lambda r: r.execution_order)


def validate_rules(rules: list[Rule]) -> None:
    """A valid policy: unique codes and orders, known treatments, valid conditions,
    exactly one catch-all and it is the last rule."""
    if not rules:
        raise RuleValidationError("A policy needs at least one rule")
    codes = [r.rule_code for r in rules]
    if len(set(codes)) != len(codes):
        raise RuleValidationError(f"Duplicate rule codes: {codes}")
    orders = [r.execution_order for r in rules]
    if len(set(orders)) != len(orders):
        raise RuleValidationError(f"Duplicate execution orders: {orders}")
    for r in rules:
        if r.treatment not in TREATMENTS:
            raise RuleValidationError(f"Rule {r.rule_code}: unknown treatment '{r.treatment}' "
                                      f"(allowed: {TREATMENTS}; auto-decline is not permitted)")
        for c in r.conditions:
            try:
                validate_condition(c)
            except ValueError as exc:
                raise RuleValidationError(f"Rule {r.rule_code}: {exc}") from exc
    seq = ordered(rules)
    catch_alls = [r.rule_code for r in seq if r.is_catch_all]
    if catch_alls != [seq[-1].rule_code]:
        raise RuleValidationError("The last rule must be the only catch-all (no conditions) so every "
                                  f"application receives a decision; catch-all rules found: {catch_alls}")


def evaluate(df: pd.DataFrame, rules: list[Rule], validate: bool = True) -> pd.DataFrame:
    """Vectorised first-match-wins evaluation.

    Returns a frame aligned to df.index with matched_rule, execution_order,
    treatment, standard_track and explanation."""
    if validate:
        validate_rules(rules)
    n = len(df)
    matched = np.full(n, NO_MATCH, dtype=object)
    order = np.full(n, -1, dtype=int)
    treat = np.full(n, None, dtype=object)
    expl = np.full(n, None, dtype=object)
    unassigned = np.ones(n, dtype=bool)
    for r in ordered(rules):
        if not unassigned.any():
            break
        m = np.ones(n, dtype=bool)
        for c in r.conditions:
            m &= condition_mask(df, c).to_numpy()
        hit = m & unassigned
        matched[hit], order[hit], treat[hit] = r.rule_code, r.execution_order, r.treatment
        expl[hit] = f"{r.rule_code}: {r.text} → {r.treatment}"
        unassigned &= ~hit
    out = pd.DataFrame({"matched_rule": matched, "execution_order": order, "treatment": treat,
                        "explanation": expl}, index=df.index)
    out["standard_track"] = out["treatment"].isin(STANDARD_TRACK)
    return out


def decide(application: dict, rules: list[Rule], version: str | None = None) -> dict:
    """Decision for a single application, with a per-condition explanation of
    every rule that was checked before the match."""
    validate_rules(rules)
    row = pd.DataFrame([application])
    trace = []
    for r in ordered(rules):
        checks = []
        ok = True
        for c in r.conditions:
            if c["field"] not in row.columns:
                passed, actual = False, None
            else:
                passed = bool(condition_mask(row, c).iloc[0])
                actual = application.get(c["field"])
            checks.append({"condition": condition_text(c), "actual": actual, "passed": passed})
            ok &= passed
        trace.append({"rule_code": r.rule_code, "matched": ok, "checks": checks})
        if ok:
            failed_before = [t["rule_code"] for t in trace[:-1]]
            why = (f"Did not meet {', '.join(failed_before)}; " if failed_before else "") + \
                  (f"met all conditions of {r.rule_code} ({r.text})" if r.conditions else
                   f"fell through to the catch-all rule {r.rule_code}")
            return {"version": version, "matched_rule": r.rule_code, "execution_order": r.execution_order,
                    "treatment": r.treatment, "standard_track": r.treatment in STANDARD_TRACK,
                    "explanation": why + f" → {r.treatment}.", "trace": trace}
    raise RuleValidationError("No rule matched – policy has no catch-all")  # unreachable after validation


def insert_above(rules: list[Rule], new_rule: Rule, parent_code: str) -> list[Rule]:
    """Return a new rule list with `new_rule` placed directly above `parent_code`
    and execution orders renumbered 1..n."""
    seq = ordered(rules)
    idx = next((i for i, r in enumerate(seq) if r.rule_code == parent_code), None)
    if idx is None:
        raise RuleValidationError(f"Parent rule {parent_code} not in policy")
    seq = seq[:idx] + [new_rule] + seq[idx:]
    return [Rule(rule_code=r.rule_code, execution_order=i + 1, conditions=r.conditions, treatment=r.treatment,
                 description=r.description, parent_rule=r.parent_rule, evidence=r.evidence)
            for i, r in enumerate(seq)]


def _bands(group: set) -> list[str]:
    return [b for b in INCOME_BAND_ORDER if b in group]   # deterministic order -> stable content hash


def baseline_rules() -> list[Rule]:
    """Existing credit policy v1.0 (R1–R4) with the documented income mapping:
    10L-25L and 25L+ are '>= ₹10L'; <5L and 5L-10L are '< ₹10L'."""
    return [
        Rule("R1", 1, [{"field": "credit_score", "op": ">=", "value": 750}], TREATMENT_STANDARD,
             "Credit score ≥ 750"),
        Rule("R2", 2, [{"field": "credit_score", "op": ">=", "value": 650},
                       {"field": "income_band", "op": "in", "value": _bands(INCOME_BANDS_GE_10L)}], TREATMENT_STANDARD,
             "Credit score ≥ 650 and income ≥ ₹10L"),
        Rule("R3", 3, [{"field": "credit_score", "op": ">=", "value": 650},
                       {"field": "income_band", "op": "in", "value": _bands(INCOME_BANDS_LT_10L)}], TREATMENT_MONITOR,
             "Credit score ≥ 650 and income < ₹10L"),
        Rule("R4", 4, [], TREATMENT_ENHANCED, "All remaining applications (credit score < 650 or missing data)"),
    ]
