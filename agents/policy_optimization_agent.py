"""Agent 5 – Policy Optimization Agent.

Compares the risk segments discovered by the decision tree with the currently
deployed credit policy:

1. runs every scored loan through the deployed policy (rules engine) to find
   its parent rule;
2. builds the segment × parent-rule leakage matrix (train and held-out);
3. extracts candidate rules from every tree path that falls inside a
   standard-track rule, measures each with the rules engine and runs the
   qualification gates under the production and demo profiles;
4. recommends the strongest qualifying rule (or NO CHANGE with reasons).

This agent never creates or changes a policy version – that is Agent 6, and
deployment always needs a human.
"""
from __future__ import annotations

import time

from agents.base import AgentError, AgentResult, BaseAgent, load_report, save_report
from agents.data_agent import current_data_hash
from agents.risk_discovery_agent import load_scores
from backend.config import get_config
from database import repository as repo
from models import model_registry as reg
from policy.policy_comparison import assign_parent_rules, leakage_matrix, parent_rule_stats, segment_rule_pivot
from policy.policy_versioning import deployed_version, get_rules, seed_baseline
from policy.rule_extraction import extract_rules
from utils.helpers import utcnow

REPORT_NAME = "policy_optimization"


def _pct(x):
    return "n/a" if x is None else f"{x:.2%}"


class PolicyOptimizationAgent(BaseAgent):
    name = "policy_optimization"
    title = "Policy Optimization Agent"
    description = "Policy leakage analysis, candidate rule extraction and qualification gates."
    writes_state = True        # seeds the baseline policy on first run and writes its report
    retry_safe = True

    def execute(self, ctx: dict, profile: str | None = None, **_) -> AgentResult:
        cfg = get_config()
        t0 = time.perf_counter()
        steps: list[dict] = []
        profile = profile or cfg.active_profile
        if profile not in cfg.thresholds:
            raise AgentError(f"Unknown qualification profile '{profile}' (available: {list(cfg.thresholds)})")

        self.step("Loading deployed policy", steps, t0)
        seed_baseline(ctx.get("actor", "system"))
        base = deployed_version()
        if base is None:
            raise AgentError("No deployed policy version – deploy a version before running leakage analysis")
        rules = get_rules(base["version_number"])

        model = reg.active_model()
        if model is None:
            raise AgentError("No active risk model – run the Risk Discovery Agent first")
        risk = load_report("risk_discovery")
        if not risk or risk.get("model_id") != model["model_id"]:
            raise AgentError("Risk discovery report does not match the active model – rerun the Risk Discovery Agent")
        scores = load_scores(model["model_id"])
        self.step(f"Assigning {len(scores):,} scored loans to {base['version_number']} rules with the rules engine",
                  steps, t0)
        assigned = assign_parent_rules(scores, rules)
        if int(assigned["parent_rule"].value_counts().sum()) != len(scores) or (assigned["parent_rule"] == "NO_MATCH").any():
            raise AgentError("Rules engine reconciliation failed: not every loan received exactly one decision")

        self.step("Building segment × parent-rule leakage matrix", steps, t0)
        parents = parent_rule_stats(assigned, rules)
        matrix = leakage_matrix(assigned, rules, risk["segments"])

        self.step(f"Extracting and qualifying candidate rules (active profile: {profile})", steps, t0)
        extraction = extract_rules(assigned, rules, risk["tree"]["nodes"], cfg.thresholds, profile)

        payload = {
            "baseline_version": base["version_number"], "baseline_content_hash": base["content_hash"],
            "baseline_rules": [r.to_dict() for r in rules],
            "model_id": model["model_id"], "cohort": risk["cohort"], "cohort_definition": risk["cohort_definition"],
            "train_quarters": risk["split"]["train_quarters"], "validation_quarters": risk["split"]["validation_quarters"],
            "data_hash": ctx.get("data_hash") or current_data_hash(cfg), "profile": profile,
            "is_demo_profile": profile == "demo",
            "parent_rules": parents, "leakage_matrix": matrix,
            "heatmap_train": segment_rule_pivot(matrix, "train"), "heatmap_validation": segment_rule_pivot(matrix, "validation"),
            **extraction,
            "processing_log": steps, "generated_at": utcnow(), "run_id": ctx["run_id"],
        }
        path = save_report(REPORT_NAME, payload)
        repo.write_audit("POLICY_LEAKAGE_ANALYSED", ctx.get("actor", "system"), "policy", base["version_number"],
                         {"model_id": model["model_id"], "profile": profile, "decision": extraction["decision"],
                          "recommended": extraction["recommended_id"], "qualified": extraction["qualified_ids"]},
                         ctx["run_id"])
        ctx.update(policy_decision=extraction["decision"], recommended_candidate=extraction["recommended_id"],
                   baseline_version=base["version_number"])

        by_id = {c["candidate_id"]: c for c in extraction["candidates"]}
        rec = by_id.get(extraction["recommended_id"])
        return AgentResult(
            status="SUCCESS" if extraction["decision"] == "RECOMMEND" else "NO_CHANGE",
            output={"decision": extraction["decision"], "profile": profile, "baseline_version": base["version_number"],
                    "model_id": model["model_id"], "candidates": len(extraction["candidates"]),
                    "qualified": extraction["qualified_ids"], "recommended": extraction["recommended_id"],
                    "recommended_rule": rec["condition_text"] if rec else None,
                    "challenger_set": extraction["challenger_ids"],
                    "qualified_by_profile": extraction["qualified_by_profile"],
                    "report_file": path, "processing_log": steps},
            findings=self._findings(payload, by_id))

    @staticmethod
    def _findings(p: dict, by_id: dict) -> list[str]:
        f = [f"Baseline {p['baseline_version']} applied to scored loans for cohort {p['cohort']} "
             f"(model {p['model_id']}, profile {p['profile'].upper()})."]
        for r in p["parent_rules"]:
            f.append(f"{r['rule_code']} ({r['treatment']}): train {r['train']['loans']} loans at "
                     f"{_pct(r['train']['default_rate'])}, held-out {r['validation']['loans']} at "
                     f"{_pct(r['validation']['default_rate'])}.")
        g = p["generation"]
        f.append(f"{len(p['candidates'])} distinct candidate rules from {g['tree_nodes_considered']} tree nodes × "
                 f"{g['parent_rules_considered']} ({g['unsatisfiable']} contradictory, {g['empty']} empty, "
                 f"{g['duplicates']} duplicate populations dropped).")
        f.append(p["explanation"])
        if p["recommended_id"]:
            c = by_id[p["recommended_id"]]
            va = c["validation"]
            if va.get("p_value") is not None and va["p_value"] > 0.05:
                f.append(f"Caution: held-out support for {c['candidate_id']} is weak "
                         f"({va['defaults']}/{va['observed_loans']} defaults, one-sided p = {va['p_value']:.2f}); "
                         "reviewers should weigh this before approval.")
        for name, ids in p["qualified_by_profile"].items():
            if name != p["profile"]:
                f.append(f"For reference only – {len(ids)} candidate(s) would qualify under the {name} profile.")
        return f
