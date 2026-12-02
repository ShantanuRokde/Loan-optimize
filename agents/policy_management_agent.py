"""Agent 6 – Policy Management Agent.

Turns the Policy Optimization Agent's recommendation into new **Draft**
policy versions and exposes the human approval workflow:

* v(n) proposed  = deployed policy + the strongest qualifying rule, inserted
  directly above its parent rule (e.g. R1a before R1);
* v(n+1) challenger = deployed policy + every non-overlapping qualifying rule
  (only created when it differs from the proposed version).

Generation is idempotent: identical rule content on the same parent version
returns the existing version. The agent never approves or deploys – those
actions require a named human actor (see policy/approval_workflow.py).
"""
from __future__ import annotations

import string
import time

from agents.base import AgentError, AgentResult, BaseAgent, load_report
from agents.risk_discovery_agent import load_scores
from backend.config import get_config
from database.models import PolicyImmutableError
from policy import approval_workflow as wf
from policy.policy_versioning import VersionError, create_version, deployed_version, get_rules
from policy.rules_engine import Rule, evaluate, insert_above
from utils.helpers import stable_hash


def _next_code(parent: str, taken: set[str]) -> str:
    for ch in string.ascii_lowercase:
        code = f"{parent}{ch}"
        if code not in taken:
            return code
    raise AgentError(f"No free rule code under {parent}")


def candidate_rule(c: dict, code: str, report: dict) -> Rule:
    tr, va = c["train"], c["validation"]
    desc = (f"{c['parent_rule']} customers where {c['tree_path_text']} – escalated from "
            f"'{c['parent_treatment']}' to '{c['treatment']}'")
    evidence = {
        "candidate_id": c["candidate_id"], "model_id": report["model_id"], "cohort": report["cohort"],
        "profile": report["profile"], "tree_node_id": c["node_id"], "segment_id": c["segment_id"],
        "tree_path_text": c["tree_path_text"], "treatment_reason": c["treatment_reason"],
        "train": {k: tr[k] for k in ("loans", "defaults", "default_rate", "parent_rule_rate", "lift_vs_parent", "p_value")},
        "validation": {k: va[k] for k in ("loans", "defaults", "default_rate", "parent_rule_rate", "lift_vs_parent", "p_value")},
        "train_share": c["train_share"], "excess_defaults_train": c["excess_defaults_train"],
        "gates": c["gates"][report["profile"]], "population_hash": c["population_hash"],
    }
    return Rule(rule_code=code, execution_order=0, conditions=c["conditions"], treatment=c["treatment"],
                description=desc, parent_rule=c["parent_rule"], evidence=evidence)


def build_policy(base_rules: list[Rule], cands: list[dict], report: dict) -> list[Rule]:
    rules = list(base_rules)
    taken = {r.rule_code for r in rules}
    for c in cands:   # strongest first; each is inserted directly above its parent -> R1a, R1b, R1
        code = _next_code(c["parent_rule"], taken)
        taken.add(code)
        rules = insert_above(rules, candidate_rule(c, code, report), c["parent_rule"])
    return rules


def verify_engine_matches_analysis(rules: list[Rule], cands: list[dict], scores) -> list[dict]:
    """Every new rule must capture exactly the loan population measured during analysis."""
    dec = evaluate(scores, rules)
    by_cid = {c["candidate_id"]: c for c in cands}
    checks = []
    for r in rules:
        if r.evidence and r.evidence.get("candidate_id") in by_cid:
            c = by_cid[r.evidence["candidate_id"]]
            n = int((dec["matched_rule"] == r.rule_code).sum())
            checks.append({"rule_code": r.rule_code, "engine_loans": n, "analysis_loans": c["all_loans"],
                           "match": n == c["all_loans"]})
    bad = [x for x in checks if not x["match"]]
    if bad:
        raise AgentError(f"Rules engine output does not reconcile with the leakage analysis: {bad}")
    return checks


class PolicyManagementAgent(BaseAgent):
    name = "policy_management"
    title = "Policy Management Agent"
    description = "Creates Draft policy versions from qualified rules and manages the human approval workflow."
    writes_state = True
    retry_safe = True            # generation is idempotent (content-hash)

    def execute(self, ctx: dict, action: str = "generate", version: str | None = None, actor: str | None = None,
                comments: str | None = None, **_) -> AgentResult:
        if action == "generate":
            return self._generate(ctx)
        if action not in wf.TRANSITIONS:
            raise AgentError(f"Unknown action '{action}'")
        if not version:
            raise AgentError(f"A version number is required to {action}")
        try:
            v = wf.transition(version, action, actor or "", comments)
        except (wf.WorkflowError, PolicyImmutableError) as exc:
            raise AgentError(str(exc)) from exc
        return AgentResult(status="SUCCESS", output={"version": version, "status": v["status"],
                                                     "deployment_status": v["deployment_status"]},
                           findings=[f"{version}: {action} by {actor} → {v['status']}."])

    def _generate(self, ctx: dict) -> AgentResult:
        t0 = time.perf_counter()
        steps: list[dict] = []
        actor = self.name
        rep = load_report("policy_optimization")
        if not rep:
            raise AgentError("No policy optimization report – run the Policy Optimization Agent first")
        base = deployed_version()
        if base is None or base["version_number"] != rep["baseline_version"] or base["content_hash"] != rep["baseline_content_hash"]:
            raise AgentError("The deployed policy changed since the leakage analysis – rerun the Policy Optimization Agent")
        self.step(f"Recommendation from analysis: {rep['decision']} (profile {rep['profile']})", steps, t0)
        if rep["decision"] != "RECOMMEND":
            return AgentResult(status="NO_CHANGE", output={
                "decision": "NO_CHANGE", "baseline_version": base["version_number"], "created": [], "reused": [],
                "explanation": rep["explanation"], "processing_log": steps},
                findings=[rep["explanation"], f"{base['version_number']} remains the deployed policy; no draft created."])

        by_id = {c["candidate_id"]: c for c in rep["candidates"]}
        base_rules = get_rules(base["version_number"])
        cfg = get_config()
        basis = stable_hash([rep["data_hash"], rep["model_id"], base["content_hash"], rep["profile"],
                             cfg.thresholds[rep["profile"]].model_dump()])
        scores = load_scores(rep["model_id"])
        demo_tag = " [DEMO thresholds]" if rep["profile"] == "demo" else ""

        plans = [("proposed", [by_id[rep["recommended_id"]]],
                  f"Proposed: {base['version_number']} + strongest qualifying rule {rep['recommended_id']}{demo_tag}")]
        ch = [by_id[i] for i in rep["challenger_ids"]]
        if len(ch) > 1:
            plans.append(("challenger", ch, f"Challenger: {base['version_number']} + {len(ch)} non-overlapping "
                                            f"qualifying rules{demo_tag}"))
        else:
            self.step("Challenger version not created: only one non-overlapping qualifying rule "
                      "(it would be identical to the proposed version)", steps, t0)

        created, reused, results = [], [], []
        for label, cands, desc in plans:
            rules = build_policy(base_rules, cands, rep)
            checks = verify_engine_matches_analysis(rules, cands, scores)
            self.step(f"{label}: engine reconciliation OK for {[c['rule_code'] for c in checks]}", steps, t0)
            evidence = {"analysis_run_id": rep["run_id"], "model_id": rep["model_id"], "cohort": rep["cohort"],
                        "profile": rep["profile"], "candidate_ids": [c["candidate_id"] for c in cands],
                        "engine_reconciliation": checks, "thresholds": rep["thresholds"][rep["profile"]]}
            try:
                v, is_new = create_version(rules, base["version_number"], label, rep["profile"], actor, basis, desc,
                                           evidence, ctx.get("run_id"))
            except VersionError as exc:
                raise AgentError(str(exc)) from exc
            (created if is_new else reused).append(v["version_number"])
            self.step(f"{label}: {'created' if is_new else 'reused existing'} {v['version_number']} ({v['status']})",
                      steps, t0)
            results.append({"label": label, "version": v["version_number"], "status": v["status"], "new": is_new,
                            "new_rules": [r["rule_code"] for r in v["rules"] if r["parent_rule"]]})

        ctx.update(draft_versions=[r["version"] for r in results])
        findings = [f"{r['label'].title()} {r['version']} ({r['status']}): adds {', '.join(r['new_rules'])}"
                    + ("" if r["new"] else " – identical version already existed, not duplicated") + "."
                    for r in results]
        findings.append("New versions are Drafts. Submission, approval and deployment require a named human user.")
        return AgentResult(status="SUCCESS", output={
            "decision": "RECOMMEND", "baseline_version": base["version_number"], "profile": rep["profile"],
            "created": created, "reused": reused, "versions": results, "processing_log": steps}, findings=findings)
