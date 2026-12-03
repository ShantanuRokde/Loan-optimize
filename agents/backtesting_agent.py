"""Agent 7 – Policy Backtesting Agent.

Replays loans through the deployed (existing) policy and one or more candidate
versions with the production rules engine, then compares decisions with the
actual cohort outcomes.

The **held-out quarter** (never seen by the decision tree) is the primary
evidence. Training-period and all-mature-quarter results are reported for
reference only and are labelled as such.
"""
from __future__ import annotations

import time

import pandas as pd

from agents.base import AgentError, AgentResult, BaseAgent, save_report
from agents.risk_discovery_agent import load_scores
from backtesting.metrics import compare_metrics, comparison_table, policy_metrics
from backtesting.simulator import decisions_long, replay, scope_frame
from backtesting.swap_matrix import audit_trail, quarter_comparison, segment_comparison, swap_matrix
from backtesting.validation import reconcile
from database import repository as repo
from models import model_registry as reg
from policy.policy_versioning import deployed_version, get_rules, get_version, list_versions
from utils.helpers import to_jsonable, utcnow

REPORT_NAME = "backtesting"
CANDIDATE_STATUSES = {"Draft", "Review Pending", "Returned", "Approved", "Deployment Ready"}


def default_candidates(baseline: str, model_id: str | None) -> list[str]:
    """Open versions built on the deployed baseline from the active model's analysis (newest first, max 3)."""
    out = []
    for v in reversed(list_versions()):
        ev = v.get("evidence_json") or {}
        if (v["parent_version"] == baseline and v["status"] in CANDIDATE_STATUSES
                and (model_id is None or ev.get("model_id") in (None, model_id))):
            out.append(v["version_number"])
    return out[:3]


def run_replay(scores: pd.DataFrame, baseline: str, candidates: list[str]):
    versions = {baseline: (baseline, get_rules(baseline))}
    for vn in candidates:
        versions[vn] = (vn, get_rules(vn))
    return replay(scores, versions), versions


def _pct(x):
    return "n/a" if x is None else f"{x:.1%}"


class PolicyBacktestingAgent(BaseAgent):
    name = "policy_backtesting"
    title = "Policy Backtesting Agent"
    description = "Replays held-out loans through existing and proposed policies and compares outcomes."
    writes_state = True
    retry_safe = True

    def execute(self, ctx: dict, versions: list[str] | None = None, persist_decisions: bool = True, **_) -> AgentResult:
        t0 = time.perf_counter()
        steps: list[dict] = []
        base = deployed_version()
        if base is None:
            raise AgentError("No deployed policy to compare against")
        bvn = base["version_number"]
        model = reg.active_model()
        if model is None:
            raise AgentError("No active risk model – run the Risk Discovery Agent first")
        cands = [v for v in (versions or ctx.get("draft_versions") or default_candidates(bvn, model["model_id"]))
                 if v != bvn]
        for vn in cands:
            if get_version(vn, with_rules=False) is None:
                raise AgentError(f"Policy version {vn} not found")
        scores = load_scores(model["model_id"])

        pre = ctx.get("_replay")
        if pre is not None and pre["labels"] == [bvn] + cands and pre["model_id"] == model["model_id"]:
            dec, vers = pre["dec"], pre["versions"]
            self.step("Reusing decisions replayed in the previous refresh stage", steps, t0)
        else:
            self.step(f"Replaying {len(scores):,} loans through {[bvn] + cands} with the rules engine", steps, t0)
            dec, vers = run_replay(scores, bvn, cands)
        recon = reconcile(dec, bvn, vers)

        if persist_decisions:
            n = repo.replace_policy_decisions(ctx["run_id"], decisions_long(dec, [bvn] + cands))
            self.step(f"Stored {n:,} loan-level decisions (customer audit trail)", steps, t0)

        quarter_split = (scores[scores["split"].isin(["train", "validation"])]
                         .groupby("disbursal_quarter")["split"].first().to_dict())
        hold = scope_frame(dec, "holdout")
        base_metrics = {sc: policy_metrics(scope_frame(dec, sc), bvn) for sc in ("holdout", "train", "all_mature")}
        results, db_rows = [], []
        for vn in cands:
            self.step(f"Computing metrics for {vn} vs {bvn}", steps, t0)
            per_scope = {}
            for sc in ("holdout", "train", "all_mature"):
                b, c = base_metrics[sc], policy_metrics(scope_frame(dec, sc), vn)
                per_scope[sc] = {"existing": b, "new": c, "delta": compare_metrics(b, c),
                                 "comparison_table": comparison_table(b, c)}
                db_rows.append({"run_id": ctx["run_id"], "baseline_version": bvn, "candidate_version": vn,
                                "scope": sc, "cohort": model["cohort"], "metrics": per_scope[sc]})
            quarters = quarter_comparison(dec, bvn, vn, quarter_split)
            for q in quarters:
                db_rows.append({"run_id": ctx["run_id"], "baseline_version": bvn, "candidate_version": vn,
                                "scope": f"quarter:{q['quarter']}", "cohort": model["cohort"],
                                "metrics": {"existing": q["existing"], "new": q["new"], "delta": q["delta"]}})
            v = get_version(vn)
            results.append({
                "version": vn, "label": v["label"], "status": v["status"], "profile": v["profile"],
                "new_rules": [r for r in v["rules"] if r["parent_rule"]],
                "scopes": per_scope, "swap_matrix_holdout": swap_matrix(hold, bvn, vn),
                "swap_matrix_all_mature": swap_matrix(scope_frame(dec, "all_mature"), bvn, vn),
                "quarterly": quarters, "segments_holdout": segment_comparison(hold, bvn, vn),
                "verdict": self._verdict(vn, bvn, per_scope["holdout"]),
            })
        if db_rows:
            repo.add_backtest_results(db_rows)

        trail = audit_trail(dec, [bvn] + cands, changed_only=True)
        payload = {
            "baseline_version": bvn, "candidates": cands, "model_id": model["model_id"], "cohort": model["cohort"],
            "primary_scope": "holdout",
            "holdout_quarters": sorted(q for q, s in quarter_split.items() if s == "validation"),
            "train_quarters": sorted(q for q, s in quarter_split.items() if s == "train"),
            "baseline_metrics": base_metrics, "results": results, "reconciliation": recon,
            "decision_counts": {vn: dec[f"{vn}__rule"].value_counts().to_dict() for vn in [bvn] + cands},
            "changed_decisions": int(len(trail)),
            "audit_trail_sample": to_jsonable(trail.head(500)),
            "definitions": {
                "bad": f"breached the {model['cohort']} threshold within the window (loans with incomplete windows excluded)",
                "flagged": "treatment is Enhanced enquiry checks or Full underwriting review",
                "approval_rate": "share of loans kept on the standard track (standard processing, with or without monitoring)",
            },
            "processing_log": steps, "generated_at": utcnow(), "run_id": ctx["run_id"],
        }
        path = save_report(REPORT_NAME, payload)
        repo.write_audit("POLICY_BACKTESTED", ctx.get("actor", "system"), "policy", ",".join(cands) or bvn,
                         {"baseline": bvn, "candidates": cands,
                          "holdout": {r["version"]: r["scopes"]["holdout"]["delta"] for r in results},
                          "reconciliation_passed": recon["passed"]}, ctx["run_id"])
        ctx.update(backtest_results=[{"version": r["version"], "verdict": r["verdict"]} for r in results],
                   engine_reconciliation=recon)
        findings = [f"Held-out {payload['holdout_quarters']} is the primary evidence; training-period results are reference only.",
                    f"{bvn} on held-out: catches {base_metrics['holdout']['bad_captured']}/{base_metrics['holdout']['bad_loans']} "
                    f"bad loans ({_pct(base_metrics['holdout']['bad_capture_rate'])}), approval rate "
                    f"{_pct(base_metrics['holdout']['approval_rate'])}."]
        findings += [r["verdict"]["text"] for r in results]
        findings.append("Engine vs analysis reconciliation: " + ("PASSED" if recon["passed"] else
                        "FAILED – " + "; ".join(c["detail"] for c in recon["checks"] if not c["passed"])))
        if not cands:
            findings.append("No candidate policy version to backtest – only the deployed baseline was evaluated.")
        return AgentResult(
            status="SUCCESS" if cands else "NO_CHANGE",
            output={"baseline_version": bvn, "candidates": cands, "reconciliation_passed": recon["passed"],
                    "holdout": {r["version"]: r["scopes"]["holdout"]["delta"] for r in results},
                    "changed_decisions": int(len(trail)), "report_file": path, "processing_log": steps},
            findings=findings)

    @staticmethod
    def _verdict(vn: str, bvn: str, h: dict) -> dict:
        b, c, d = h["existing"], h["new"], h["delta"]
        add_bad, add_good = d["additional_bad_captured"], d["additional_good_checked"]
        text = (f"{vn} vs {bvn} on held-out: bad loans caught {b['bad_captured']} → {c['bad_captured']} "
                f"({add_bad:+d}; capture {_pct(b['bad_capture_rate'])} → {_pct(c['bad_capture_rate'])}), "
                f"good customers checked {b['good_checked']} → {c['good_checked']} ({add_good:+d}; FPR "
                f"{_pct(b['false_positive_rate'])} → {_pct(c['false_positive_rate'])}), approval rate "
                f"{_pct(b['approval_rate'])} → {_pct(c['approval_rate'])}.")
        if add_bad > 0:
            ratio = d["good_checked_per_additional_bad"]
            text += f" {ratio:.1f} additional good customers checked per additional bad loan caught."
            outcome = "IMPROVES_CAPTURE"
        elif add_good > 0 or d["additional_enhanced_checks"] > 0:
            text += " No additional bad loans caught on the held-out quarter – extra checks without held-out benefit."
            outcome = "NO_HOLDOUT_BENEFIT"
        else:
            outcome = "NO_DIFFERENCE"
            text += " No change in held-out decisions."
        return {"outcome": outcome, "text": text}
