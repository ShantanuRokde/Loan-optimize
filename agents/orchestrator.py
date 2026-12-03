"""Agent Orchestrator – registers the seven agents, runs one agent or the complete
loan policy refresh, tracks live status and keeps the execution history.

Complete refresh (13 stages, each calling real Python functions):
  1  Validate source datasets               DataIntelligenceAgent (+ PortfolioMonitoringAgent)
  2  Identify the weakest eligible cohort   CohortAnalysisAgent
  3  Check whether the model needs retraining   training_plan() / model registry
  4  Retrain the decision tree if required  RiskDiscoveryAgent (reuses the model when unchanged)
  5  Identify weak customer segments        weak_segments() on the risk report
  6  Compare segments with the approved policy  PolicyOptimizationAgent
  7  Generate qualifying policy rules       qualification-gate results (or NO CHANGE)
  8  Create a new draft policy version      PolicyManagementAgent (content-hash idempotent)
  9  Execute the policy on all eligible loans   rules-engine replay (baseline + drafts)
  10 Compare engine vs analytical results   backtesting.validation.reconcile()
  11 Backtest the proposed policy           PolicyBacktestingAgent (held-out = primary)
  12 Create an approval request             approval_workflow.submit() – never approve/deploy
  13 Generate an execution summary          refresh_summary report + refresh_runs row

Safety:
* only one state-changing job runs at a time (OrchestratorBusy otherwise);
* after a failed stage every later write stage is skipped; the deployed /
  approved policy is never modified by a refresh; the error is logged and an
  execution summary is still produced;
* unexpected crashes of retry-safe agents are retried once; expected failures
  (AgentError) are not retried;
* idempotent: same data + same deployed policy → the existing draft is reused
  and no new version or rule is created.
"""
from __future__ import annotations

import threading
import time
import traceback
from typing import Any, Callable

from agents.backtesting_agent import PolicyBacktestingAgent, run_replay
from agents.base import AgentResult, BaseAgent, load_report, save_report
from agents.cohort_agent import CohortAnalysisAgent
from agents.data_agent import DataIntelligenceAgent
from agents.policy_management_agent import PolicyManagementAgent
from agents.policy_optimization_agent import PolicyOptimizationAgent
from agents.portfolio_agent import PortfolioMonitoringAgent
from agents.risk_discovery_agent import RiskDiscoveryAgent, load_scores, training_plan
from backtesting.validation import reconcile
from database import repository as repo
from policy import approval_workflow as wf
from policy.policy_versioning import deployed_version, get_version
from utils.helpers import new_run_id, to_jsonable, utcnow
from utils.logging_config import get_logger

log = get_logger("orchestrator")

AGENT_CLASSES: list[type[BaseAgent]] = [
    DataIntelligenceAgent, PortfolioMonitoringAgent, CohortAnalysisAgent, RiskDiscoveryAgent,
    PolicyOptimizationAgent, PolicyManagementAgent, PolicyBacktestingAgent,
]

REFRESH_STAGES = [
    ("validate_data", "Validate source datasets"),
    ("weakest_cohort", "Identify the weakest eligible cohort"),
    ("retrain_check", "Check whether the registered model needs retraining"),
    ("train_model", "Retrain the decision tree if required"),
    ("weak_segments", "Identify weak customer segments"),
    ("policy_comparison", "Compare segments against the currently approved policy"),
    ("qualifying_rules", "Generate qualifying policy rules"),
    ("create_draft", "Create a new draft policy version"),
    ("execute_policy", "Execute the policy on all eligible loans"),
    ("reconcile", "Compare decision engine results against analytical results"),
    ("backtest", "Backtest the proposed policy"),
    ("approval_request", "Create an approval request"),
    ("summary", "Generate an execution summary"),
]


class OrchestratorBusy(RuntimeError):
    """Another state-changing job is already running."""


class StageFailed(RuntimeError):
    pass


class StageNoChange(Exception):
    """Raised by a stage to signal that no rule qualified (stop creating versions)."""

    def __init__(self, message: str, detail: dict | None = None):
        super().__init__(message)
        self.detail = detail or {}


def weak_segments(risk_report: dict, min_lift: float = 1.5) -> list[dict]:
    """Segments whose training default rate is at least `min_lift` × the overall
    training rate, with their held-out confirmation."""
    out = []
    for s in risk_report["segments"]:
        lt = s.get("lift_train")
        if lt is not None and lt >= min_lift:
            out.append({"segment_id": s["segment_id"], "path_text": s["path_text"],
                        "train_loans": s["train"]["loans"], "train_rate": s["train"]["default_rate"],
                        "validation_loans": s["validation"]["loans"], "validation_rate": s["validation"]["default_rate"],
                        "lift_train": lt, "lift_valid": s.get("lift_valid"),
                        "confirmed_on_holdout": bool(s.get("lift_valid") and s["lift_valid"] > 1)})
    return sorted(out, key=lambda x: -x["lift_train"])


class Orchestrator:
    def __init__(self) -> None:
        self.agents: dict[str, BaseAgent] = {cls.name: cls() for cls in AGENT_CLASSES}
        self._busy = threading.Lock()
        self._state_lock = threading.Lock()
        self.status: dict[str, dict] = {n: {"status": "IDLE", "current_operation": None, "started_at": None}
                                        for n in self.agents}
        self.jobs: dict[str, dict] = {}
        self.refresh_state: dict | None = None

    # ------------------------------------------------------------ registry
    def agent_info(self) -> list[dict]:
        out = []
        for name, a in self.agents.items():
            last = repo.list_agent_logs(limit=1, agent_name=name)
            st = self.status[name]
            live = st["status"] == "RUNNING"
            out.append({
                "name": name, "title": a.title, "description": a.description, "writes_state": a.writes_state,
                "retry_safe": a.retry_safe, "status": "RUNNING" if live else (last[0]["status"] if last else "NEVER_RUN"),
                "current_operation": a.current_operation if live else (last[0]["operation"] if last else None),
                "last_run": last[0] if last else None,
            })
        return out

    def busy(self) -> bool:
        return self._busy.locked()

    # ------------------------------------------------------- single agent
    def _run_agent(self, name: str, ctx: dict, params: dict | None = None, max_retries: int = 1) -> AgentResult:
        if name not in self.agents:
            raise KeyError(f"Unknown agent '{name}'. Available: {list(self.agents)}")
        agent = self.agents[name]
        with self._state_lock:
            self.status[name] = {"status": "RUNNING", "current_operation": "starting", "started_at": utcnow()}
        try:
            attempts = 1 + (max_retries if agent.retry_safe else 0)
            res = None
            for attempt in range(1, attempts + 1):
                res = agent.run(ctx, run_id=ctx.get("run_id"), attempt=attempt, **(params or {}))
                if res.ok or not res.retryable:
                    break
                log.warning("Agent %s crashed (attempt %d/%d) – retrying", name, attempt, attempts)
            assert res is not None
            return res
        finally:
            with self._state_lock:
                self.status[name] = {"status": "IDLE", "current_operation": None, "started_at": None}

    def run_agent(self, name: str, params: dict | None = None, actor: str = "system") -> AgentResult:
        if not self._busy.acquire(blocking=False):
            raise OrchestratorBusy("Another agent or refresh is running – try again when it finishes")
        try:
            return self._run_locked_agent(name, params, actor)
        finally:
            self._busy.release()

    def _run_locked_agent(self, name: str, params: dict | None, actor: str) -> AgentResult:
        ctx = {"run_id": new_run_id(name), "actor": actor}
        repo.write_audit("AGENT_RUN_REQUESTED", actor, "agent", name, {"params": params or {}}, ctx["run_id"])
        return self._run_agent(name, ctx, params)

    # ------------------------------------------------------- background jobs
    def start_job(self, kind: str, fn: Callable[[], Any], job_id: str | None = None) -> str:
        """Run fn in a daemon thread while holding the single write lock."""
        if not self._busy.acquire(blocking=False):
            raise OrchestratorBusy("Another agent or refresh is running – try again when it finishes")
        job_id = job_id or new_run_id(kind)
        self.jobs[job_id] = {"job_id": job_id, "kind": kind, "status": "RUNNING", "started_at": utcnow(),
                             "finished_at": None, "result": None, "error": None}

        def work():
            try:
                r = fn()
                self.jobs[job_id].update(status="COMPLETED", result=to_jsonable(r.to_dict() if hasattr(r, "to_dict") else r))
            except Exception as exc:  # recorded, never raised into the thread pool
                log.exception("job %s failed", job_id)
                self.jobs[job_id].update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
            finally:
                self.jobs[job_id]["finished_at"] = utcnow()
                self._busy.release()

        threading.Thread(target=work, name=job_id, daemon=True).start()
        return job_id

    def start_agent_job(self, name: str, params: dict | None = None, actor: str = "system") -> str:
        if name not in self.agents:
            raise KeyError(f"Unknown agent '{name}'")
        return self.start_job(f"agent_{name}", lambda: self._run_locked_agent(name, params, actor))

    def start_refresh_job(self, actor: str = "system", profile: str | None = None) -> str:
        run_id = new_run_id("refresh")
        return self.start_job("refresh", lambda: self._refresh(run_id, actor, profile), job_id=run_id)

    # ------------------------------------------------------------ refresh
    def run_refresh(self, actor: str = "system", profile: str | None = None) -> dict:
        if not self._busy.acquire(blocking=False):
            raise OrchestratorBusy("Another agent or refresh is running – try again when it finishes")
        try:
            return self._refresh(new_run_id("refresh"), actor, profile)
        finally:
            self._busy.release()

    def _refresh(self, run_id: str, actor: str, profile: str | None) -> dict:
        stages = [{"index": i + 1, "key": k, "title": t, "status": "PENDING", "message": None, "detail": None,
                   "duration_ms": None, "agent_log_ids": []} for i, (k, t) in enumerate(REFRESH_STAGES)]
        state = {"run_id": run_id, "status": "RUNNING", "triggered_by": actor, "profile": profile,
                 "started_at": utcnow(), "finished_at": None, "stages": stages, "summary": None}
        self.refresh_state = state
        repo.start_refresh_run(run_id, actor, stages)
        repo.write_audit("REFRESH_STARTED", actor, "refresh", run_id, {"profile": profile}, run_id)
        ctx: dict = {"run_id": run_id, "actor": actor}
        base = deployed_version()
        repo.update_refresh_run(run_id, base_policy_version=base["version_number"] if base else None)
        stop_reason: str | None = None       # set after a failure -> later stages skipped
        no_change: str | None = None         # set when no rule qualifies -> version stages skipped

        handlers = {k: getattr(self, f"_stage_{k}") for k, _ in REFRESH_STAGES}
        for st in stages:
            key = st["key"]
            if key != "summary":
                if stop_reason:
                    st.update(status="SKIPPED", message=f"Skipped – {stop_reason}")
                    continue
                if no_change and key in ("create_draft", "execute_policy", "reconcile", "backtest", "approval_request"):
                    st.update(status="SKIPPED", message="Skipped – NO CHANGE: no rule qualified, no version created")
                    continue
            st["status"] = "RUNNING"
            t0 = time.perf_counter()
            try:
                if key == "summary":
                    msg, detail = self._stage_summary(ctx, state, stop_reason, no_change)
                else:
                    msg, detail = handlers[key](ctx, st, profile)
                st.update(status="SUCCESS", message=msg, detail=to_jsonable(detail))
            except StageNoChange as nc:
                no_change = str(nc)
                st.update(status="NO_CHANGE", message=str(nc), detail=to_jsonable(nc.detail))
            except Exception as exc:
                tb = traceback.format_exc(limit=5)
                log.error("Refresh %s stage %s failed: %s", run_id, key, exc)
                st.update(status="FAILED", message=str(exc), detail={"traceback": tb})
                stop_reason = f"stage {st['index']} ({st['title']}) failed"
                if key == "summary":
                    break
            st["duration_ms"] = int((time.perf_counter() - t0) * 1000)
            repo.update_refresh_run(run_id, stages_json=stages)

        status = "FAILED" if stop_reason else ("NO_CHANGE" if no_change else "COMPLETED")
        state.update(status=status, finished_at=utcnow())
        summ = state.get("summary") or {}
        repo.update_refresh_run(run_id, status=status, finished_at=utcnow(), stages_json=stages,
                                summary_json=summ, error=stop_reason, data_hash=ctx.get("data_hash"),
                                created_policy_version=summ.get("new_version"))
        repo.write_audit("REFRESH_FAILED" if stop_reason else "REFRESH_COMPLETED", actor, "refresh", run_id,
                         {"status": status, "error": stop_reason, "new_version": summ.get("new_version")}, run_id)
        return to_jsonable(state)

    # --------------------------------------------------------------- stages
    def _agent_stage(self, name: str, ctx: dict, st: dict, params: dict | None = None) -> AgentResult:
        res = self._run_agent(name, ctx, params)
        st["agent_log_ids"].append(res.log_id)
        if not res.ok:
            raise StageFailed(f"{self.agents[name].title} failed: {(res.error or '').splitlines()[0] if res.error else 'unknown error'}")
        return res

    def _stage_validate_data(self, ctx, st, profile):
        r = self._agent_stage("data_intelligence", ctx, st)
        if r.output.get("status") == "FAIL":
            raise StageFailed("Source data validation FAILED – see the data quality report")
        p = self._agent_stage("portfolio_monitoring", ctx, st)
        ctx["data_hash"] = r.output.get("data_hash")
        return (f"Validation {r.output.get('status')}; data hash {str(r.output.get('data_hash'))[:12]}; portfolio KPIs refreshed",
                {"data": r.output, "portfolio_findings": p.findings[:3]})

    def _stage_weakest_cohort(self, ctx, st, profile):
        r = self._agent_stage("cohort_analysis", ctx, st)
        o = r.output
        return (f"Selected {o['selected_cohort']} ({o['selection_mode']}); weakest quarter {o['weakest_quarter']}",
                o)

    def _stage_retrain_check(self, ctx, st, profile):
        plan = training_plan(ctx)
        ctx["_training_plan"] = plan
        return (("Retraining required: " if plan["retrain"] else "Registered model can be reused: ") + plan["reason"],
                {"cohort": plan["cohort"], "model_id": plan["model_id"], "retrain": plan["retrain"],
                 "reason": plan["reason"], "train_quarters": plan["md"].train_quarters,
                 "validation_quarters": plan["md"].valid_quarters, "params": plan["params"]})

    def _stage_train_model(self, ctx, st, profile):
        r = self._agent_stage("risk_discovery", ctx, st)
        o = r.output
        auc = o.get("validation_auc")
        return ((f"{'Trained' if o['retrained'] else 'Reused'} {o['model_id']}; held-out AUC "
                 + ("n/a" if auc is None else f"{auc:.3f}")), o)

    def _stage_weak_segments(self, ctx, st, profile):
        rep = load_report("risk_discovery")
        if not rep or rep.get("model_id") != ctx.get("model_id"):
            raise StageFailed("Risk discovery report missing or stale")
        ws = weak_segments(rep)
        conf = sum(w["confirmed_on_holdout"] for w in ws)
        return (f"{len(ws)} segment(s) with ≥ 1.5× the training default rate; {conf} confirmed on the held-out quarter",
                {"weak_segments": ws, "overall_train_rate": rep["overall_train_default_rate"]})

    def _stage_policy_comparison(self, ctx, st, profile):
        r = self._agent_stage("policy_optimization", ctx, st, {"profile": profile} if profile else None)
        rep = load_report("policy_optimization")
        leaks = [m for m in rep["leakage_matrix"] if m["leakage_signal"]]
        return (f"{len(rep['leakage_matrix'])} segment × rule cells against {rep['baseline_version']}; "
                f"{len(leaks)} show higher risk than their standard-track parent rule",
                {"baseline_version": rep["baseline_version"], "parent_rules": rep["parent_rules"],
                 "leakage_cells": len(leaks), "agent_status": r.status})

    def _stage_qualifying_rules(self, ctx, st, profile):
        rep = load_report("policy_optimization")
        detail = {"decision": rep["decision"], "profile": rep["profile"], "candidates": len(rep["candidates"]),
                  "qualified": rep["qualified_ids"], "recommended": rep["recommended_id"],
                  "challenger_set": rep["challenger_ids"], "explanation": rep["explanation"]}
        if rep["decision"] != "RECOMMEND":
            raise StageNoChange(rep["explanation"], detail)
        return (f"{len(rep['qualified_ids'])} of {len(rep['candidates'])} candidate rules qualify "
                f"({rep['profile']} profile); recommended {rep['recommended_id']}", detail)

    def _stage_create_draft(self, ctx, st, profile):
        r = self._agent_stage("policy_management", ctx, st)
        o = r.output
        ctx["new_version_created"] = bool(o.get("created"))
        if o.get("created"):
            msg = f"Created draft version(s) {o['created']}"
        else:
            msg = f"No new version: identical version(s) {o['reused']} already exist (idempotent rerun)"
        return msg, o

    def _stage_execute_policy(self, ctx, st, profile):
        base = deployed_version()
        drafts = ctx.get("draft_versions") or []
        model_id = ctx.get("model_id")
        scores = load_scores(model_id)
        dec, versions = run_replay(scores, base["version_number"], drafts)
        ctx["_replay"] = {"labels": [base["version_number"]] + drafts, "model_id": model_id, "dec": dec,
                          "versions": versions}
        counts = {vn: dec[f"{vn}__rule"].value_counts().to_dict() for vn in versions}
        return (f"{len(dec):,} loans decided under {list(versions)}", {"rule_counts": counts})

    def _stage_reconcile(self, ctx, st, profile):
        rp = ctx["_replay"]
        rec = reconcile(rp["dec"], rp["labels"][0], rp["versions"])
        if not rec["passed"]:
            raise StageFailed("Engine output does not match the analytical results: " +
                              "; ".join(c["detail"] for c in rec["checks"] if not c["passed"]))
        return f"All {len(rec['checks'])} reconciliation checks passed", rec

    def _stage_backtest(self, ctx, st, profile):
        r = self._agent_stage("policy_backtesting", ctx, st, {"versions": ctx.get("draft_versions")})
        return " | ".join(f["verdict"]["text"] for f in ctx.get("backtest_results", [])) or r.findings[-1], r.output

    def _stage_approval_request(self, ctx, st, profile):
        drafts = ctx.get("draft_versions") or []
        if not drafts:
            return "No draft to submit", {}
        vn = drafts[0]                 # the proposed version; challengers stay as drafts for comparison
        v = get_version(vn, with_rules=False)
        actor = ctx.get("actor") or "system"
        if v["status"] in ("Draft", "Returned"):
            wf.submit(vn, actor, f"Approval requested by automated refresh {ctx['run_id']}")
            return f"{vn} submitted for review (Review Pending). Approval and deployment require a named human user.", \
                {"version": vn, "status": "Review Pending"}
        return f"{vn} is already '{v['status']}' – no new approval request created", {"version": vn, "status": v["status"]}

    def _stage_summary(self, ctx, state, stop_reason, no_change):
        base = deployed_version()
        drafts = ctx.get("draft_versions") or []
        new_created = bool(ctx.get("new_version_created"))
        if stop_reason:
            headline = (f"FAILED – {stop_reason}. No further changes were written; the deployed policy "
                        f"{base['version_number'] if base else 'n/a'} is unchanged.")
        elif no_change:
            headline = f"NO CHANGE – {no_change}"
        elif new_created:
            headline = f"New draft {drafts[0]} created and submitted for human approval."
        else:
            headline = (f"No new version – the same data and approved policy produce existing version(s) {drafts}; "
                        "nothing was duplicated.")
        summary = {
            "run_id": ctx["run_id"], "headline": headline, "deployed_version": base["version_number"] if base else None,
            "new_version": drafts[0] if new_created and drafts else None, "draft_versions": drafts,
            "new_version_created": new_created, "no_change": bool(no_change), "failed": bool(stop_reason),
            "selected_cohort": ctx.get("selected_cohort"), "model_id": ctx.get("model_id"),
            "data_hash": ctx.get("data_hash"), "backtest": ctx.get("backtest_results"),
            "stages": [{"index": s["index"], "title": s["title"], "status": s["status"], "message": s["message"],
                        "duration_ms": s["duration_ms"]} for s in state["stages"] if s["key"] != "summary"],
            "generated_at": utcnow(),
        }
        state["summary"] = summary
        save_report("refresh_summary", summary)
        return headline, summary


_orchestrator: Orchestrator | None = None
_olock = threading.Lock()


def get_orchestrator() -> Orchestrator:
    global _orchestrator
    with _olock:
        if _orchestrator is None:
            _orchestrator = Orchestrator()
        return _orchestrator
