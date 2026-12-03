"""/api/policies – leakage analysis, versions, rules, diff, approval workflow, decisions."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.dependencies import actor_of, require_report, run_or_start
from backend.schemas import DecideRequest, RulesUpdate, RunAgentRequest, WorkflowAction
from policy import approval_workflow as wf
from policy import policy_versioning as pv
from policy.rules_engine import Rule, decide

router = APIRouter(prefix="/api/policies", tags=["policies"])


def _version(vn: str) -> dict:
    v = pv.get_version(vn)
    if v is None:
        raise HTTPException(404, f"Policy version {vn} not found")
    v["available_actions"] = wf.available_actions(v["status"])
    return v


@router.get("")
def versions():
    vs = pv.list_versions(with_rules=True)
    for v in vs:
        v["available_actions"] = wf.available_actions(v["status"])
    dep = pv.deployed_version()
    return {"deployed_version": dep["version_number"] if dep else None, "versions": vs}


@router.get("/deployed")
def deployed():
    v = pv.deployed_version()
    if v is None:
        raise HTTPException(404, "No deployed policy version")
    return v


@router.get("/leakage")
def leakage():
    return require_report("policy_optimization")


@router.get("/history")
def all_history(limit: int = 500):
    return {"history": wf.history(limit=limit)}


@router.post("/optimize")
def optimize(req: RunAgentRequest):
    return run_or_start("policy_optimization", req.params, actor_of(req.actor), req.wait)


@router.post("/generate")
def generate(req: RunAgentRequest):
    """Create Draft version(s) from the latest qualified rules (never deploys)."""
    return run_or_start("policy_management", {"action": "generate"}, actor_of(req.actor), req.wait)


@router.post("/decide")
def decide_application(req: DecideRequest):
    vn = req.version or (pv.deployed_version() or {}).get("version_number")
    if not vn:
        raise HTTPException(404, "No deployed policy version")
    return decide(req.application, pv.get_rules(vn), vn)


@router.get("/{a}/diff/{b}")
def diff(a: str, b: str):
    _version(a), _version(b)
    return pv.diff_versions(a, b)


@router.get("/{vn}")
def version(vn: str):
    return _version(vn)


@router.get("/{vn}/history")
def history(vn: str):
    _version(vn)
    return {"version": vn, "history": wf.history(vn)}


@router.put("/{vn}/rules")
def update_rules(vn: str, req: RulesUpdate):
    _version(vn)
    rules = [Rule(rule_code=r.rule_code, execution_order=r.execution_order, conditions=r.conditions,
                  treatment=r.treatment, description=r.description or "", parent_rule=r.parent_rule) for r in req.rules]
    return pv.update_draft(vn, rules, req.actor, req.comments or "")


@router.post("/{vn}/actions/{action}")
def workflow_action(vn: str, action: str, req: WorkflowAction):
    _version(vn)
    return wf.transition(vn, action, req.actor, req.comments)
