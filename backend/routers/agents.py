"""/api/agents – agent registry and live status, individual runs, the complete
loan policy refresh, jobs and execution logs."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from agents.orchestrator import REFRESH_STAGES, get_orchestrator
from backend.config import get_config
from backend.dependencies import actor_of, run_or_start
from backend.schemas import RefreshRequest, RunAgentRequest
from database import repository as repo
from utils.helpers import to_jsonable

router = APIRouter(prefix="/api/agents", tags=["agents"])


@router.get("")
def agents():
    o = get_orchestrator()
    return {"busy": o.busy(), "agents": to_jsonable(o.agent_info()),
            "refresh_stages": [{"index": i + 1, "key": k, "title": t} for i, (k, t) in enumerate(REFRESH_STAGES)]}


@router.get("/logs")
def logs(agent_name: str | None = None, run_id: str | None = None, limit: int = Query(200, ge=1, le=2000)):
    return {"logs": repo.list_agent_logs(limit, agent_name, run_id)}


@router.get("/jobs/{job_id}")
def job(job_id: str):
    j = get_orchestrator().jobs.get(job_id)
    if j is None:
        raise HTTPException(404, f"Job {job_id} not found")
    return to_jsonable(j)


@router.post("/refresh")
def refresh(req: RefreshRequest):
    profile = req.profile
    if profile and profile not in get_config().thresholds:
        raise HTTPException(422, f"Unknown profile '{profile}'")
    o = get_orchestrator()
    actor = actor_of(req.actor)
    if req.wait:
        return o.run_refresh(actor, profile)
    run_id = o.start_refresh_job(actor, profile)
    return {"mode": "background", "run_id": run_id, "status": "RUNNING"}


@router.get("/refresh")
def refresh_history(limit: int = Query(50, ge=1, le=500)):
    return {"runs": repo.list_refresh_runs(limit)}


@router.get("/refresh/current")
def refresh_current():
    """Live progress of the running (or most recent) refresh in this server process."""
    st = get_orchestrator().refresh_state
    if st is None:
        runs = repo.list_refresh_runs(1)
        if not runs:
            raise HTTPException(404, "No refresh has been run yet")
        r = runs[0]
        return {"run_id": r["run_id"], "status": r["status"], "triggered_by": r["triggered_by"],
                "started_at": r["started_at"], "finished_at": r["finished_at"], "stages": r["stages_json"],
                "summary": r["summary_json"]}
    return to_jsonable(st)


@router.get("/refresh/{run_id}")
def refresh_run(run_id: str):
    r = repo.get_refresh_run(run_id)
    if r is None:
        raise HTTPException(404, f"Refresh run {run_id} not found")
    st = get_orchestrator().refresh_state
    if st and st["run_id"] == run_id and st["status"] == "RUNNING":
        return to_jsonable(st)
    return {"run_id": r["run_id"], "status": r["status"], "triggered_by": r["triggered_by"],
            "started_at": r["started_at"], "finished_at": r["finished_at"], "stages": r["stages_json"],
            "summary": r["summary_json"], "error": r["error"]}


@router.post("/{name}/run")
def run_agent(name: str, req: RunAgentRequest):
    if name not in get_orchestrator().agents:
        raise HTTPException(404, f"Unknown agent '{name}'")
    return run_or_start(name, req.params, actor_of(req.actor), req.wait)
