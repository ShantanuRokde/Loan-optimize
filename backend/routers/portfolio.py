"""/api/portfolio – portfolio and delinquency KPIs (Agent 2 output)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.dependencies import actor_of, require_report, run_or_start
from backend.schemas import RunAgentRequest

router = APIRouter(prefix="/api/portfolio", tags=["portfolio"])


@router.get("/summary")
def summary():
    return require_report("portfolio_summary")


@router.get("/breakdown/{dimension}")
def breakdown(dimension: str):
    rep = require_report("portfolio_summary")
    b = rep.get("breakdowns", {})
    if dimension not in b:
        raise HTTPException(404, f"Unknown dimension '{dimension}'. Available: {sorted(b)}")
    return {"dimension": dimension, "rows": b[dimension]}


@router.post("/run")
def run(req: RunAgentRequest):
    return run_or_start("portfolio_monitoring", req.params, actor_of(req.actor), req.wait)
