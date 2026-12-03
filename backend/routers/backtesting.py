"""/api/backtesting – policy backtest results, history, customer-level decisions (Agent 7)."""
from __future__ import annotations

from fastapi import APIRouter, Query

from backend.dependencies import actor_of, require_report, run_or_start
from backend.schemas import BacktestRequest
from database import repository as repo

router = APIRouter(prefix="/api/backtesting", tags=["backtesting"])


@router.get("")
def latest():
    return require_report("backtesting")


@router.get("/history")
def history(candidate_version: str | None = None, scope: str | None = None, limit: int = Query(200, ge=1, le=2000)):
    return {"results": repo.list_backtest_results(limit, candidate_version, scope)}


@router.get("/decisions")
def decisions(version: str | None = None, loan_account_no: str | None = None, limit: int = Query(500, ge=1, le=20000)):
    """Customer-level decision audit trail (latest replay per version)."""
    return {"rows": repo.get_policy_decisions(version, loan_account_no, limit)}


@router.post("/run")
def run(req: BacktestRequest):
    params = {"versions": req.versions} if req.versions else {}
    return run_or_start("policy_backtesting", params, actor_of(req.actor), req.wait)
