"""/api/data – source files, data quality, exceptions, loan drill-down."""
from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException, Query

from agents.data_agent import BUILD_META, get_processed_datasets
from agents.base import AgentError
from backend.config import get_config
from backend.dependencies import actor_of, require_report, run_or_start
from backend.schemas import RunAgentRequest
from database import repository as repo
from utils.helpers import to_jsonable

router = APIRouter(prefix="/api/data", tags=["data"])


def _datasets():
    try:
        return get_processed_datasets()
    except AgentError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.get("/status")
def status():
    cfg = get_config()
    files = {k: {"path": str(p), "exists": p.exists(), "size_bytes": p.stat().st_size if p.exists() else None}
             for k, p in cfg.source_files().items()}
    meta_p = cfg.processed_dir / BUILD_META
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else None
    return to_jsonable({"source_files": files, "build": meta, "last_load": repo.latest_source_datasets()})


@router.get("/quality-report")
def quality_report():
    return require_report("data_quality_report")


@router.get("/exceptions")
def exceptions(severity: str | None = None, dataset: str | None = None, check_name: str | None = None,
               loan_account_no: str | None = None, limit: int = Query(200, ge=1, le=5000), offset: int = Query(0, ge=0)):
    df = repo.get_dq_logs(severity=severity, dataset=dataset, check_name=check_name, limit=100_000)
    if df.empty:
        return {"total": 0, "rows": [], "facets": {}}
    if loan_account_no:
        df = df[df["loan_account_no"].astype(str).str.contains(loan_account_no.strip(), case=False, na=False)]
    facets = {c: df[c].value_counts().to_dict() for c in ("severity", "dataset", "check_name")}
    return to_jsonable({"total": len(df), "facets": facets, "rows": df.iloc[offset:offset + limit]})


@router.get("/loans")
def loans(search: str | None = None, quarter: str | None = None, loan_type: str | None = None,
          eligible_only: bool = False, limit: int = Query(100, ge=1, le=2000), offset: int = Query(0, ge=0)):
    lm = _datasets().loan_master
    if search:
        lm = lm[lm["loan_account_no"].astype(str).str.contains(search.strip(), case=False, na=False)]
    if quarter:
        lm = lm[lm["disbursal_quarter"] == quarter]
    if loan_type:
        lm = lm[lm["loan_type"] == loan_type]
    if eligible_only and "is_analytic_eligible" in lm:
        lm = lm[lm["is_analytic_eligible"].astype(bool)]
    return to_jsonable({"total": len(lm), "rows": lm.iloc[offset:offset + limit]})


@router.get("/loans/{loan_account_no}")
def loan_detail(loan_account_no: str):
    ads = _datasets()
    lm = ads.loan_master[ads.loan_master["loan_account_no"].astype(str) == loan_account_no]
    if lm.empty:
        raise HTTPException(404, f"Loan {loan_account_no} not found")
    rh = ads.repayment_history[ads.repayment_history["loan_account_no"].astype(str) == loan_account_no]
    dq = repo.get_dq_logs(limit=100_000)
    dq = dq[dq["loan_account_no"].astype(str) == loan_account_no] if not dq.empty else dq
    return to_jsonable({"loan": lm.iloc[0].to_dict(), "repayments": rh.sort_values("due_month"),
                        "exceptions": dq, "policy_decisions": repo.get_policy_decisions(loan_account_no=loan_account_no)})


@router.post("/run")
def run(req: RunAgentRequest):
    return run_or_start("data_intelligence", req.params, actor_of(req.actor), req.wait)
