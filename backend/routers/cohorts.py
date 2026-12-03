"""/api/cohorts – 9 DPD cohorts, maturity, control limits, ranking (Agent 3)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.dependencies import actor_of, require_report, run_or_start
from backend.schemas import CohortSelectRequest

router = APIRouter(prefix="/api/cohorts", tags=["cohorts"])


@router.get("")
def cohorts():
    return require_report("cohort_analysis")


@router.get("/{code}")
def cohort(code: str):
    rep = require_report("cohort_analysis")
    code = code.upper()
    if code not in rep["quarter_tables"]:
        raise HTTPException(404, f"Unknown cohort '{code}'. Available: {sorted(rep['quarter_tables'])}")
    return {"cohort": code, "definition": rep["definitions"].get(code) if isinstance(rep["definitions"], dict) else
            next((d for d in rep["definitions"] if d.get("cohort") == code), None),
            "quarters": rep["quarter_tables"][code],
            "ranking": next((r for r in rep["ranking"] if r["cohort"] == code), None),
            "is_selected": rep["selection"]["cohort"] == code, "observation_cutoff": rep["observation_cutoff"]}


@router.post("/select")
def select(req: CohortSelectRequest):
    """Re-run cohort analysis with a manual cohort (or null for automatic selection)."""
    params = {"cohort": req.cohort, "sd_level": req.sd_level}
    return run_or_start("cohort_analysis", {k: v for k, v in params.items() if v is not None}, actor_of(req.actor), True)
