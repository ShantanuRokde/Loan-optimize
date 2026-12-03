"""Shared API helpers: actor resolution, report access, job launching."""
from __future__ import annotations

from fastapi import HTTPException

from agents.base import load_report
from agents.orchestrator import get_orchestrator
from backend.config import get_config

REPORT_SOURCES = {
    "data_quality_report": "Data Intelligence Agent",
    "portfolio_summary": "Portfolio Monitoring Agent",
    "cohort_analysis": "Cohort Analysis Agent",
    "risk_discovery": "Risk Discovery & ML Agent",
    "policy_optimization": "Policy Optimization Agent",
    "backtesting": "Policy Backtesting Agent",
    "refresh_summary": "complete loan policy refresh",
}


def actor_of(actor: str | None) -> str:
    return (actor or "").strip() or get_config().default_actor


def require_report(name: str) -> dict:
    rep = load_report(name)
    if rep is None:
        raise HTTPException(404, f"No {name.replace('_', ' ')} yet – run the {REPORT_SOURCES.get(name, 'relevant agent')} first.")
    return rep


def run_or_start(agent: str, params: dict, actor: str, wait: bool) -> dict:
    """Run an agent synchronously (wait=True) or as a background job."""
    orch = get_orchestrator()
    if wait:
        res = orch.run_agent(agent, params, actor)
        return {"mode": "sync", "agent": agent, **res.to_dict()}
    job = orch.start_agent_job(agent, params, actor)
    return {"mode": "background", "agent": agent, "job_id": job, "status": "RUNNING"}
