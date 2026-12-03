"""FastAPI application: REST API under /api, static HTML/CSS/JS frontend at /.

Run with `python app.py` or `uvicorn backend.main:app --port 8000`.
OpenAPI docs: /docs
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from agents.base import AgentError
from agents.orchestrator import OrchestratorBusy
from backend.config import PROJECT_ROOT
from backend.database import init_db
from backend.routers import agents, backtesting, cohorts, data, models, policies, portfolio, system
from database.models import PolicyImmutableError
from policy.approval_workflow import WorkflowError
from policy.policy_versioning import VersionError, seed_baseline
from policy.rules_engine import RuleValidationError
from utils.constants import APP_NAME
from utils.logging_config import setup_logging

FRONTEND_DIR = PROJECT_ROOT / "frontend"


@asynccontextmanager
async def lifespan(_: FastAPI):
    setup_logging()
    init_db()
    seed_baseline("system")          # v1.0 baseline policy exists from first start
    yield


app = FastAPI(title=APP_NAME, version="1.0.0", lifespan=lifespan,
              description="Credit risk analytics, policy leakage detection, governed policy versioning and backtesting.")


def _err(status: int, exc: Exception, kind: str):
    return JSONResponse(status_code=status, content={"detail": str(exc), "error_type": kind})


@app.exception_handler(OrchestratorBusy)
async def _busy(_: Request, exc: OrchestratorBusy):
    return _err(409, exc, "busy")


@app.exception_handler(WorkflowError)
async def _wf(_: Request, exc: WorkflowError):
    return _err(409, exc, "workflow")


@app.exception_handler(PolicyImmutableError)
async def _immutable(_: Request, exc: PolicyImmutableError):
    return _err(409, exc, "immutable")


@app.exception_handler(RuleValidationError)
async def _rules(_: Request, exc: RuleValidationError):
    return _err(422, exc, "rule_validation")


@app.exception_handler(VersionError)
async def _version(_: Request, exc: VersionError):
    return _err(404 if "not found" in str(exc) else 422, exc, "version")


@app.exception_handler(AgentError)
async def _agent(_: Request, exc: AgentError):
    return _err(409, exc, "agent")


for r in (data.router, portfolio.router, cohorts.router, models.router, policies.router, backtesting.router,
          agents.router, system.router):
    app.include_router(r)

if (FRONTEND_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
else:
    @app.get("/", include_in_schema=False)
    def _root():
        return {"app": APP_NAME, "api_docs": "/docs", "note": "frontend/index.html not found"}
