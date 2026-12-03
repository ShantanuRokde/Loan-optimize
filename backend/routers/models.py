"""/api/models – decision tree, segments, IV/WoE, model registry (Agent 4)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from agents.base import AgentError
from agents.risk_discovery_agent import load_scores
from backend.dependencies import actor_of, require_report, run_or_start
from backend.schemas import TrainRequest
from models import model_registry as reg
from utils.helpers import to_jsonable

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("")
def models(limit: int = Query(50, ge=1, le=500)):
    return {"active": to_jsonable(reg.active_model()), "models": reg.list_models(limit)}


@router.get("/active")
def active():
    return require_report("risk_discovery")


@router.get("/segments")
def segments():
    rep = require_report("risk_discovery")
    return {"model_id": rep["model_id"], "cohort": rep["cohort"], "segments": rep["segments"],
            "overall_train_default_rate": rep["overall_train_default_rate"]}


@router.get("/segments/{segment_id}/loans")
def segment_loans(segment_id: int, split: str | None = None, limit: int = Query(500, ge=1, le=5000),
                  offset: int = Query(0, ge=0)):
    try:
        s = load_scores()
    except AgentError as exc:
        raise HTTPException(404, str(exc)) from exc
    s = s[s["segment_id"] == segment_id]
    if split:
        s = s[s["split"] == split]
    if s.empty and segment_id not in set(load_scores()["segment_id"].dropna().astype(int)):
        raise HTTPException(404, f"Segment {segment_id} not found in the active model")
    s = s.sort_values("probability_of_default", ascending=False)
    return to_jsonable({"segment_id": segment_id, "total": len(s), "defaults": int((s["target"] == 1).sum()),
                        "rows": s.iloc[offset:offset + limit]})


@router.get("/node/{node_id}/loans")
def node_loans(node_id: int, split: str | None = None, limit: int = Query(500, ge=1, le=5000)):
    """Loans passing through any tree node (internal or leaf) – used by the interactive tree."""
    from policy.conditions import conditions_mask

    rep = require_report("risk_discovery")
    node = next((n for n in rep["tree"]["nodes"] if n["node_id"] == node_id), None)
    if node is None:
        raise HTTPException(404, f"Node {node_id} not found")
    s = load_scores(rep["model_id"])
    s = s[s["split"].isin(["train", "validation"])] if split is None else s[s["split"] == split]
    s = s[conditions_mask(s, node["path_conditions"])].sort_values("probability_of_default", ascending=False)
    return to_jsonable({"node": node, "total": len(s), "defaults": int((s["target"] == 1).sum()),
                        "rows": s.head(limit)})


@router.post("/train")
def train(req: TrainRequest):
    params = {k: v for k, v in {"cohort": req.cohort, "max_depth": req.max_depth,
                                "min_samples_leaf": req.min_samples_leaf, "force_retrain": req.force_retrain}.items()
              if v not in (None, False)}
    return run_or_start("risk_discovery", params, actor_of(req.actor), req.wait)
