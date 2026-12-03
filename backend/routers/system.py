"""/api/health, /api/audit, /api/settings."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from pydantic import ValidationError

from backend.config import AppConfig, get_config, save_config
from backend.database import session_scope
from database import repository as repo
from database.models import ALL_TABLES
from utils.constants import APP_NAME, TREATMENTS

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health():
    from sqlalchemy import text

    with session_scope() as s:
        s.execute(text("SELECT 1"))
    cfg = get_config()
    return {"app": APP_NAME, "status": "ok", "tables": len(ALL_TABLES), "active_profile": cfg.active_profile,
            "llm_provider": cfg.llm.provider,
            "source_files_present": all(p.exists() for p in cfg.source_files().values())}


@router.get("/audit")
def audit(event_type: str | None = None, entity_id: str | None = None, limit: int = Query(500, ge=1, le=5000)):
    return {"events": repo.list_audit(limit, event_type, entity_id)}


@router.get("/settings")
def settings():
    cfg = get_config()
    return {"settings": cfg.model_dump(), "treatments": TREATMENTS,
            "resolved_paths": {"raw_dir": str(cfg.raw_dir), "processed_dir": str(cfg.processed_dir),
                               "reports_dir": str(cfg.reports_dir), "models_dir": str(cfg.models_dir),
                               "database_url": cfg.database_url()}}


@router.put("/settings")
def update_settings(body: dict):
    actor = (body.pop("actor", None) or get_config().default_actor)
    old = get_config().model_dump()
    merged = {**old, **body}
    try:
        cfg = AppConfig.model_validate(merged)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False)) from exc
    cfg = save_config(cfg)
    changed = sorted(k for k in merged if old.get(k) != cfg.model_dump().get(k))
    repo.write_audit("SETTINGS_UPDATED", actor, "settings", None, {"changed_sections": changed})
    return {"settings": cfg.model_dump(), "changed_sections": changed}
