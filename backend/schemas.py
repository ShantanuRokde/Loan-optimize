"""Pydantic request schemas for the REST API (responses are plain JSON dicts
produced by the agents / repositories, already JSON-safe)."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ActorRequest(BaseModel):
    actor: str | None = Field(None, description="User performing the action (defaults to the configured default actor)")


class WorkflowAction(BaseModel):
    actor: str = Field(..., min_length=1, description="Named human user – required for every workflow action")
    comments: str | None = None


class RunAgentRequest(ActorRequest):
    params: dict[str, Any] = Field(default_factory=dict)
    wait: bool = Field(False, description="True = run synchronously and return the result")


class RefreshRequest(ActorRequest):
    profile: str | None = Field(None, description="Qualification profile (production | demo); default = active profile")
    wait: bool = False


class TrainRequest(ActorRequest):
    cohort: str | None = None
    max_depth: int | None = Field(None, ge=1, le=12)
    min_samples_leaf: int | None = Field(None, ge=1)
    force_retrain: bool = False
    wait: bool = False


class CohortSelectRequest(ActorRequest):
    cohort: str | None = Field(None, description="Cohort code (e.g. 30DPD12); null = automatic selection")
    sd_level: int | None = Field(None, ge=1, le=2)


class RuleIn(BaseModel):
    rule_code: str
    execution_order: int
    conditions: list[dict[str, Any]] = Field(default_factory=list)
    treatment: str
    description: str | None = ""
    parent_rule: str | None = None


class RulesUpdate(BaseModel):
    actor: str = Field(..., min_length=1)
    comments: str | None = None
    rules: list[RuleIn]


class DecideRequest(BaseModel):
    application: dict[str, Any]
    version: str | None = Field(None, description="Policy version; default = deployed version")


class BacktestRequest(ActorRequest):
    versions: list[str] | None = None
    wait: bool = False
