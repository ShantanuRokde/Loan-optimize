"""Day 5 tests: orchestrator (retry, busy lock, complete refresh, idempotency,
failure handling) and the REST API."""
from __future__ import annotations

import threading

import pytest

from agents.base import AgentError, AgentResult, BaseAgent


class FlakyAgent(BaseAgent):
    name = "portfolio_monitoring"
    title = "Flaky"
    retry_safe = True

    def __init__(self, crash_times: int, expected_error: bool = False):
        super().__init__()
        self.calls, self.crash_times, self.expected_error = 0, crash_times, expected_error

    def execute(self, ctx, **_):
        self.calls += 1
        if self.calls <= self.crash_times:
            if self.expected_error:
                raise AgentError("expected failure")
            raise RuntimeError("transient crash")
        return AgentResult(status="SUCCESS", output={"calls": self.calls})


def test_retry_only_unexpected_crashes(synthetic_env):
    from agents.orchestrator import Orchestrator
    from database import repository as repo

    o = Orchestrator()
    o.agents["portfolio_monitoring"] = FlakyAgent(crash_times=1)
    r = o.run_agent("portfolio_monitoring")
    assert r.ok and r.output["calls"] == 2
    logs = repo.list_agent_logs(agent_name="portfolio_monitoring")
    assert [l["attempt"] for l in reversed(logs)] == [1, 2] and logs[-1]["status"] == "FAILED"

    o.agents["portfolio_monitoring"] = FlakyAgent(crash_times=1, expected_error=True)
    r = o.run_agent("portfolio_monitoring")
    assert r.status == "FAILED" and o.agents["portfolio_monitoring"].calls == 1     # not retried


def test_busy_lock(synthetic_env):
    from agents.orchestrator import Orchestrator, OrchestratorBusy

    o = Orchestrator()
    gate = threading.Event()
    job = o.start_job("blocker", lambda: gate.wait(5))
    with pytest.raises(OrchestratorBusy):
        o.run_agent("portfolio_monitoring")
    with pytest.raises(OrchestratorBusy):
        o.run_refresh()
    gate.set()
    for _ in range(100):
        if o.jobs[job]["status"] != "RUNNING":
            break
        threading.Event().wait(0.05)
    assert o.jobs[job]["status"] == "COMPLETED" and not o.busy()


def _stage(state, key):
    return next(s for s in state["stages"] if s["key"] == key)


def test_complete_refresh_idempotent_and_failure_preserves_policy(real_env, monkeypatch):
    from agents.orchestrator import Orchestrator
    from database import repository as repo
    from policy import approval_workflow as wf
    from policy import policy_versioning as pv

    o = Orchestrator()
    s1 = o.run_refresh(actor="analyst1")
    assert len(s1["stages"]) == 13 and s1["status"] in ("COMPLETED", "NO_CHANGE")
    assert all(s["status"] in ("SUCCESS", "NO_CHANGE", "SKIPPED") for s in s1["stages"])
    assert pv.deployed_version()["version_number"] == "v1.0"                  # nothing auto-deployed
    n_versions, n_rules = len(pv.list_versions()), sum(len(v["rules"]) for v in pv.list_versions(with_rules=True))
    if s1["status"] == "COMPLETED":
        new = s1["summary"]["new_version"]
        assert pv.get_version(new)["status"] == "Review Pending"
        assert _stage(s1, "reconcile")["status"] == "SUCCESS"
    else:
        assert len(pv.list_versions()) == 1 and _stage(s1, "create_draft")["status"] == "SKIPPED"

    # rerun with the same data and approved policy: no new versions or rules
    s2 = o.run_refresh(actor="analyst1")
    assert s2["status"] == s1["status"]
    assert len(pv.list_versions()) == n_versions
    assert sum(len(v["rules"]) for v in pv.list_versions(with_rules=True)) == n_rules
    assert not s2["summary"]["new_version_created"]
    assert "Registered model can be reused" in _stage(s2, "retrain_check")["message"]
    if s1["status"] == "COMPLETED":
        assert "already" in _stage(s2, "approval_request")["message"]

    # human approval + deployment of the draft, then a refresh that fails mid-way
    if s1["status"] == "COMPLETED":
        vn = s1["summary"]["new_version"]
        wf.approve(vn, "credit_head", "Approved after review")
        wf.mark_deployment_ready(vn, "credit_head")
        wf.deploy(vn, "credit_head")
    deployed_before = pv.deployed_version()["version_number"]

    def boom(self, ctx, st, profile):
        raise RuntimeError("simulated failure in policy comparison")

    monkeypatch.setattr(Orchestrator, "_stage_policy_comparison", boom)
    versions_before = len(pv.list_versions())
    s3 = o.run_refresh(actor="analyst1")
    assert s3["status"] == "FAILED"
    assert _stage(s3, "policy_comparison")["status"] == "FAILED"
    later = [s for s in s3["stages"] if s["index"] > 6 and s["key"] != "summary"]
    assert all(s["status"] == "SKIPPED" for s in later)
    assert _stage(s3, "summary")["status"] == "SUCCESS" and s3["summary"]["failed"]
    assert pv.deployed_version()["version_number"] == deployed_before          # approved policy preserved
    assert len(pv.list_versions()) == versions_before                          # no writes after the error
    run = repo.get_refresh_run(s3["run_id"])
    assert run["status"] == "FAILED" and "policy" in run["error"].lower()
    assert any(a["event_type"] == "REFRESH_FAILED" for a in repo.list_audit())


def test_api_end_to_end(real_env, monkeypatch, tmp_path):
    import agents.orchestrator as orch_mod
    import backend.config as config_mod
    from fastapi.testclient import TestClient

    monkeypatch.setattr(orch_mod, "_orchestrator", None)
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(config_mod, "SETTINGS_FILE", tmp_path / "config" / "settings.json")
    from backend.main import app

    with TestClient(app) as c:
        assert c.get("/api/health").json()["status"] == "ok"
        assert c.get("/api/policies").json()["deployed_version"] == "v1.0"
        assert c.get("/api/portfolio/summary").status_code == 404           # nothing run yet -> clear 404
        r = c.post("/api/agents/refresh", json={"actor": "analyst1", "wait": True}).json()
        assert len(r["stages"]) == 13 and r["status"] in ("COMPLETED", "NO_CHANGE")
        for u in ("/api/data/quality-report", "/api/portfolio/summary", "/api/cohorts", "/api/models/active",
                  "/api/policies/leakage", "/api/agents", "/api/agents/refresh/current", "/api/audit"):
            assert c.get(u).status_code == 200, u
        runs = c.get("/api/agents/refresh").json()["runs"]
        assert runs[0]["run_id"] == r["run_id"]
        d = c.post("/api/policies/decide", json={"application": {"credit_score": 700, "income_band": "<5L",
                                                                 "enquiries_6m": 0}}).json()
        assert d["matched_rule"] == "R3" and d["version"] == "v1.0"
        if r["status"] == "COMPLETED":
            vn = r["summary"]["new_version"]
            assert c.get("/api/backtesting").json()["candidates"] == [vn]
            # agents / system cannot approve; comments required; illegal transitions -> 409
            assert c.post(f"/api/policies/{vn}/actions/approve", json={"actor": "system", "comments": "x"}).status_code == 409
            assert c.post(f"/api/policies/{vn}/actions/deploy", json={"actor": "bob"}).status_code == 409
            ok = c.post(f"/api/policies/{vn}/actions/approve", json={"actor": "credit_head", "comments": "ok"})
            assert ok.status_code == 200 and ok.json()["is_locked"]
            assert c.put(f"/api/policies/{vn}/rules", json={"actor": "x", "rules": []}).status_code in (409, 422)
            assert c.get(f"/api/policies/v1.0/diff/{vn}").json()["added"]
        assert c.post("/api/policies/v1.0/actions/approve", json={"actor": "a", "comments": "b"}).status_code == 409
        assert c.get("/api/policies/v99.0").status_code == 404
        # settings round trip (written to a temp file, validated)
        s = c.put("/api/settings", json={"actor": "admin", "active_profile": "demo"})
        assert s.status_code == 200 and s.json()["settings"]["active_profile"] == "demo"
        assert c.put("/api/settings", json={"active_profile": "nonsense"}).status_code == 422
        assert (tmp_path / "config" / "settings.json").exists()
