"""Policy versions: baseline seeding, draft creation, idempotency, diff.

* v1.0 is the existing credit policy (R1–R4), seeded once as the deployed,
  locked baseline.
* New versions are always created as **Draft** by the system – they are never
  deployed automatically (see approval_workflow.py).
* Idempotency: a version is identified by the content hash of its ordered rule
  set plus its parent version. Generating the same rules again returns the
  existing version instead of creating a duplicate.
* Immutability: locked versions cannot be edited (ORM guard in
  database/models.py); only Draft / Returned versions can be modified.
"""
from __future__ import annotations

import re

from sqlalchemy import select

from backend.database import session_scope
from database import repository as repo
from database.models import PolicyApproval, PolicyImmutableError, PolicyRule, PolicyVersion
from policy.rules_engine import Rule, baseline_rules, ordered, validate_rules
from utils.helpers import stable_hash, to_jsonable, utcnow

BASELINE_VERSION = "v1.0"
EDITABLE_STATUSES = {"Draft", "Returned"}


class VersionError(ValueError):
    """Invalid version operation (unknown version, invalid rules, …)."""


def content_hash(rules: list[Rule]) -> str:
    return stable_hash([[r.rule_code, r.execution_order, r.conditions, r.treatment, r.parent_rule]
                        for r in ordered(rules)])


def _rule_from_row(r: PolicyRule) -> Rule:
    return Rule(rule_code=r.rule_code, execution_order=r.execution_order, conditions=list(r.conditions_json or []),
                treatment=r.treatment, description=r.description or "", parent_rule=r.parent_rule,
                evidence=r.evidence_json)


def _version_dict(v: PolicyVersion, with_rules: bool = True) -> dict:
    d = to_jsonable({c.name: getattr(v, c.name) for c in v.__table__.columns})
    if with_rules:
        d["rules"] = [_rule_from_row(r).to_dict() for r in sorted(v.rules, key=lambda x: x.execution_order)]
    d["editable"] = v.status in EDITABLE_STATUSES and not v.is_locked
    return d


def _major(vn: str) -> int:
    m = re.fullmatch(r"v(\d+)\.(\d+)", vn or "")
    return int(m.group(1)) if m else 0


# ------------------------------------------------------------------ reads
def get_version(version_number: str, with_rules: bool = True) -> dict | None:
    with session_scope() as s:
        v = s.scalar(select(PolicyVersion).where(PolicyVersion.version_number == version_number))
        return None if v is None else _version_dict(v, with_rules)


def require_version(version_number: str) -> dict:
    v = get_version(version_number)
    if v is None:
        raise VersionError(f"Policy version {version_number} not found")
    return v


def list_versions(with_rules: bool = False) -> list[dict]:
    with session_scope() as s:
        rows = s.scalars(select(PolicyVersion).order_by(PolicyVersion.id))
        return [_version_dict(v, with_rules) for v in rows]


def get_rules(version_number: str) -> list[Rule]:
    return [Rule.from_dict(r) for r in require_version(version_number)["rules"]]


def deployed_version() -> dict | None:
    with session_scope() as s:
        v = s.scalar(select(PolicyVersion).where(PolicyVersion.status == "Deployed").order_by(PolicyVersion.id.desc()))
        return None if v is None else _version_dict(v)


def next_version_number() -> str:
    with session_scope() as s:
        nums = list(s.scalars(select(PolicyVersion.version_number)))
    return f"v{max([_major(n) for n in nums] + [0]) + 1}.0"


def find_by_content(chash: str, parent_version: str | None) -> dict | None:
    with session_scope() as s:
        q = select(PolicyVersion).where(PolicyVersion.content_hash == chash)
        q = q.where(PolicyVersion.parent_version == parent_version) if parent_version else q
        v = s.scalar(q.order_by(PolicyVersion.id.desc()))
        return None if v is None else _version_dict(v)


# ----------------------------------------------------------------- writes
def seed_baseline(actor: str = "system") -> dict:
    """Create v1.0 (R1–R4) as the deployed, locked baseline if no policy exists yet."""
    existing = get_version(BASELINE_VERSION)
    if existing is not None:
        return existing
    rules = baseline_rules()
    validate_rules(rules)
    now = utcnow()
    with session_scope() as s:
        v = PolicyVersion(version_number=BASELINE_VERSION, parent_version=None, label="baseline", status="Deployed",
                          deployment_status="Deployed", is_locked=True, content_hash=content_hash(rules),
                          basis_hash=None, profile="baseline",
                          description="Existing credit policy (R1–R4) – seeded as the deployed baseline",
                          created_by=actor, created_at=now, approved_by="existing policy (pre-platform)",
                          approved_at=now, approval_comments="Baseline policy in force before CreditRisk AI",
                          deployed_at=now)
        v.rules = [PolicyRule(rule_code=r.rule_code, execution_order=r.execution_order, parent_rule=r.parent_rule,
                              conditions_json=r.conditions, treatment=r.treatment, description=r.description)
                   for r in rules]
        s.add(v)
        s.add(PolicyApproval(version_number=BASELINE_VERSION, action="seed", from_status=None, to_status="Deployed",
                             actor=actor, comments="Baseline policy seeded"))
    repo.write_audit("POLICY_SEEDED", actor, "policy", BASELINE_VERSION,
                     {"rules": [r.to_dict() for r in rules], "content_hash": content_hash(rules)})
    return require_version(BASELINE_VERSION)


def create_version(rules: list[Rule], parent_version: str, label: str, profile: str, actor: str,
                   basis_hash: str | None = None, description: str = "", evidence: dict | None = None,
                   source_run_id: str | None = None) -> tuple[dict, bool]:
    """Create a Draft version. Returns (version, created). If a version with the
    same rule content and parent already exists, it is returned unchanged."""
    try:
        validate_rules(rules)
    except ValueError as exc:
        raise VersionError(str(exc)) from exc
    if get_version(parent_version, with_rules=False) is None:
        raise VersionError(f"Parent version {parent_version} not found")
    chash = content_hash(rules)
    existing = find_by_content(chash, parent_version)
    if existing is not None:
        return existing, False
    vn = next_version_number()
    with session_scope() as s:
        v = PolicyVersion(version_number=vn, parent_version=parent_version, label=label, status="Draft",
                          deployment_status="Not Deployed", is_locked=False, content_hash=chash,
                          basis_hash=basis_hash, profile=profile, description=description, created_by=actor,
                          source_run_id=source_run_id, evidence_json=to_jsonable(evidence or {}))
        v.rules = [PolicyRule(rule_code=r.rule_code, execution_order=r.execution_order, parent_rule=r.parent_rule,
                              conditions_json=to_jsonable(r.conditions), treatment=r.treatment,
                              description=r.description, evidence_json=to_jsonable(r.evidence) if r.evidence else None)
                   for r in ordered(rules)]
        s.add(v)
        s.add(PolicyApproval(version_number=vn, action="create", from_status=None, to_status="Draft", actor=actor,
                             comments=description or f"{label} version generated from {parent_version}"))
    repo.write_audit("POLICY_DRAFT_CREATED", actor, "policy", vn,
                     {"parent_version": parent_version, "label": label, "profile": profile, "content_hash": chash,
                      "new_rules": [r.rule_code for r in rules if r.parent_rule]}, source_run_id)
    return require_version(vn), True


def update_draft(version_number: str, rules: list[Rule], actor: str, comments: str = "") -> dict:
    """Replace the rules of an editable (Draft / Returned) version."""
    try:
        validate_rules(rules)
    except ValueError as exc:
        raise VersionError(str(exc)) from exc
    with session_scope() as s:
        v = s.scalar(select(PolicyVersion).where(PolicyVersion.version_number == version_number))
        if v is None:
            raise VersionError(f"Policy version {version_number} not found")
        if v.is_locked or v.status not in EDITABLE_STATUSES:
            raise PolicyImmutableError(f"Policy {version_number} is {v.status}; only Draft or Returned versions "
                                       "can be edited – create a new version instead")
        old = v.content_hash
        v.rules.clear()
        s.flush()
        v.rules.extend(PolicyRule(rule_code=r.rule_code, execution_order=r.execution_order, parent_rule=r.parent_rule,
                                  conditions_json=to_jsonable(r.conditions), treatment=r.treatment,
                                  description=r.description,
                                  evidence_json=to_jsonable(r.evidence) if r.evidence else None)
                       for r in ordered(rules))
        v.content_hash = content_hash(rules)
        s.add(PolicyApproval(version_number=version_number, action="edit", from_status=v.status, to_status=v.status,
                             actor=actor, comments=comments or "Rules edited"))
        new = v.content_hash
    repo.write_audit("POLICY_EDITED", actor, "policy", version_number,
                     {"old_content_hash": old, "new_content_hash": new, "comments": comments})
    return require_version(version_number)


# ------------------------------------------------------------------- diff
def diff_rules(old: list[Rule], new: list[Rule]) -> dict:
    o = {r.rule_code: r for r in old}
    n = {r.rule_code: r for r in new}
    added = [n[c].to_dict() for c in n if c not in o]
    removed = [o[c].to_dict() for c in o if c not in n]
    changed, moved = [], []
    for c in n:
        if c in o:
            a, b = o[c], n[c]
            fields = [f for f in ("conditions", "treatment", "parent_rule") if getattr(a, f) != getattr(b, f)]
            if fields:
                changed.append({"rule_code": c, "fields": fields, "old": a.to_dict(), "new": b.to_dict()})
            if a.execution_order != b.execution_order:
                moved.append({"rule_code": c, "old_order": a.execution_order, "new_order": b.execution_order})
    return {"added": added, "removed": removed, "changed": changed, "reordered": moved,
            "identical": not (added or removed or changed or moved)}


def diff_versions(old_version: str, new_version: str) -> dict:
    d = diff_rules(get_rules(old_version), get_rules(new_version))
    d.update(old_version=old_version, new_version=new_version)
    return d
