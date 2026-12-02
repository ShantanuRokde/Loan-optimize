"""Human approval workflow for policy versions.

    Draft ──submit──▶ Review Pending ──approve──▶ Approved ──mark_ready──▶ Deployment Ready ──deploy──▶ Deployed
      ▲                    │  │
      └──── (edit) ◀─ Returned ◀─return┘  └─reject──▶ Rejected

Rules enforced here:
* every transition records actor, timestamp, from/to status and comments in
  policy_approvals and audit_logs;
* approve / reject / return require a comment;
* approve, reject, return, mark_ready and deploy must be performed by a named
  human actor – never by the system or an agent – and the approver must not be
  the version's creator (four-eyes principle);
* approval locks the version (content immutable from then on);
* generate, approve and deploy are separate calls – nothing deploys itself;
* only one version is Deployed at a time: deploying supersedes the previous one.
"""
from __future__ import annotations

from sqlalchemy import select

from backend.database import session_scope
from database import repository as repo
from database.models import PolicyApproval, PolicyVersion
from policy.policy_versioning import require_version
from utils.constants import AGENT_NAMES
from utils.helpers import to_jsonable, utcnow

TRANSITIONS: dict[str, tuple[set[str], str]] = {
    "submit": ({"Draft", "Returned"}, "Review Pending"),
    "approve": ({"Review Pending"}, "Approved"),
    "reject": ({"Review Pending"}, "Rejected"),
    "return": ({"Review Pending"}, "Returned"),
    "mark_ready": ({"Approved"}, "Deployment Ready"),
    "deploy": ({"Deployment Ready"}, "Deployed"),
}
COMMENT_REQUIRED = {"approve", "reject", "return"}
HUMAN_ONLY = {"approve", "reject", "return", "mark_ready", "deploy"}
SYSTEM_ACTORS = {"system", "orchestrator", "copilot", "llm", ""} | set(AGENT_NAMES) | {f"{a}_agent" for a in AGENT_NAMES}
LOCKING_ACTIONS = {"approve", "reject"}
AUDIT_EVENTS = {"submit": "POLICY_SUBMITTED", "approve": "POLICY_APPROVED", "reject": "POLICY_REJECTED",
                "return": "POLICY_RETURNED", "mark_ready": "POLICY_DEPLOYMENT_READY", "deploy": "POLICY_DEPLOYED"}


class WorkflowError(ValueError):
    """Illegal or unauthorised workflow transition."""


def available_actions(status: str) -> list[str]:
    return [a for a, (src, _) in TRANSITIONS.items() if status in src]


def is_system_actor(actor: str | None) -> bool:
    return (actor or "").strip().lower() in SYSTEM_ACTORS


def transition(version_number: str, action: str, actor: str, comments: str | None = None) -> dict:
    if action not in TRANSITIONS:
        raise WorkflowError(f"Unknown action '{action}'. Valid: {list(TRANSITIONS)}")
    actor = (actor or "").strip()
    comments = (comments or "").strip()
    if not actor:
        raise WorkflowError("An actor name is required for every workflow action")
    if action in HUMAN_ONLY and is_system_actor(actor):
        raise WorkflowError(f"'{action}' must be performed by a named human user, not '{actor}'")
    if action in COMMENT_REQUIRED and not comments:
        raise WorkflowError(f"A comment is required to {action} a policy version")
    src, dst = TRANSITIONS[action]
    superseded: str | None = None
    with session_scope() as s:
        v = s.scalar(select(PolicyVersion).where(PolicyVersion.version_number == version_number))
        if v is None:
            raise WorkflowError(f"Policy version {version_number} not found")
        if v.status not in src:
            raise WorkflowError(f"Cannot {action} {version_number}: status is '{v.status}' "
                                f"(allowed from {sorted(src)}; available now: {available_actions(v.status)})")
        if action == "approve" and actor.lower() == (v.created_by or "").lower():
            raise WorkflowError("Four-eyes principle: the creator of a version cannot approve it")
        now = utcnow()
        frm = v.status
        v.status = dst
        if action == "approve":
            v.is_locked, v.approved_by, v.approved_at, v.approval_comments = True, actor, now, comments
        elif action == "reject":
            v.is_locked = True
            v.approval_comments = comments
        elif action == "mark_ready":
            v.deployment_status = "Ready"
        elif action == "deploy":
            prev = s.scalars(select(PolicyVersion).where(PolicyVersion.status == "Deployed",
                                                         PolicyVersion.id != v.id)).all()
            for p in prev:
                p.status, p.deployment_status = "Superseded", "Retired"
                superseded = p.version_number
                s.add(PolicyApproval(version_number=p.version_number, action="supersede", from_status="Deployed",
                                     to_status="Superseded", actor=actor,
                                     comments=f"Superseded by {version_number}"))
            v.deployment_status, v.deployed_at = "Deployed", now
        s.add(PolicyApproval(version_number=version_number, action=action, from_status=frm, to_status=dst,
                             actor=actor, comments=comments or None))
    repo.write_audit(AUDIT_EVENTS[action], actor, "policy", version_number,
                     {"from_status": frm, "to_status": dst, "comments": comments, "superseded": superseded})
    if superseded:
        repo.write_audit("POLICY_SUPERSEDED", actor, "policy", superseded, {"superseded_by": version_number})
    return require_version(version_number)


def submit(vn: str, actor: str, comments: str | None = None) -> dict:
    return transition(vn, "submit", actor, comments)


def approve(vn: str, actor: str, comments: str) -> dict:
    return transition(vn, "approve", actor, comments)


def reject(vn: str, actor: str, comments: str) -> dict:
    return transition(vn, "reject", actor, comments)


def return_for_modification(vn: str, actor: str, comments: str) -> dict:
    return transition(vn, "return", actor, comments)


def mark_deployment_ready(vn: str, actor: str, comments: str | None = None) -> dict:
    return transition(vn, "mark_ready", actor, comments)


def deploy(vn: str, actor: str, comments: str | None = None) -> dict:
    return transition(vn, "deploy", actor, comments)


def history(version_number: str | None = None, limit: int = 500) -> list[dict]:
    with session_scope() as s:
        q = select(PolicyApproval).order_by(PolicyApproval.id.desc()).limit(limit)
        if version_number:
            q = q.where(PolicyApproval.version_number == version_number)
        return [to_jsonable({c.name: getattr(r, c.name) for c in r.__table__.columns}) for r in s.scalars(q)]
