"""Registry of operations the platform may execute.

This is the governance boundary: the agent can only *recommend* entries that exist
here, with parameters that validate against the model. Only the backend executes,
and only after human approval.
"""
from dataclasses import dataclass
from typing import Callable
from pydantic import BaseModel, Field


class GrantAccess(BaseModel):
    user: str
    resource: str
    duration_days: int = Field(ge=1, le=90)


class ResetPassword(BaseModel):
    user: str


class IncreaseQuota(BaseModel):
    team: str
    resource: str
    amount: int = Field(ge=1, le=1000)


class CreateTicket(BaseModel):
    summary: str = Field(min_length=3, max_length=300)
    team: str


# --- Handlers: replace the bodies with real httpx calls to internal APIs -----------
def _grant_access(p: GrantAccess) -> dict:
    return {"granted": True, "user": p.user, "resource": p.resource, "expires_in_days": p.duration_days}


def _reset_password(p: ResetPassword) -> dict:
    return {"reset_link_sent": True, "user": p.user}


def _increase_quota(p: IncreaseQuota) -> dict:
    return {"team": p.team, "resource": p.resource, "added": p.amount}


def _create_ticket(p: CreateTicket) -> dict:
    return {"ticket_id": f"TCK-{abs(hash(p.summary)) % 100000}", "team": p.team}


@dataclass(frozen=True)
class Operation:
    name: str
    description: str
    params_model: type[BaseModel]
    handler: Callable
    base_risk: str


OPERATIONS: dict[str, Operation] = {
    op.name: op
    for op in [
        Operation("grant_access", "Grant a user temporary access to a resource", GrantAccess, _grant_access, "medium"),
        Operation("reset_password", "Send a password reset to a user", ResetPassword, _reset_password, "low"),
        Operation("increase_quota", "Increase a team's resource quota", IncreaseQuota, _increase_quota, "medium"),
        Operation("create_ticket", "Open a ticket for a human team (fallback for anything unclear)", CreateTicket, _create_ticket, "low"),
    ]
}
