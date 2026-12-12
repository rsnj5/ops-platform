"""Role-based access control.

Every endpoint and every assistant tool checks a *permission*, never a role name,
so the role -> permission matrix below is the single place that grants access.
"""
from dataclasses import dataclass, field
from fastapi import Depends, Header, HTTPException

EMPLOYEE, APPROVER, ADMIN = "employee", "approver", "admin"

# Higher level = may read documents restricted to lower-or-equal levels.
ROLE_LEVEL = {EMPLOYEE: 0, APPROVER: 1, ADMIN: 2}

_EMPLOYEE = {"chat", "docs:read", "requests:create", "requests:read_own"}
_APPROVER = _EMPLOYEE | {"requests:read_all", "requests:decide", "requests:execute", "audit:read", "stats:read"}
_ADMIN = _APPROVER | {"docs:write", "docs:delete"}

PERMISSIONS: dict[str, frozenset[str]] = {
    EMPLOYEE: frozenset(_EMPLOYEE),
    APPROVER: frozenset(_APPROVER),
    ADMIN: frozenset(_ADMIN),
}


@dataclass(frozen=True)
class Actor:
    name: str
    role: str
    permissions: frozenset[str] = field(default_factory=frozenset)

    def can(self, perm: str) -> bool:
        return perm in self.permissions

    @property
    def level(self) -> int:
        return ROLE_LEVEL[self.role]


def make_actor(name: str, role: str) -> Actor:
    if role not in PERMISSIONS:
        raise HTTPException(400, f"unknown role {role!r}; expected one of {sorted(PERMISSIONS)}")
    return Actor(name, role, PERMISSIONS[role])


def get_actor(x_user: str = Header(..., min_length=1, max_length=100),
              x_role: str = Header(EMPLOYEE)) -> Actor:
    """DEMO AUTH via headers. Replace with SSO/JWT (OIDC) before anything real:
    the role must come from a verified token claim, not from the client."""
    return make_actor(x_user, x_role)


def require(perm: str):
    def dep(actor: Actor = Depends(get_actor)) -> Actor:
        if not actor.can(perm):
            raise HTTPException(403, f"permission {perm!r} required")
        return actor
    return dep
