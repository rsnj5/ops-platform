import re
from app.agent.base import Proposal


class RuleAgent:
    """Deterministic fallback: no LLM needed. Also keeps tests hermetic."""
    name = "rule-agent-v1"

    def recommend(self, title: str, description: str) -> Proposal:
        text = f"{title} {description}".lower()
        user = (re.search(r"user[:=\s]+(\w[\w.@-]*)", text) or [None, "unknown"])[1]
        if "password" in text:
            return Proposal("reset_password", {"user": user}, "Request mentions a password reset.", "low", self.name)
        if "access" in text:
            return Proposal("grant_access", {"user": user, "resource": "shared-drive", "duration_days": 14},
                            "Request asks for access; granting time-boxed access.", "medium", self.name)
        if "quota" in text:
            return Proposal("increase_quota", {"team": "platform", "resource": "compute", "amount": 100},
                            "Request asks for more quota.", "medium", self.name)
        return Proposal("create_ticket", {"summary": title, "team": "it-ops"},
                        "No automatable action recognised; routing to a human team.", "low", self.name)
