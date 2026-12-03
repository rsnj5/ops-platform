from dataclasses import dataclass
from typing import Protocol


@dataclass
class Proposal:
    action: str
    params: dict
    rationale: str
    risk: str  # low | medium | high
    model: str


class Agent(Protocol):
    def recommend(self, title: str, description: str) -> Proposal: ...
