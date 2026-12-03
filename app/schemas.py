from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class RequestCreate(BaseModel):
    title: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=10, max_length=5000)


class DecisionIn(BaseModel):
    approve: bool
    comment: str = Field(default="", max_length=1000)


class _Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RecommendationOut(_Out):
    action: str
    params: dict
    rationale: str
    risk: str
    model: str


class ExecutionOut(_Out):
    id: int
    operation: str
    status: str
    result: dict | None
    error: str | None
    started_at: datetime
    finished_at: datetime | None


class AuditOut(_Out):
    id: int
    ts: datetime
    actor: str
    event: str
    request_id: int | None
    details: dict
    hash: str


class RequestOut(_Out):
    id: int
    requester: str
    title: str
    description: str
    status: str
    created_at: datetime
    recommendation: RecommendationOut | None = None
    executions: list[ExecutionOut] = []


class RequestDetail(RequestOut):
    audit: list[AuditOut] = []
