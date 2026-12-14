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


class MeOut(BaseModel):
    name: str
    role: str
    permissions: list[str]


class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=2000)


class Citation(BaseModel):
    n: int
    document_id: int
    chunk_id: int
    title: str
    section: str | None
    page: int | None
    snippet: str
    score: float
    cited: bool


class AskOut(BaseModel):
    answer: str
    citations: list[Citation]
    model: str
    degraded: bool = False   # True: the AI service was down, a rule-based answer was used
    invalid_citations: list[int] = []   # citation numbers the model made up; removed from `answer`


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: int | None = None


class ToolAction(BaseModel):
    tool: str
    input: dict
    ok: bool
    request_id: int | None = None
    error: str | None = None


class ChatOut(BaseModel):
    conversation_id: int
    reply: str
    sources: list[Citation]
    actions: list[ToolAction]
    degraded: bool = False   # True: the AI service was down for part of this turn
    invalid_citations: list[int] = []   # citation numbers the model made up; removed from `reply`


class ConversationSummary(_Out):
    id: int
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationOut(ConversationSummary):
    transcript: list[dict]


class DocumentOut(_Out):
    id: int
    title: str
    filename: str
    access_level: str
    embedding_model: str
    uploaded_by: str
    created_at: datetime
    chunk_count: int = 0


class ChunkOut(_Out):
    id: int
    ordinal: int
    section: str | None
    page: int | None
    text: str


class DocumentDetail(DocumentOut):
    chunks: list[ChunkOut] = []
