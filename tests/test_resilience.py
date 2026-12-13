"""The app keeps working, in a reduced "limited mode", when an AI service is down."""
import anthropic
import httpx
import httpx2
import pytest
from anthropic.types.beta import BetaMessage

from app import llm
from app.agent.graph import ClaudePlanner, FallbackPlanner, RulePlanner
from app.agent.llm_agent import FallbackAgent, LLMAgent
from app.agent.rule_agent import RuleAgent
from app.main import app, get_agent, get_answerer, get_embedder, get_planner
from app.rag.answer import ClaudeAnswerer
from app.resilience import CircuitBreaker, call_with_fallback
from tests.conftest import ALICE, NEW


def _down(*_, **__):
    raise anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))


def _msg(content, stop_reason):
    return BetaMessage.model_validate({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1}})


def _claude_planner(breaker):
    return FallbackPlanner(ClaudePlanner("k", "claude-sonnet-5-5"), RulePlanner(), breaker)


# --- circuit breaker -------------------------------------------------------------------
class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_breaker_opens_after_threshold_and_recovers():
    clock = FakeClock()
    b = CircuitBreaker("x", threshold=2, cooldown=10, clock=clock)
    b.record_failure()
    assert b.allow()                      # one failure: still closed
    b.record_failure()
    assert not b.allow()                  # threshold reached: open
    clock.t = 10
    assert b.allow()                      # cooldown over: one trial call allowed
    b.record_failure()
    assert not b.allow()                  # trial failed: open again straight away
    clock.t = 20
    b.record_success()
    assert b.allow() and not b.is_open    # trial succeeded: closed


def test_fallback_only_on_service_errors():
    b = CircuitBreaker("x")
    assert call_with_fallback(b, lambda: "ai", lambda: "rules", component="t") == ("ai", False)
    assert call_with_fallback(b, lambda: _down(), lambda: "rules", component="t") == ("rules", True)
    with pytest.raises(ZeroDivisionError):  # our own bugs are not hidden by the fallback
        call_with_fallback(b, lambda: 1 / 0, lambda: "rules", component="t")


# --- chat ------------------------------------------------------------------------------
def test_chat_falls_back_to_rules_when_llm_is_down(seeded, monkeypatch):
    monkeypatch.setattr(llm, "create", _down)
    app.dependency_overrides[get_planner] = lambda: _claude_planner(CircuitBreaker("anthropic"))
    r = seeded.post("/api/chat", json={"message": "How long can I keep production access?"}, headers=ALICE)

    assert r.status_code == 200
    body = r.json()
    assert body["degraded"] is True
    assert "limited mode" in body["reply"]
    assert body["actions"][0]["tool"] == "search_policies"
    assert any(s["cited"] for s in body["sources"])       # rule answers are still cited


def test_chat_switches_to_rules_mid_turn(seeded, monkeypatch):
    calls = []

    def create(api_key, **kw):   # Claude asks for a search, then the API goes down
        calls.append(kw)
        if len(calls) == 1:
            return _msg([{"type": "tool_use", "id": "toolu_1", "name": "search_policies",
                          "input": {"query": "production access duration"}}], "tool_use")
        _down()

    monkeypatch.setattr(llm, "create", create)
    app.dependency_overrides[get_planner] = lambda: _claude_planner(CircuitBreaker("anthropic"))
    body = seeded.post("/api/chat", json={"message": "How long can I keep production access?"},
                       headers=ALICE).json()

    assert body["degraded"] is True and "documents say" in body["reply"]
    assert [a["tool"] for a in body["actions"]] == ["search_policies"]


def test_open_breaker_skips_the_api(seeded, monkeypatch):
    calls = []

    def create(api_key, **kw):
        calls.append(1)
        _down()

    monkeypatch.setattr(llm, "create", create)
    breaker = CircuitBreaker("anthropic", threshold=2, cooldown=60)
    app.dependency_overrides[get_planner] = lambda: _claude_planner(breaker)
    for _ in range(4):
        r = seeded.post("/api/chat", json={"message": "What is the password policy?"}, headers=ALICE)
        assert r.status_code == 200 and r.json()["degraded"]
    assert len(calls) == 2   # after 2 failures the breaker opened; later turns never waited on the API


def test_healthy_llm_is_not_degraded(seeded, monkeypatch):
    monkeypatch.setattr(llm, "create", lambda api_key, **kw: _msg([{"type": "text", "text": "Hi."}], "end_turn"))
    app.dependency_overrides[get_planner] = lambda: _claude_planner(CircuitBreaker("anthropic"))
    body = seeded.post("/api/chat", json={"message": "hello"}, headers=ALICE).json()
    assert body["degraded"] is False and body["reply"] == "Hi."


# --- recommender -----------------------------------------------------------------------
def test_request_analysis_falls_back_to_rule_agent(client, monkeypatch):
    monkeypatch.setattr(llm, "create", _down)
    app.dependency_overrides[get_agent] = lambda: FallbackAgent(
        LLMAgent("k", "claude-sonnet-5-5"), RuleAgent(), CircuitBreaker("anthropic"))
    r = client.post("/api/requests", json=NEW, headers=ALICE).json()

    assert r["status"] == "ANALYZED"                      # still reaches the approval queue
    detail = client.get(f"/api/requests/{r['id']}", headers=ALICE).json()
    rec = detail["recommendation"]
    assert rec["model"] == "rule-agent-v1" and rec["action"] == "reset_password"
    assert rec["rationale"].startswith("AI service unavailable")   # the approver can tell


# --- /api/ask --------------------------------------------------------------------------
def test_ask_falls_back_to_extractive_answer(seeded, monkeypatch):
    monkeypatch.setattr(llm, "create", _down)
    app.dependency_overrides[get_answerer] = lambda: ClaudeAnswerer("k", "claude-sonnet-5-5")
    r = seeded.post("/api/ask", json={"question": "How many days can I keep production server access?"},
                    headers=ALICE)

    assert r.status_code == 200
    body = r.json()
    assert body["degraded"] is True and body["model"] == "extractive-v1"
    assert any(c["cited"] for c in body["citations"])


# --- embedding service -----------------------------------------------------------------
class DownEmbedder:
    name, dim = "voyage:down", 256

    def embed_documents(self, texts):
        raise httpx.ConnectError("voyage unreachable")

    def embed_query(self, text):
        raise httpx.ConnectError("voyage unreachable")


def test_embedding_outage_returns_503_for_ask(client):
    app.dependency_overrides[get_embedder] = lambda: DownEmbedder()
    r = client.post("/api/ask", json={"question": "What is the password policy?"}, headers=ALICE)
    assert r.status_code == 503 and "temporarily unavailable" in r.json()["detail"]


def test_embedding_outage_keeps_chat_alive(client):
    app.dependency_overrides[get_embedder] = lambda: DownEmbedder()
    r = client.post("/api/chat", json={"message": "What is the password policy?"}, headers=ALICE)
    assert r.status_code == 200
    body = r.json()
    assert body["actions"][0] == {**body["actions"][0], "tool": "search_policies", "ok": False}
    assert "temporarily unavailable" in body["reply"]
