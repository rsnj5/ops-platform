"""Citation numbers that point at no retrieved source are removed and reported."""
from anthropic.types.beta import BetaMessage

from app import llm
from app.agent.graph import ClaudePlanner
from app.main import app, get_answerer, get_planner
from app.rag.answer import ClaudeAnswerer, cited_numbers, strip_invalid_citations
from tests.conftest import ALICE


def _msg(content, stop_reason="end_turn"):
    return BetaMessage.model_validate({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1}})


def test_strip_invalid_citations():
    text = "Accounts lock for 30 minutes [1]. MFA is required [7]. See [2, 9] and [1][8]."
    cleaned, invalid = strip_invalid_citations(text, 3)
    assert cleaned == "Accounts lock for 30 minutes [1]. MFA is required. See [2] and [1]."
    assert invalid == [7, 8, 9]


def test_valid_citations_are_untouched():
    text = "Lockout lasts 30 minutes [1]. MFA is mandatory [2, 3]."
    assert strip_invalid_citations(text, 3) == (text, [])
    assert strip_invalid_citations("No sources were used.", 0) == ("No sources were used.", [])


def test_zero_is_not_a_valid_citation():
    assert strip_invalid_citations("Odd [0].", 2) == ("Odd.", [0])


def test_cited_numbers_reads_grouped_citations():
    assert cited_numbers("a [1, 3] b [2] c [10]") == {1, 2, 3, 10}


def test_ask_removes_made_up_citation(seeded, monkeypatch):
    monkeypatch.setattr(llm, "create", lambda api_key, **kw: _msg(
        [{"type": "text", "text": "Accounts lock for 30 minutes [1]. MFA is required [42]."}]))
    app.dependency_overrides[get_answerer] = lambda: ClaudeAnswerer("k", "claude-sonnet-5-5")
    body = seeded.post("/api/ask", json={"question": "How long is an account locked after failed sign-in attempts?"},
                       headers=ALICE).json()

    assert body["answer"] == "Accounts lock for 30 minutes [1]. MFA is required."
    assert body["invalid_citations"] == [42]
    assert [c["n"] for c in body["citations"] if c["cited"]] == [1]
    audit = seeded.get("/api/audit", headers={"X-User": "bob", "X-Role": "approver"}).json()
    assert next(a for a in audit if a["event"] == "rag_query")["details"]["invalid_citations"] == [42]


def test_chat_removes_made_up_citation(seeded, monkeypatch):
    calls = []

    def create(api_key, **kw):
        calls.append(kw)
        if len(calls) == 1:
            return _msg([{"type": "tool_use", "id": "toolu_1", "name": "search_policies",
                          "input": {"query": "account lockout"}}], "tool_use")
        return _msg([{"type": "text", "text": "Locked for 30 minutes [1], per policy [9]."}])

    monkeypatch.setattr(llm, "create", create)
    app.dependency_overrides[get_planner] = lambda: ClaudePlanner("k", "claude-sonnet-5-5")
    body = seeded.post("/api/chat", json={"message": "How long is an account locked?"}, headers=ALICE).json()

    assert body["reply"] == "Locked for 30 minutes [1], per policy."
    assert body["invalid_citations"] == [9]
    assert body["sources"][0]["cited"]
