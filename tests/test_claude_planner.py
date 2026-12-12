"""Exercises the ClaudePlanner tool loop against faked Messages API responses."""
from anthropic.types.beta import BetaMessage

from app import llm
from app.agent.graph import ClaudePlanner
from app.main import app, get_planner
from tests.conftest import ALICE


def _msg(content, stop_reason):
    return BetaMessage.model_validate({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1}})


def test_claude_planner_loop(seeded, monkeypatch):
    calls = []

    def fake_create(api_key, **kw):
        calls.append(kw)
        if len(calls) == 1:
            return _msg([{"type": "thinking", "thinking": "", "signature": "sig"},
                         {"type": "tool_use", "id": "toolu_1", "name": "search_policies",
                          "input": {"query": "production access duration"}}], "tool_use")
        return _msg([{"type": "text", "text": "Production access lasts up to 14 days [1]."}], "end_turn")

    monkeypatch.setattr(llm, "create", fake_create)
    app.dependency_overrides[get_planner] = lambda: ClaudePlanner("k", "claude-sonnet-5-5")
    r = seeded.post("/api/chat", json={"message": "How long can I keep prod access?"}, headers=ALICE).json()

    assert r["reply"] == "Production access lasts up to 14 days [1]."
    assert r["sources"][0]["cited"] and r["actions"][0]["tool"] == "search_policies"
    second = calls[1]["messages"]
    assert second[1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig"}  # replayed unchanged
    assert second[2]["content"][0]["type"] == "tool_result" and second[2]["content"][0]["tool_use_id"] == "toolu_1"
    assert calls[0]["tool_choice"] == {"type": "auto"}
    assert all(t["strict"] for t in calls[0]["tools"])


def test_claude_planner_refusal(seeded, monkeypatch):
    monkeypatch.setattr(llm, "create", lambda api_key, **kw: _msg([], "refusal"))
    app.dependency_overrides[get_planner] = lambda: ClaudePlanner("k", "claude-sonnet-5-5")
    r = seeded.post("/api/chat", json={"message": "something"}, headers=ALICE).json()
    assert r["actions"] == [] and "can't help" in r["reply"]
