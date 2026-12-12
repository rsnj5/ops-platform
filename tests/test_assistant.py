from app.agent.graph import RulePlanner
from app.agent.tools import TOOLS
from app.main import app, get_planner
from tests.conftest import ALICE, BOB


def chat(client, message, headers=ALICE, conversation_id=None):
    r = client.post("/api/chat", json={"message": message, "conversation_id": conversation_id}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


def test_policy_lookup_uses_rag_and_cites_sources(seeded):
    r = chat(seeded, "How long is an account locked after failed sign-in attempts?")
    assert [a["tool"] for a in r["actions"]] == ["search_policies"]
    assert "30 minutes" in r["reply"]
    assert any(s["cited"] and s["title"] == "Password And Mfa Policy" for s in r["sources"])


def test_agent_files_request_but_does_not_execute(seeded):
    r = chat(seeded, "Please reset my password, user: alice. I'm locked out.")
    act = r["actions"][0]
    assert act["tool"] == "create_service_request" and act["ok"]
    rid = act["request_id"]
    assert f"#{rid}" in r["reply"] and "approv" in r["reply"]

    req = seeded.get(f"/api/requests/{rid}", headers=ALICE).json()
    assert req["status"] == "ANALYZED" and req["executions"] == []      # waiting for a human
    sub = next(a for a in req["audit"] if a["event"] == "request_submitted")
    assert sub["details"]["via"] == "assistant"

    # human approves -> backend executes
    assert seeded.post(f"/api/requests/{rid}/decision", json={"approve": True}, headers=BOB).json()["status"] == "EXECUTED"
    status = chat(seeded, f"What's the status of request #{rid}?", conversation_id=r["conversation_id"])
    assert status["actions"][0]["tool"] == "get_request_status" and "EXECUTED" in status["reply"]


def test_status_lookup_enforces_ownership(seeded):
    rid = chat(seeded, "Please grant access to the data warehouse for user: alice")["actions"][0]["request_id"]
    eve = {"X-User": "eve", "X-Role": "employee"}
    r = chat(seeded, f"check status of request {rid}", headers=eve)
    assert r["actions"][0]["ok"] is False and "own requests" in r["reply"]
    assert chat(seeded, f"check status of request {rid}", headers=BOB)["actions"][0]["ok"] is True


def test_list_my_requests(seeded):
    chat(seeded, "Please reset my password, user: alice")
    r = chat(seeded, "list my requests")
    assert r["actions"][0]["tool"] == "list_my_requests" and "#1" in r["reply"]


def test_conversations_are_persisted_and_private(seeded):
    r1 = chat(seeded, "How many days of annual leave do I get?")
    cid = r1["conversation_id"]
    chat(seeded, "What about sick leave notes?", conversation_id=cid)
    conv = seeded.get(f"/api/conversations/{cid}", headers=ALICE).json()
    assert [t["role"] for t in conv["transcript"]] == ["user", "assistant", "user", "assistant"]
    assert seeded.get(f"/api/conversations/{cid}", headers=BOB).status_code == 404
    assert seeded.post("/api/chat", json={"message": "hi", "conversation_id": cid}, headers=BOB).status_code == 404


def test_every_tool_call_is_audited(seeded):
    chat(seeded, "Please reset my password, user: alice")
    events = seeded.get("/api/audit", headers=BOB).json()
    calls = [e for e in events if e["event"] == "assistant_tool_call"]
    assert calls and calls[0]["details"]["tool"] == "create_service_request" and calls[0]["request_id"]
    assert any(e["event"] == "assistant_turn" for e in events)
    assert seeded.get("/api/audit/verify", headers=BOB).json()["valid"] is True


class ScriptedPlanner(RulePlanner):
    """Simulates a misbehaving LLM: tries to file two requests and call an unknown tool."""
    def plan(self, messages, ctx, allow_tools):
        if isinstance(messages[-1]["content"], str):
            calls = [("create_service_request", {"title": "one", "description": "first request here"}),
                     ("create_service_request", {"title": "two", "description": "second request here"}),
                     ("drop_tables", {}),
                     ("get_request_status", {"request_id": "abc"})]
            plans = [self._call(n, a) for n, a in calls]
            return type(plans[0])([p.content[0] for p in plans], [p.tool_calls[0] for p in plans])
        return super().plan(messages, ctx, allow_tools)


def test_tool_guardrails(seeded):
    app.dependency_overrides[get_planner] = lambda: ScriptedPlanner()
    r = chat(seeded, "do stuff")
    oks = [a["ok"] for a in r["actions"]]
    assert oks == [True, False, False, False]
    errors = [a["error"] for a in r["actions"][1:]]
    assert "one service request" in errors[0] and "unknown tool" in errors[1] and "invalid arguments" in errors[2]
    assert len(seeded.get("/api/requests", headers=ALICE).json()) == 1


def test_tool_schemas_are_strict():
    for t in TOOLS.values():
        s = t.schema()
        assert s["strict"] and s["input_schema"]["additionalProperties"] is False
        assert set(s["input_schema"]["required"]) == set(s["input_schema"]["properties"])
