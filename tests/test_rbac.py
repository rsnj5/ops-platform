import pytest
from tests.conftest import ADA, ALICE, BOB, NEW, upload


def test_me_reports_permissions(client):
    me = client.get("/api/me", headers=ALICE).json()
    assert me["role"] == "employee" and "chat" in me["permissions"] and "docs:write" not in me["permissions"]
    assert "docs:write" in client.get("/api/me", headers=ADA).json()["permissions"]


def test_unknown_role_rejected(client):
    assert client.get("/api/me", headers={"X-User": "x", "X-Role": "superuser"}).status_code == 400


def test_missing_identity_rejected(client):
    assert client.get("/api/me").status_code == 422


@pytest.mark.parametrize("headers,expected", [(ALICE, 403), (BOB, 403), (ADA, 201)])
def test_only_admins_upload_documents(client, headers, expected):
    assert upload(client, "a.md", "# A\n\nSome policy text.", headers=headers).status_code == expected


def test_only_admins_delete_documents(client):
    doc_id = upload(client, "a.md", "# A\n\nSome policy text.").json()["id"]
    assert client.delete(f"/api/documents/{doc_id}", headers=BOB).status_code == 403
    assert client.delete(f"/api/documents/{doc_id}", headers=ADA).status_code == 204


@pytest.mark.parametrize("path", ["/api/audit", "/api/audit/verify", "/api/stats"])
def test_employees_cannot_read_audit_or_stats(client, path):
    assert client.get(path, headers=ALICE).status_code == 403
    assert client.get(path, headers=BOB).status_code == 200


def test_admin_inherits_approver_rights(client):
    rid = client.post("/api/requests", json=NEW, headers=ALICE).json()["id"]
    assert client.post(f"/api/requests/{rid}/decision", json={"approve": True}, headers=ADA).json()["status"] == "EXECUTED"
