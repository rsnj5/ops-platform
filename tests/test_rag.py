from app.rag.chunking import chunk_text
from app.rag.embeddings import HashEmbedder
from tests.conftest import ADA, ALICE, BOB, upload


def test_chunking_respects_size_sections_and_overlap():
    body = " ".join(f"Rule {i} says employees must follow procedure {i}." for i in range(80))
    chunks = chunk_text(f"# Policy\n\n{body}\n\n## Appendix\n\nShort note.", size=400, overlap=80)
    assert all(len(c.text) <= 400 for c in chunks)
    assert chunks[0].section == "Policy" and chunks[-1].section == "Appendix"
    assert chunks[-1].text == "Short note."                      # no overlap leaks across sections
    a, b = chunks[0].text, chunks[1].text
    assert any(w in b[:120] for w in a[-80:].split()[-3:])       # consecutive chunks overlap


def test_hash_embeddings_rank_related_text_higher():
    e = HashEmbedder(256)
    q = e.embed_query("how long can I keep production access")
    near = e.embed_query("Production server access is limited to 14 days")
    far = e.embed_query("Annual leave carries over until March")
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    assert dot(q, near) > dot(q, far)


def test_ingest_lists_and_dedupes(seeded):
    docs = seeded.get("/api/documents", headers=ALICE).json()
    assert len(docs) == 5 and all(d["chunk_count"] >= 1 for d in docs)
    again = upload(seeded, "dup.md", open("docs/sample/travel_and_leave_policy.md").read())
    assert again.status_code == 409


def test_ask_returns_grounded_answer_with_citations(seeded):
    r = seeded.post("/api/ask", json={"question": "How many days can I keep production server access?"},
                    headers=ALICE).json()
    cited = [c for c in r["citations"] if c["cited"]]
    assert cited, r
    assert cited[0]["title"] == "Access Management Policy"
    assert "14 days" in r["answer"]
    assert "[1]" in r["answer"] or "[2]" in r["answer"]


def test_ask_without_matching_docs_says_not_found(client):
    r = client.post("/api/ask", json={"question": "What is the parking policy?"}, headers=ALICE).json()
    assert r["citations"] == [] and "couldn't find" in r["answer"]


def test_restricted_documents_are_invisible_to_lower_roles(client):
    assert upload(client, "salary_bands.md", "# Salary bands\n\nEngineering salary band L5 is confidential.",
                  access_level="approver").status_code == 201
    q = {"question": "What is the salary band for L5 engineering?"}
    assert client.post("/api/ask", json=q, headers=ALICE).json()["citations"] == []
    assert client.post("/api/ask", json=q, headers=BOB).json()["citations"][0]["title"] == "Salary Bands"
    assert client.get("/api/documents", headers=ALICE).json() == []
    doc_id = client.get("/api/documents", headers=BOB).json()[0]["id"]
    assert client.get(f"/api/documents/{doc_id}", headers=ALICE).status_code == 404


def test_upload_validation(client):
    assert upload(client, "x.exe", "MZ").status_code == 415
    assert upload(client, "empty.md", "   \n\n ").status_code == 422
    assert upload(client, "ok.md", "# T\n\nSome text here.", access_level="root").status_code == 422


def test_delete_document_removes_it_from_search(seeded):
    doc = next(d for d in seeded.get("/api/documents", headers=ADA).json() if d["title"].startswith("Travel"))
    assert seeded.delete(f"/api/documents/{doc['id']}", headers=ADA).status_code == 204
    r = seeded.post("/api/ask", json={"question": "How many days of annual leave do I get?"}, headers=ALICE).json()
    assert all(c["document_id"] != doc["id"] for c in r["citations"])
