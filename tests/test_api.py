"""API tests using FastAPI TestClient with a temporary SQLite database."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402


def make_client(tmp_path) -> TestClient:
    return TestClient(create_app(db_path=str(tmp_path / "test.db"),
                                 seed=True))


def test_health_and_frontend(tmp_path):
    client = make_client(tmp_path)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["documents"] == 3  # seeded sample notices
    home = client.get("/")
    assert home.status_code == 200
    assert "Campus Placement AI Copilot" in home.text


def test_ask_with_citation(tmp_path):
    client = make_client(tmp_path)
    resp = client.post("/api/ask",
                       json={"question": "What is the minimum CGPA "
                                         "for ExampleTech?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["found"]
    assert body["citations"][0]["doc"] == \
        "sample_notice_exampletech.txt"


def test_upload_then_ask_and_deadlines(tmp_path):
    client = make_client(tmp_path)
    notice = (b"Company: TestCorp. Role: Software Developer. "
              b"Eligible batches: 2027 batch. Minimum CGPA 6.5. "
              b"No active backlogs. Apply by 10 February 2027.")
    resp = client.post("/api/upload",
                       files={"file": ("test_notice.txt", notice,
                                       "text/plain")})
    assert resp.status_code == 200
    assert resp.json()["deadlines_found"] == 1

    deadlines = client.get("/api/deadlines").json()
    assert any(d["company"] == "TestCorp"
               and d["deadline"] == "2027-02-10" for d in deadlines)

    answer = client.post(
        "/api/ask",
        json={"question": "What CGPA does TestCorp require?"}).json()
    assert answer["found"]


def test_eligibility_by_document(tmp_path):
    client = make_client(tmp_path)
    docs = client.get("/api/documents").json()
    example = next(d for d in docs
                   if d["name"] == "sample_notice_exampletech.txt")
    ok = client.post("/api/eligibility", json={
        "batch": 2027, "cgpa": 7.5, "backlogs": 0,
        "document_id": example["id"]}).json()
    assert ok["eligible"]
    assert ok["quotes"]
    not_ok = client.post("/api/eligibility", json={
        "batch": 2026, "cgpa": 7.5, "backlogs": 0,
        "document_id": example["id"]}).json()
    assert not not_ok["eligible"]


def test_mock_interview_endpoint(tmp_path):
    client = make_client(tmp_path)
    resp = client.post("/api/mock-interview", json={
        "jd_text": "Python developer with SQL, REST API and Docker."})
    assert resp.status_code == 200
    assert "python" in resp.json()["detected_skills"]


def test_upload_rejects_bad_extension(tmp_path):
    client = make_client(tmp_path)
    resp = client.post("/api/upload",
                       files={"file": ("evil.exe", b"x",
                                       "application/octet-stream")})
    assert resp.status_code == 400
