"""API tests for FastAPI endpoints using FastAPI TestClient and mocks."""

from fastapi.testclient import TestClient
import httpx

from app.connectors.auth import DriveAuthError
from app.connectors.gdrive import DriveAPIError
from app.main import app
from app.services.rag import UpstreamServiceError

client = TestClient(app)


def test_root_and_health():
    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["health"] == "/health"

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"


def test_ask_empty_question_returns_400():
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_ask_success(monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.answer_question",
        lambda question: {
            "answer": "Report within 2 hours.",
            "sources": [{
                "doc_id": "doc-1",
                "file_name": "IT_Security_SOP",
                "section": "Introduction",
                "sections": ["Introduction"],
                "pages": [1],
                "similarity": 0.73,
            }],
        },
    )

    response = client.post("/ask", json={"question": "What if my laptop is stolen?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Report within 2 hours."
    assert body["sources"][0]["doc_id"] == "doc-1"


def test_ask_error_mapping(monkeypatch):
    def raise_connect(question):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr("app.api.routes.answer_question", raise_connect)
    assert client.post("/ask", json={"question": "Hi"}).status_code == 503

    def raise_upstream(question):
        raise UpstreamServiceError("bad payload")

    monkeypatch.setattr("app.api.routes.answer_question", raise_upstream)
    assert client.post("/ask", json={"question": "Hi"}).status_code == 502

    def raise_secret(question):
        raise RuntimeError("secret_token=abc123")

    monkeypatch.setattr("app.api.routes.answer_question", raise_secret)
    resp = client.post("/ask", json={"question": "Hi"})
    assert resp.status_code == 500
    assert "secret_token" not in resp.json()["detail"]


def test_sync_drive_success_and_error_mapping(monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.ingest_drive_documents",
        lambda: {
            "total_files_found": 2,
            "successfully_ingested": 1,
            "skipped": 1,
            "failed": 0,
            "deleted": 0,
            "documents": [],
        },
    )
    ok = client.post("/sync-drive")
    assert ok.status_code == 200
    assert ok.json()["summary"]["successfully_ingested"] == 1

    monkeypatch.setattr(
        "app.api.routes.ingest_drive_documents",
        lambda: (_ for _ in ()).throw(FileNotFoundError("credentials.json")),
    )
    assert client.post("/sync-drive").status_code == 503

    monkeypatch.setattr(
        "app.api.routes.ingest_drive_documents",
        lambda: (_ for _ in ()).throw(DriveAuthError("invalid token")),
    )
    assert client.post("/sync-drive").status_code == 401

    monkeypatch.setattr(
        "app.api.routes.ingest_drive_documents",
        lambda: (_ for _ in ()).throw(DriveAPIError("drive down")),
    )
    assert client.post("/sync-drive").status_code == 502
