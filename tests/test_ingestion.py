"""Unit tests for incremental Google Drive ingestion and deletion reconciliation."""

import numpy as np
import pytest

from app.search.vector_store import VectorStore
from app.services.ingestion import ingest_drive_documents


def _make_store(tmp_path):
    return VectorStore(
        db_path=str(tmp_path / "metadata.db"),
        index_dir=str(tmp_path / "index"),
    )


def _fake_embed(texts):
    # Deterministic normalized vectors (dim=4)
    vecs = np.zeros((len(texts), 4), dtype="float32")
    for i in range(len(texts)):
        vecs[i, i % 4] = 1.0
    return vecs


def test_incremental_sync_lifecycle(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    raw_dir = str(tmp_path / "raw")

    drive_state = {
        "files": [
            {
                "id": "doc-1",
                "name": "Policy.txt",
                "mimeType": "text/plain",
                "modifiedTime": "2026-01-01T10:00:00Z",
            },
            {
                "id": "doc-2",
                "name": "Empty.txt",
                "mimeType": "text/plain",
                "modifiedTime": "2026-01-01T10:00:00Z",
            },
        ],
        "contents": {
            "doc-1": b"Employees must report lost laptops within two hours.",
            "doc-2": b"",
        },
    }

    monkeypatch.setattr("app.services.ingestion.list_files", lambda: list(drive_state["files"]))
    monkeypatch.setattr(
        "app.services.ingestion.download_file",
        lambda fid, mime: drive_state["contents"][fid],
    )
    monkeypatch.setattr("app.services.ingestion.embed_texts", _fake_embed)

    # 1. First sync: doc-1 succeeds, doc-2 fails without stopping sync.
    s1 = ingest_drive_documents(store=store, raw_dir=raw_dir)
    assert s1["total_files_found"] == 2
    assert s1["successfully_ingested"] == 1
    assert s1["skipped"] == 0
    assert s1["failed"] == 1
    assert s1["deleted"] == 0
    assert store.get_document("doc-1") is not None
    assert store.get_document("doc-2") is None

    # 2. Second sync with doc-2 fixed: doc-1 skipped, doc-2 retried and succeeds.
    drive_state["contents"]["doc-2"] = b"Retried document now contains valid policy text."
    s2 = ingest_drive_documents(store=store, raw_dir=raw_dir)
    assert s2["successfully_ingested"] == 1
    assert s2["skipped"] == 1
    assert s2["failed"] == 0
    assert store.get_document("doc-2") is not None

    # 3. Third sync with doc-1 modified + doc-3 added with null modifiedTime.
    drive_state["files"][0]["modifiedTime"] = "2026-01-02T10:00:00Z"
    drive_state["contents"]["doc-1"] = b"Updated policy: report within one hour now."
    drive_state["files"].append({
        "id": "doc-3",
        "name": "NoTimestamp.txt",
        "mimeType": "text/plain",
        "modifiedTime": None,
    })
    drive_state["contents"]["doc-3"] = b"Document without a modifiedTime field."

    s3 = ingest_drive_documents(store=store, raw_dir=raw_dir)
    assert s3["successfully_ingested"] == 2
    assert s3["skipped"] == 1
    assert store.get_document("doc-1")["modified_time"] == "2026-01-02T10:00:00Z"

    # 4. Fourth sync with no changes: doc-3 (null modifiedTime) is NOT skipped.
    s4 = ingest_drive_documents(store=store, raw_dir=raw_dir)
    assert s4["skipped"] == 2
    assert s4["successfully_ingested"] == 1

    # 5. Deletion reconciliation: remove doc-2 from Drive listing.
    drive_state["files"] = [f for f in drive_state["files"] if f["id"] != "doc-2"]
    s5 = ingest_drive_documents(store=store, raw_dir=raw_dir)
    assert s5["deleted"] == 1
    assert store.get_document("doc-2") is None
    assert store.get_stats()["chunk_count"] == store.get_stats()["index_vectors"]


def test_partial_or_failed_drive_listing_does_not_delete(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    store.replace_document(
        [{
            "doc_id": "keep-me",
            "file_name": "Important.txt",
            "source": "gdrive",
            "chunk_index": 0,
            "text": "Do not delete on transient Drive error.",
            "pages": [1],
            "section": "Introduction",
        }],
        np.array([[1.0, 0.0, 0.0, 0.0]], dtype="float32"),
        modified_time="2026-01-01T00:00:00Z",
    )

    def broken_list():
        raise RuntimeError("Drive API temporary failure")

    monkeypatch.setattr("app.services.ingestion.list_files", broken_list)

    with pytest.raises(RuntimeError, match="temporary failure"):
        ingest_drive_documents(store=store, raw_dir=str(tmp_path / "raw"))

    assert store.get_document("keep-me") is not None
    assert store.get_stats()["index_vectors"] == 1
