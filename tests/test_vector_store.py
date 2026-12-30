"""Unit tests for FAISS + SQLite VectorStore persistence and consistency."""

import numpy as np
import pytest

from app.search.vector_store import VectorStore


def _make_store(tmp_path):
    return VectorStore(
        db_path=str(tmp_path / "metadata.db"),
        index_dir=str(tmp_path / "index"),
    )


def _chunk(doc_id, file_name, idx, text, pages=None, section="Introduction"):
    return {
        "doc_id": doc_id,
        "file_name": file_name,
        "source": "gdrive",
        "chunk_index": idx,
        "text": text,
        "pages": pages or [1],
        "section": section,
    }


def test_empty_store_search_and_stats(tmp_path):
    store = _make_store(tmp_path)
    assert store.search(np.array([1.0, 0.0], dtype="float32"), top_k=3) == []
    stats = store.get_stats()
    assert stats["document_count"] == 0
    assert stats["chunk_count"] == 0
    assert stats["index_vectors"] == 0


def test_replace_search_and_reload(tmp_path):
    store = _make_store(tmp_path)

    chunks_v1 = [_chunk("d1", "Policy.txt", 0, "Old version 1 text")]
    vecs_v1 = np.array([[1.0, 0.0, 0.0]], dtype="float32")
    store.replace_document(chunks_v1, vecs_v1, modified_time="2026-01-01T00:00:00Z")

    # Replace same document with two new chunks.
    chunks_v2 = [
        _chunk("d1", "Policy.txt", 0, "Updated version 2 chunk A", pages=[1]),
        _chunk("d1", "Policy.txt", 1, "Updated version 2 chunk B", pages=[2], section="Rules"),
    ]
    vecs_v2 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype="float32")
    store.replace_document(chunks_v2, vecs_v2, modified_time="2026-01-02T00:00:00Z")

    record = store.get_document("d1")
    assert record["modified_time"] == "2026-01-02T00:00:00Z"
    assert record["chunk_count"] == 2

    # Reload from disk and verify search returns only v2 chunks.
    reloaded = _make_store(tmp_path)
    assert reloaded.get_stats()["index_vectors"] == 2
    results = reloaded.search(np.array([0.0, 1.0, 0.0], dtype="float32"), top_k=4)
    assert len(results) == 2
    assert results[0]["text"] == "Updated version 2 chunk A"
    assert all("Old version 1" not in r["text"] for r in results)


def test_delete_document_and_orphan_chunk_detection(tmp_path):
    store = _make_store(tmp_path)
    store.replace_document(
        [_chunk("d1", "Doc1.txt", 0, "Doc 1")],
        np.array([[1.0, 0.0]], dtype="float32"),
        modified_time="2026-01-01T00:00:00Z",
    )
    # Add an orphaned chunk (in chunks table, absent from documents table).
    store.add_chunks(
        [_chunk("orphan-1", "Orphan.txt", 0, "Orphan text")],
        np.array([[0.0, 1.0]], dtype="float32"),
    )

    assert store.list_indexed_doc_ids() == {"d1", "orphan-1"}
    assert store.get_stats()["orphan_doc_count"] == 1

    store.delete_document("orphan-1")
    assert store.list_indexed_doc_ids() == {"d1"}
    assert store.get_stats()["index_vectors"] == 1

    store.delete_document("d1")
    assert store.list_indexed_doc_ids() == set()
    assert store.get_stats()["index_vectors"] == 0
    assert store.index is None


def test_dimension_mismatch_and_validation_errors(tmp_path):
    store = _make_store(tmp_path)
    store.replace_document(
        [_chunk("d1", "Doc1.txt", 0, "Hello world")],
        np.array([[1.0, 0.0]], dtype="float32"),
        modified_time=None,
    )

    with pytest.raises(ValueError, match="dimension mismatch"):
        store.search(np.array([1.0, 0.0, 0.0], dtype="float32"), top_k=1)

    with pytest.raises(ValueError, match="multiple document IDs"):
        store.replace_document(
            [
                _chunk("d1", "A.txt", 0, "text a"),
                _chunk("d2", "B.txt", 0, "text b"),
            ],
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32"),
            modified_time=None,
        )
