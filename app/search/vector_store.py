"""Persistent FAISS vector index backed by SQLite chunk and document metadata."""

from contextlib import closing
from datetime import datetime, timezone
import json
import logging
import os
import sqlite3
import tempfile

import faiss
import numpy as np

from app.config import DATABASE_PATH, INDEX_DIR

logger = logging.getLogger(__name__)


class VectorStore:
    """Store chunk embeddings in FAISS and document/chunk metadata in SQLite."""

    def __init__(self, db_path: str | None = None, index_dir: str | None = None):
        self.db_path = db_path or DATABASE_PATH
        self.index_dir = index_dir or INDEX_DIR

        db_parent = os.path.dirname(os.path.abspath(self.db_path))
        os.makedirs(db_parent, exist_ok=True)
        os.makedirs(self.index_dir, exist_ok=True)

        self.index_path = os.path.join(self.index_dir, "documents.faiss")

        self._create_tables()
        self.index = None
        self._load_or_rebuild_index()

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection with safe timeout settings."""
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _create_tables(self) -> None:
        with closing(self._connect()) as connection:
            with connection:
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS chunks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        doc_id TEXT NOT NULL,
                        file_name TEXT NOT NULL,
                        source TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        text TEXT NOT NULL,
                        pages TEXT,
                        section TEXT,
                        embedding BLOB NOT NULL
                    )
                """)

                connection.execute("""
                    CREATE INDEX IF NOT EXISTS idx_doc_id
                    ON chunks(doc_id)
                """)

                # Track the last successfully indexed version of each document.
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS documents (
                        doc_id TEXT PRIMARY KEY,
                        file_name TEXT NOT NULL,
                        modified_time TEXT,
                        synced_at TEXT NOT NULL,
                        chunk_count INTEGER NOT NULL
                    )
                """)

    def _load_or_rebuild_index(self) -> None:
        """Load the saved FAISS index when consistent with SQLite; otherwise rebuild."""
        with closing(self._connect()) as connection:
            chunk_count = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

        if chunk_count == 0:
            self.index = None
            if os.path.exists(self.index_path):
                os.remove(self.index_path)
            return

        if os.path.exists(self.index_path):
            try:
                loaded_index = faiss.read_index(self.index_path)
                if loaded_index.ntotal == chunk_count:
                    self.index = loaded_index
                    return
                logger.warning(
                    "FAISS index count (%d) does not match SQLite chunks (%d); rebuilding.",
                    loaded_index.ntotal,
                    chunk_count,
                )
            except Exception as error:
                logger.warning("Could not load FAISS index (%s); rebuilding.", error)

        self.rebuild_index()

    def get_document(self, doc_id: str) -> dict | None:
        """Return stored sync metadata for a document, or None if not indexed."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT file_name, modified_time, synced_at, chunk_count
                FROM documents
                WHERE doc_id = ?
                """,
                (doc_id,),
            ).fetchone()

        if row is None:
            return None

        return {
            "file_name": row[0],
            "modified_time": row[1],
            "synced_at": row[2],
            "chunk_count": row[3],
        }

    def list_indexed_doc_ids(self) -> set[str]:
        """Return all doc_ids present in either documents or chunks tables."""
        with closing(self._connect()) as connection:
            doc_rows = connection.execute("SELECT doc_id FROM documents").fetchall()
            chunk_rows = connection.execute("SELECT DISTINCT doc_id FROM chunks").fetchall()

        return {row[0] for row in doc_rows} | {row[0] for row in chunk_rows}

    def get_stats(self) -> dict:
        """Return safe summary statistics about SQLite and FAISS consistency."""
        with closing(self._connect()) as connection:
            document_count = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunk_count = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            orphan_doc_count = connection.execute("""
                SELECT COUNT(DISTINCT c.doc_id)
                FROM chunks c
                LEFT JOIN documents d ON c.doc_id = d.doc_id
                WHERE d.doc_id IS NULL
            """).fetchone()[0]

        return {
            "document_count": document_count,
            "chunk_count": chunk_count,
            "orphan_doc_count": orphan_doc_count,
            "index_vectors": int(self.index.ntotal) if self.index is not None else 0,
            "index_dimension": int(self.index.d) if self.index is not None else 0,
        }

    def _validate_chunks_and_vectors(self, chunks: list[dict], vectors: np.ndarray) -> np.ndarray:
        """Validate chunk metadata and embedding vectors before writing."""
        if len(chunks) != len(vectors):
            raise ValueError("Number of chunks and vectors must match.")

        if not chunks:
            raise ValueError("Cannot store an empty document.")

        vectors = np.asarray(vectors, dtype="float32")

        if vectors.ndim != 2 or len(vectors) != len(chunks) or vectors.shape[1] == 0:
            raise ValueError("Invalid embedding array shape.")

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings contain invalid values.")

        return vectors

    def replace_document(self, chunks: list[dict], vectors, modified_time: str | None) -> None:
        """Atomically replace a document's chunks and update its sync record."""
        vectors = self._validate_chunks_and_vectors(chunks, vectors)

        doc_id = chunks[0]["doc_id"]
        file_name = chunks[0]["file_name"]

        if any(chunk["doc_id"] != doc_id for chunk in chunks):
            raise ValueError("Chunks contain multiple document IDs.")

        synced_at = datetime.now(timezone.utc).isoformat()

        with closing(self._connect()) as connection:
            with connection:
                connection.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))

                for chunk, vector in zip(chunks, vectors):
                    connection.execute(
                        """
                        INSERT INTO chunks (
                            doc_id, file_name, source, chunk_index,
                            text, pages, section, embedding
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk["doc_id"],
                            chunk["file_name"],
                            chunk["source"],
                            chunk["chunk_index"],
                            chunk["text"],
                            json.dumps(chunk.get("pages", [])),
                            chunk.get("section", "Introduction"),
                            vector.tobytes(),
                        ),
                    )

                connection.execute(
                    """
                    INSERT INTO documents (
                        doc_id, file_name, modified_time, synced_at, chunk_count
                    )
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        file_name = excluded.file_name,
                        modified_time = excluded.modified_time,
                        synced_at = excluded.synced_at,
                        chunk_count = excluded.chunk_count
                    """,
                    (doc_id, file_name, modified_time, synced_at, len(chunks)),
                )

        # Rebuild FAISS atomically after the SQLite transaction commits.
        self.rebuild_index()

    def add_chunks(self, chunks: list[dict], vectors) -> None:
        """Insert chunks directly and rebuild the FAISS index."""
        if not chunks:
            return

        vectors = self._validate_chunks_and_vectors(chunks, vectors)

        with closing(self._connect()) as connection:
            with connection:
                for chunk, vector in zip(chunks, vectors):
                    connection.execute(
                        """
                        INSERT INTO chunks (
                            doc_id, file_name, source, chunk_index,
                            text, pages, section, embedding
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk["doc_id"],
                            chunk["file_name"],
                            chunk["source"],
                            chunk["chunk_index"],
                            chunk["text"],
                            json.dumps(chunk.get("pages", [])),
                            chunk.get("section", "Introduction"),
                            vector.tobytes(),
                        ),
                    )

        self.rebuild_index()

    def rebuild_index(self) -> None:
        """Rebuild the FAISS index from SQLite and persist it atomically."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, embedding
                FROM chunks
                ORDER BY id
                """
            ).fetchall()

        if not rows:
            self.index = None
            if os.path.exists(self.index_path):
                os.remove(self.index_path)
            return

        ids = np.array([row[0] for row in rows], dtype="int64")
        vectors = np.array(
            [np.frombuffer(row[1], dtype="float32") for row in rows],
            dtype="float32",
        )

        dimension = vectors.shape[1]
        base_index = faiss.IndexFlatIP(dimension)
        new_index = faiss.IndexIDMap2(base_index)
        new_index.add_with_ids(vectors, ids)

        # Atomic write so an interrupted rebuild cannot corrupt the saved index.
        fd, tmp_path = tempfile.mkstemp(dir=self.index_dir, suffix=".faiss.tmp")
        os.close(fd)
        try:
            faiss.write_index(new_index, tmp_path)
            os.replace(tmp_path, self.index_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

        self.index = new_index

    def search(self, query_vector, top_k: int = 4) -> list[dict]:
        """Search for the top_k most similar chunks using inner-product cosine similarity."""
        if self.index is None or top_k <= 0:
            return []

        query_vector = np.asarray(query_vector, dtype="float32").reshape(1, -1)

        if query_vector.shape[1] != self.index.d:
            raise ValueError("Embedding dimension mismatch.")

        search_k = min(top_k, int(self.index.ntotal))
        scores, ids = self.index.search(query_vector, search_k)

        results = []

        with closing(self._connect()) as connection:
            for score, chunk_id in zip(scores[0], ids[0]):
                if chunk_id == -1:
                    continue

                row = connection.execute(
                    """
                    SELECT
                        doc_id, file_name, source, chunk_index,
                        text, pages, section
                    FROM chunks
                    WHERE id = ?
                    """,
                    (int(chunk_id),),
                ).fetchone()

                if row is None:
                    continue

                results.append({
                    "id": int(chunk_id),
                    "doc_id": row[0],
                    "file_name": row[1],
                    "source": row[2],
                    "chunk_index": row[3],
                    "text": row[4],
                    "pages": json.loads(row[5]) if row[5] else [],
                    "section": row[6] or "Introduction",
                    "score": float(score),
                })

        return results

    def delete_documents(self, doc_ids: list[str] | set[str]) -> int:
        """Delete multiple documents and their chunks in one transaction."""
        ids = [doc_id for doc_id in doc_ids if doc_id]
        if not ids:
            return 0

        placeholders = ",".join("?" for _ in ids)
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    f"DELETE FROM chunks WHERE doc_id IN ({placeholders})",
                    ids,
                )
                connection.execute(
                    f"DELETE FROM documents WHERE doc_id IN ({placeholders})",
                    ids,
                )

        self.rebuild_index()
        return len(ids)

    def delete_document(self, doc_id: str) -> None:
        """Delete a single document and rebuild the FAISS index."""
        self.delete_documents([doc_id])
