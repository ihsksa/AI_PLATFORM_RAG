"""Incremental Google Drive document ingestion and deletion reconciliation."""

import logging
import os

from app.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CLEANUP_RAW_ON_DELETE,
    RAW_DIR,
)
from app.connectors.gdrive import download_file, list_files
from app.embedding.embedder import embed_texts
from app.processing.chunker import chunk_pages
from app.processing.extractors import extract_document
from app.search.vector_store import VectorStore

logger = logging.getLogger(__name__)


def get_file_extension(mime_type: str) -> str:
    """Return the local file extension used for downloaded Drive files."""
    extensions = {
        "application/pdf": ".pdf",
        "text/plain": ".txt",
        "application/vnd.google-apps.document": ".txt",
    }
    return extensions.get(mime_type, ".bin")


def _remove_raw_copies(raw_dir: str, doc_id: str) -> None:
    """Remove local raw copies for a reconciled deleted document if enabled."""
    for ext in (".pdf", ".txt", ".bin"):
        candidate = os.path.join(raw_dir, f"{doc_id}{ext}")
        if os.path.exists(candidate):
            try:
                os.remove(candidate)
            except OSError as error:
                logger.warning("Failed to remove raw file for %s: %s", doc_id, error)


def ingest_drive_documents(
    store: VectorStore | None = None,
    raw_dir: str | None = None,
    reconcile_deletions: bool = True,
    cleanup_raw_files: bool = CLEANUP_RAW_ON_DELETE,
) -> dict:
    """
    Synchronize supported Google Drive files into SQLite and FAISS.

    - Skips files whose Google Drive modifiedTime matches the stored record.
    - Re-ingests new files, modified files, or files with missing modifiedTime.
    - Never records failed files as synced, so they are automatically retried.
    - Deletes locally indexed documents ONLY after a complete, successful Drive listing.
    """
    target_raw_dir = raw_dir or RAW_DIR
    os.makedirs(target_raw_dir, exist_ok=True)

    # List Drive files first. If this fails, do NOT modify or delete local data.
    files = list_files()
    if not isinstance(files, list):
        raise ValueError("Google Drive listing did not return a valid file list.")

    active_store = store or VectorStore()

    summary = {
        "total_files_found": len(files),
        "successfully_ingested": 0,
        "skipped": 0,
        "failed": 0,
        "deleted": 0,
        "documents": [],
    }

    seen_doc_ids = set()

    for file_info in files:
        doc_id = file_info.get("id")
        file_name = file_info.get("name", "Unknown")
        mime_type = file_info.get("mimeType", "")
        modified_time = file_info.get("modifiedTime")

        if not doc_id:
            summary["failed"] += 1
            summary["documents"].append({
                "file_name": file_name,
                "status": "failed",
                "error": "Missing Google Drive document ID.",
            })
            continue

        # Guard against duplicate IDs appearing more than once in the same sync run.
        if doc_id in seen_doc_ids:
            logger.warning("Skipping duplicate doc_id in sync batch: %s (%s)", doc_id, file_name)
            continue
        seen_doc_ids.add(doc_id)

        logger.info("Checking Drive document: %s (%s)", file_name, doc_id)

        try:
            existing_document = active_store.get_document(doc_id)

            # Skip only when both stored and remote modifiedTime are present and match.
            if (
                existing_document is not None
                and modified_time
                and existing_document["modified_time"] == modified_time
            ):
                summary["skipped"] += 1
                summary["documents"].append({
                    "doc_id": doc_id,
                    "file_name": file_name,
                    "status": "skipped",
                    "reason": "Document has not changed.",
                    "chunks": existing_document["chunk_count"],
                })
                logger.info("Skipped unchanged document: %s", file_name)
                continue

            logger.info("Ingesting new or modified document: %s", file_name)

            file_bytes = download_file(doc_id, mime_type)
            if not file_bytes:
                raise ValueError("The downloaded file is empty.")

            extension = get_file_extension(mime_type)
            local_path = os.path.join(target_raw_dir, f"{doc_id}{extension}")
            with open(local_path, "wb") as output_file:
                output_file.write(file_bytes)

            pages = extract_document(local_path, mime_type)

            chunks = chunk_pages(
                pages=pages,
                doc_id=doc_id,
                file_name=file_name,
                source="gdrive",
                target_words=CHUNK_SIZE,
                overlap_words=CHUNK_OVERLAP,
            )

            if not chunks:
                raise ValueError("No usable text chunks were generated.")

            texts = [chunk["text"] for chunk in chunks]
            vectors = embed_texts(texts)

            active_store.replace_document(
                chunks=chunks,
                vectors=vectors,
                modified_time=modified_time,
            )

            summary["successfully_ingested"] += 1
            summary["documents"].append({
                "doc_id": doc_id,
                "file_name": file_name,
                "status": "success",
                "chunks": len(chunks),
            })
            logger.info("Successfully indexed %d chunks for %s.", len(chunks), file_name)

        except Exception as error:
            summary["failed"] += 1
            summary["documents"].append({
                "doc_id": doc_id,
                "file_name": file_name,
                "status": "failed",
                "error": str(error),
            })
            logger.error("Failed to process %s (%s): %s", file_name, doc_id, error)

    # Safe deletion reconciliation: only runs because list_files() completed fully.
    if reconcile_deletions:
        indexed_doc_ids = active_store.list_indexed_doc_ids()
        stale_doc_ids = sorted(indexed_doc_ids - seen_doc_ids)

        if stale_doc_ids:
            stale_names = {}
            for stale_id in stale_doc_ids:
                record = active_store.get_document(stale_id)
                stale_names[stale_id] = record["file_name"] if record else "Orphaned document"

            deleted_count = active_store.delete_documents(stale_doc_ids)
            summary["deleted"] = deleted_count

            for stale_id in stale_doc_ids:
                if cleanup_raw_files:
                    _remove_raw_copies(target_raw_dir, stale_id)

                summary["documents"].append({
                    "doc_id": stale_id,
                    "file_name": stale_names[stale_id],
                    "status": "deleted",
                    "reason": "Document no longer present in Google Drive listing.",
                })
                logger.info(
                    "Removed deleted Drive document from local index: %s (%s)",
                    stale_names[stale_id],
                    stale_id,
                )

    logger.info(
        "Sync finished: total=%d ingested=%d skipped=%d failed=%d deleted=%d",
        summary["total_files_found"],
        summary["successfully_ingested"],
        summary["skipped"],
        summary["failed"],
        summary["deleted"],
    )
    return summary
