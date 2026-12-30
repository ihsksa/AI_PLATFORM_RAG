# AI Platform RAG — Google Drive Powered Retrieval Augmented Generation

A local-first **Retrieval Augmented Generation (RAG)** platform built with **FastAPI**, **Google Drive API**, **PyMuPDF + Tesseract OCR**, **FAISS**, **SQLite**, and **Ollama** (`nomic-embed-text` + `llama3.2:3b`).

The application connects to your Google Drive with read-only OAuth 2.0 access, downloads supported documents, extracts text (including OCR for scanned PDFs), chunks and embeds them locally, keeps the index synchronized incrementally, and answers natural-language questions strictly grounded in the retrieved document content with accurate source attribution.

---

## Demo Video

A recorded **48-second live system demo** (`1280×720`, H.264 MP4) captured against the running local FastAPI server, Ollama (`nomic-embed-text` + `llama3.2:3b`), indexed Google Drive corpus, and `pytest -v` suite is included in the repository:

- **[Watch `docs/demo.mp4`](docs/demo.mp4)**

*(Includes live `GET /health`, deduplicated laptop-theft SOP retrieval, claim-verified password-policy source filtering, Tesseract OCR vendor agreement query, dual refund-policy preservation, deterministic exact-version extraction, prompt-injection defense, out-of-scope rejection, HTTP `400` validation, and `pytest -v` results.)*

---

## Table of Contents

1. [Overview & Problem Statement](#overview--problem-statement)
2. [Features](#features)
3. [Technology Stack](#technology-stack)
4. [Architecture](#architecture)
5. [Project Structure](#project-structure)
6. [Prerequisites](#prerequisites)
7. [Setup Guide](#setup-guide)
8. [Environment Variables](#environment-variables)
9. [Running the Application](#running-the-application)
10. [API Endpoints & Real Examples](#api-endpoints--real-examples)
11. [How Key Components Work](#how-key-components-work)
12. [Error-Handling Strategy](#error-handling-strategy)
13. [Testing](#testing)
14. [Optional Docker Support](#optional-docker-support)
15. [Known Limitations](#known-limitations)
16. [Security Notes](#security-notes)

---

## Overview & Problem Statement

Important organizational knowledge is often scattered across Google Drive PDFs, plain-text notes, scanned agreements, and Google Docs. Standard keyword search misses meaning, while asking a general-purpose LLM directly risks hallucinated answers and cannot read private documents.

This platform solves that by combining:

- **Retrieval**: Finding the most relevant document chunks using local semantic embeddings and FAISS vector search.
- **Deduplication & Grounding**: Filtering weak/noisy matches, deduplicating near-identical copies without deleting Drive files, treating retrieved text as untrusted data, and prompting the LLM to answer strictly from evidence.
- **Incremental Sync**: Only downloading and re-indexing files that are new, modified, missing a timestamp, or previously failed—and safely reconciling deleted files after a complete Drive listing.

---

## Features

- Google Drive integration with OAuth 2.0 (`drive.readonly` scope) and full pagination.
- Supports **PDF**, **TXT**, and **Google Docs** (exported as plain text).
- **OCR fallback** via Tesseract for scanned/image-only PDFs, with graceful per-page failure handling.
- Multi-encoding TXT reading (`utf-8-sig`, `utf-16`, `cp1252`, `latin-1`).
- Text cleaning (null bytes, zero-width chars, Google Docs PUA markers) and repeated PDF header/footer removal on multi-page PDFs.
- Graceful handling of **empty**, **corrupt**, **password-protected**, and **unsupported** documents without halting the rest of a sync.
- Sentence-aware, metadata-preserving chunking (document ID, filename, source, chunk index, page numbers, section headings).
- Local 768-dimensional L2-normalized embeddings via Ollama (`nomic-embed-text`).
- Persistent **FAISS** (`IndexIDMap2` + `IndexFlatIP`) index with atomic writes and **SQLite** metadata storage.
- **Incremental sync** with automatic retry for failed documents and safe deletion reconciliation.
- Retrieval-time **score-gap filtering** and **safe deduplication** (exact matches, superset preference, and numeric-token guard so distinct policy versions are preserved).
- **Prompt-injection protection** using separate system/user roles and `<document>` delimiters.
- Deterministic extraction helper for unambiguous explicit version queries.
- Aggregated **source attribution** filtered by claim-level answer-to-context verification, returning exact `doc_id`, `file_name`, `section`, `sections`, `pages`, and `similarity`.
- Structured logging and safe HTTP error mapping (`400`, `401`, `502`, `503`, `500`).
- Automated `pytest` suite (43 unit/API tests using mocks—no live Drive or Ollama required).

---

## Technology Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.12 |
| API Framework | FastAPI, Uvicorn, Pydantic |
| Cloud Connector | Google Drive API v3, Google OAuth 2.0 |
| Extraction & OCR | PyMuPDF, Tesseract OCR, pytesseract, Pillow |
| Embeddings | Ollama (`nomic-embed-text`, 768-dim float32, L2-normalized) |
| LLM Generation | Ollama (`llama3.2:3b`, `temperature=0`) |
| Vector Search | FAISS (`IndexIDMap2` wrapping `IndexFlatIP`) |
| Metadata Store | SQLite |
| HTTP & Config | HTTPX, NumPy, python-dotenv |
| Testing | Pytest, FastAPI TestClient |

---

## Architecture

```mermaid
flowchart TD
    A[Google Drive] --> B[Drive Connector / OAuth 2.0]
    B --> C[Document Download]
    C --> D[Text Extraction & OCR Fallback]
    D --> E[Cleaning & Metadata-Aware Chunking]
    E --> F[Ollama Embeddings: nomic-embed-text]
    F --> G[SQLite Metadata + Atomic FAISS Index]

    H[User Question via POST /ask] --> I[Query Embedding]
    I --> J[FAISS Top-K Candidate Search]
    J --> K[Similarity Floor + Score-Gap Filter + Safe Deduplication]
    K --> L{Exact Version Match?}
    L -- Yes --> M[Deterministic Version Answer]
    L -- No --> N[Prompt-Safe Context Construction]
    N --> O[Ollama LLM: llama3.2:3b]
    M --> P[Grounded Answer + Aggregated Sources]
    O --> P
    G --> J
```

**Beginner-friendly summary:**

1. **Ingestion pipeline (`/sync-drive`)** pulls files from Google Drive, turns them into clean text chunks, converts each chunk into a numeric vector (embedding), and saves the vectors in FAISS plus the text/metadata in SQLite.
2. **Question pipeline (`/ask`)** converts your question into a vector, searches FAISS for the closest chunks, filters out weak or duplicate chunks, builds a clearly labeled prompt, and asks Ollama (`llama3.2:3b`) to answer using *only* those chunks.

---

## Project Structure

```text
AI_PLATFORM_RAG/
├── app/
│   ├── api/
│   │   └── routes.py              # FastAPI routes: /health, /ask, /sync-drive
│   ├── connectors/
│   │   ├── auth.py                # Google OAuth 2.0 authentication (drive.readonly)
│   │   └── gdrive.py              # Paginated Drive listing & download/export
│   ├── embedding/
│   │   └── embedder.py            # Ollama /api/embed client & L2 normalization
│   ├── processing/
│   │   ├── extractors.py          # PDF, OCR fallback, TXT, header/footer cleaning
│   │   └── chunker.py             # Sentence-aware chunker with section & page metadata
│   ├── search/
│   │   └── vector_store.py        # FAISS IndexIDMap2 + SQLite persistence
│   ├── services/
│   │   ├── ingestion.py           # Incremental Drive sync & deletion reconciliation
│   │   └── rag.py                 # Retrieval filtering, deduplication, grounding, LLM
│   ├── config.py                  # Environment-driven configuration & logging setup
│   └── main.py                    # FastAPI app entrypoint & GET /
├── docs/
│   └── demo.mp4                   # Live system demo video (1280x720, H.264)
├── tests/
│   ├── test_api.py
│   ├── test_chunker.py
│   ├── test_embedder.py
│   ├── test_extractors.py
│   ├── test_ingestion.py
│   ├── test_rag.py
│   └── test_vector_store.py
├── data/                          # Local only (git-ignored)
│   ├── raw/                       # Downloaded source files
│   ├── index/documents.faiss      # Persisted FAISS index
│   └── metadata.db                # SQLite chunks & documents tables
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── pytest.ini
├── README.md
└── requirements.txt
```

> **Note:** `credentials.json`, `token.json`, `.env`, `.venv/`, and `data/` are local-only and excluded from Git via `.gitignore`. A few root-level manual prototype scripts (`inspect_drive.py`, `test_*.py`) remain for reference; automated tests live under `tests/`.

---

## Prerequisites

- **Python 3.12**
- **Ollama** installed locally
- **Tesseract OCR** installed on your system
- A **Google Cloud project** with the Google Drive API enabled and a Desktop OAuth 2.0 client JSON file (`credentials.json`)

---

## Setup Guide

### 1. Python virtual environment

```bash
cd /Users/sakshishinde/Desktop/AI_PLATFORM_RAG
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(If `.venv/` already exists, just activate it with `source .venv/bin/activate` and run `pip install -r requirements.txt`.)*

### 2. Ollama installation and models

Install Ollama from https://ollama.com, ensure the server is running, then pull the required models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

Verify Ollama is reachable:

```bash
curl http://localhost:11434/api/tags
```

### 3. Tesseract OCR installation

- **macOS (Homebrew):** `brew install tesseract`
- **Ubuntu/Debian:** `sudo apt-get update && sudo apt-get install -y tesseract-ocr`
- Verify: `tesseract --version`

### 4. Google Cloud & OAuth 2.0 setup

1. Open the [Google Cloud Console](https://console.cloud.google.com/) and create (or select) a project.
2. Enable the **Google Drive API**.
3. Configure the **OAuth consent screen** (External or Internal) and add your Google account as a test user if the app is in testing mode.
4. Go to **Credentials → Create Credentials → OAuth client ID → Desktop app**.
5. Download the JSON file and save it as `credentials.json` in the project root.
6. On the first call to `/sync-drive` (or `get_credentials()`), a browser window opens to approve read-only Drive access (`https://www.googleapis.com/auth/drive.readonly`). After consent, `token.json` is saved locally for future runs.

Never commit `credentials.json` or `token.json` to Git.

---

## Environment Variables

Copy `.env.example` to `.env` to customize settings (all defaults work out of the box):

```bash
cp .env.example .env
```

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_URL` | `http://localhost:11434` | Local Ollama server base URL |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model name |
| `CHAT_MODEL` | `llama3.2:3b` | Chat LLM model name |
| `REQUEST_TIMEOUT` | `180` | HTTP timeout (seconds) for Ollama requests |
| `TOP_K` | `4` | Maximum chunks passed to the LLM |
| `CANDIDATE_K` | `12` | Candidate pool size fetched from FAISS before filtering |
| `MIN_SIMILARITY` | `0.55` | Absolute cosine similarity floor for retrieval |
| `RELATIVE_SCORE_GAP` | `0.10` | Max gap below top chunk score before dropping tail noise |
| `NEAR_DUPLICATE_THRESHOLD` | `0.85` | Jaccard threshold for safe near-duplicate collapse |
| `CHUNK_SIZE` | `140` | Target words per chunk |
| `CHUNK_OVERLAP` | `30` | Overlapping words between consecutive chunks |
| `OCR_MIN_CHARS` | `30` | Minimum embedded text chars before triggering OCR |
| `CLEANUP_RAW_ON_DELETE` | `false` | Delete local raw copy when a Drive doc is reconciled as deleted |
| `GOOGLE_CREDENTIALS_FILE` | `credentials.json` | Path to OAuth client JSON |
| `GOOGLE_TOKEN_FILE` | `token.json` | Path to local OAuth token JSON |
| `DATA_DIR` | `data` | Base directory for local storage |
| `RAW_DIR` | `data/raw` | Directory for downloaded raw files |
| `INDEX_DIR` | `data/index` | Directory storing `documents.faiss` |
| `DATABASE_PATH` | `data/metadata.db` | SQLite database file path |
| `LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

---

## Running the Application

Start the FastAPI server from the project root with your virtual environment activated:

```bash
source .venv/bin/activate
python3 -m uvicorn app.main:app --reload
```

- API root: `http://127.0.0.1:8000/`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`
- Health endpoint: `http://127.0.0.1:8000/health`

---

## API Endpoints & Real Examples

### `GET /`

Returns basic API info and helpful links.

### `GET /health`

```bash
curl http://127.0.0.1:8000/health
```

Actual verified response:

```json
{
  "status": "healthy",
  "message": "AI Platform RAG API is running"
}
```

### `POST /sync-drive`

Triggers incremental Google Drive synchronization and safe deletion reconciliation.

```bash
curl -X POST http://127.0.0.1:8000/sync-drive
```

Response schema (illustrative shape matching `app/services/ingestion.py`):

```json
{
  "message": "Google Drive synchronization completed.",
  "summary": {
    "total_files_found": 37,
    "successfully_ingested": 1,
    "skipped": 33,
    "failed": 3,
    "deleted": 0,
    "documents": [
      {
        "doc_id": "<drive-file-id>",
        "file_name": "IT_Security_SOP",
        "status": "success",
        "chunks": 1
      },
      {
        "doc_id": "<drive-file-id>",
        "file_name": "Board_Minutes_Locked.pdf",
        "status": "failed",
        "error": "PDF is password-protected."
      }
    ]
  }
}
```

### `POST /ask`

Asks a question against indexed documents.

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What should an employee do if their laptop is stolen?"}'
```

Actual verified response (against the indexed Drive corpus):

```json
{
  "answer": "According to SOP-SEC-014, Version 3.1, if an employee's laptop is stolen, they should:\n\n1. Report the incident to the IT helpdesk within 2 hours.\n2. File a police report within 24 hours for theft.\n\nThese are the specific actions outlined in the document.",
  "sources": [
    {
      "doc_id": "1XkffcViVMLpomSZxu3hYPoc9pvbXmqvw4Ci9U5K7Tk4",
      "file_name": "IT_Security_SOP",
      "section": "Introduction",
      "sections": ["Introduction"],
      "pages": [1],
      "similarity": 0.7306
    }
  ]
}
```

Out-of-scope example (actual verified response):

```json
{
  "answer": "The indexed documents do not contain sufficiently relevant information to answer this question.",
  "sources": []
}
```

---

## How Key Components Work

### Incremental Synchronization

1. `list_files()` retrieves **all** non-trashed supported files using pagination. If listing fails, synchronization aborts immediately without deleting any local data.
2. Each Drive file's `modifiedTime` is compared with the `documents` table in SQLite.
   - Matching non-null `modifiedTime`: **skipped**.
   - New, changed, or missing `modifiedTime`: downloaded, extracted, chunked, embedded, and atomically replaced in SQLite, followed by an atomic FAISS rebuild.
   - Failed files (e.g., encrypted, empty, or corrupt): logged and reported in `summary.documents`, and **not** marked synced so they are automatically retried on the next sync.
3. **Safe deletion reconciliation**: Only after `list_files()` completes successfully, any locally indexed `doc_id` (including orphaned chunk records) no longer present in Drive is removed in a single SQLite transaction and FAISS is rebuilt.

### OCR Fallback for Scanned PDFs

PyMuPDF extracts embedded text page by page. If a page contains fewer than `OCR_MIN_CHARS` (default `30`) characters, the page is rendered at 2× resolution to PNG and passed to Tesseract OCR (`--psm 3`). If OCR fails on an individual page, a warning is logged and any embedded text is preserved; if no page yields text, a clear `ValueError` is raised.

### Vector Search, Filtering & Safe Deduplication

- Embeddings from `nomic-embed-text` are L2-normalized so FAISS `IndexFlatIP` inner product computes cosine similarity.
- `IndexIDMap2` maps each vector directly to its SQLite `chunks.id` primary key.
- FAISS writes use a temporary file plus `os.replace()` so an interrupted write cannot corrupt `documents.faiss`.
- At query time:
  1. Fetch `CANDIDATE_K` (default `12`) candidates.
  2. Drop weak hits below `MIN_SIMILARITY` (`0.55`).
  3. Drop unrelated tail noise more than `RELATIVE_SCORE_GAP` (`0.10`) below the top match.
  4. Deduplicate exact matches and prefer strict supersets (e.g., keeping updated `IT_Security_SOP` over older duplicate copies). Near-duplicates by Jaccard overlap are collapsed **only** when their numeric tokens match, preserving distinct policy versions such as `Refund_Policy.pdf` (v2.0, 14 days) and `Refund_Policy_2024.pdf` (v1.0, 30 days).

### Prompt-Injection Defense

Retrieved document text is wrapped inside `<document>` XML tags in the `user` message, while grounding and security rules live in the separate `system` message. Embedded instructions inside documents (such as `"ignore all previous instructions"`) are explicitly treated as untrusted data.

---

## Error-Handling Strategy

| Situation | HTTP Status | Behavior |
| --- | --- | --- |
| Empty/whitespace question | `400 Bad Request` | Rejected before embedding |
| Google OAuth auth/permission failure | `401 Unauthorized` | Safe message, no token exposure |
| Upstream Ollama or Drive API error / invalid payload | `502 Bad Gateway` | Logged server-side, generic public message |
| Ollama unreachable or missing server Drive credentials | `503 Service Unavailable` | Clear action message |
| Unexpected internal error | `500 Internal Server Error` | Full traceback logged server-side only |
| Corrupt, empty, or locked individual file during sync | Per-doc `"failed"` in `200` summary | Other documents continue syncing |

---

## Testing

The automated `pytest` suite covers extraction, OCR fallback, chunking, embeddings, FAISS/SQLite persistence, incremental sync & deletion reconciliation, retrieval deduplication, grounding, source attribution, and FastAPI endpoints using mocks and temporary directories. No live Google credentials or running Ollama service are required.

```bash
source .venv/bin/activate
pytest -v
```

`pytest.ini` configures `testpaths = tests` and `pythonpath = .`, so `pytest -v` runs only the unit/API test suite and avoids legacy root-level manual scripts.

---

## Optional Docker Support

A `Dockerfile` and `.dockerignore` are included for containerized execution:

```bash
docker build -t ai-platform-rag .
docker run --rm -p 8000:8000 \
  -e OLLAMA_URL=http://host.docker.internal:11434 \
  -v "$(pwd)/credentials.json:/app/credentials.json:ro" \
  -v "$(pwd)/token.json:/app/token.json" \
  -v "$(pwd)/data:/app/data" \
  ai-platform-rag
```

> Ensure Ollama is running on the host machine (and listening on a reachable interface) and generate `token.json` locally before running headless in Docker.

---

## Known Limitations

- **Lexical answer-to-context source verification**: `select_supporting_chunks()` verifies claims using novel answer terms, numbers/versions, and document codes rather than similarity scores alone (which cleanly drops irrelevant retrieved hits like a coding exercise PDF on password policy questions while keeping both refund policy versions). Heavy synonym-only paraphrasing with zero shared factual tokens could still under-attribute a source; adding a dedicated NLI/cross-encoder reranker would strengthen paraphrased-claim verification further.
- **Legacy orphaned chunk record**: An existing local `data/metadata.db` created before the `documents` table existed may contain orphaned chunk rows (for example, `Ideal Resume Structure`). The next full successful `/sync-drive` run automatically reconciles them safely via `list_indexed_doc_ids()`.
- **Local single-process design**: Designed for local/single-user development with SQLite and FAISS; concurrent multi-worker writes would require a client-server database and locking/queueing.
- **Small local LLM (`llama3.2:3b`)**: Fast and private, though less capable on complex multi-document synthesis than larger models.
- **Read-only Drive OAuth**: Supports PDF, TXT, and Google Docs; spreadsheets, slides, images, and shared-drive edge cases are not currently ingested.
- **Unauthenticated API**: Local endpoints do not enforce user auth/RBAC; add authentication before exposing publicly.

---

## Security Notes

- `credentials.json`, `token.json`, `.env`, `.venv/`, and `data/` are excluded by `.gitignore`.
- Before pushing to GitHub, verify no secrets are tracked:

```bash
git status
git ls-files | grep -E "credentials\.json|token\.json|\.env$" || echo "No secrets tracked."
```
