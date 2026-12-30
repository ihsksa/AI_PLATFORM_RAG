"""Application configuration loaded from environment variables."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# Project root directory (parent of the app/ package).
BASE_DIR = Path(__file__).resolve().parent.parent

# Load variables from a local .env file if present (never commit .env).
load_dotenv(BASE_DIR / ".env")


def _resolve_path(env_name: str, default_relative: str) -> str:
    """Resolve a path from an environment variable relative to BASE_DIR."""
    raw_value = os.getenv(env_name, default_relative).strip()
    path = Path(raw_value)
    if not path.is_absolute():
        path = BASE_DIR / path
    return str(path)


def _get_bool(env_name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable safely."""
    raw_value = os.getenv(env_name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


# Ollama configuration
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "180"))

# Retrieval & RAG configuration
TOP_K = int(os.getenv("TOP_K", "4"))
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "12"))
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.55"))
RELATIVE_SCORE_GAP = float(os.getenv("RELATIVE_SCORE_GAP", "0.10"))
NEAR_DUPLICATE_THRESHOLD = float(os.getenv("NEAR_DUPLICATE_THRESHOLD", "0.85"))

# Processing & Chunking configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "140"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "30"))
OCR_MIN_CHARS = int(os.getenv("OCR_MIN_CHARS", "30"))

# Sync configuration
CLEANUP_RAW_ON_DELETE = _get_bool("CLEANUP_RAW_ON_DELETE", False)

# Google Drive configuration (local secret files, excluded from Git)
GOOGLE_CREDENTIALS_FILE = _resolve_path(
    "GOOGLE_CREDENTIALS_FILE",
    "credentials.json",
)
GOOGLE_TOKEN_FILE = _resolve_path(
    "GOOGLE_TOKEN_FILE",
    "token.json",
)

# Storage paths
DATA_DIR = _resolve_path("DATA_DIR", "data")
RAW_DIR = _resolve_path("RAW_DIR", os.path.join(DATA_DIR, "raw"))
INDEX_DIR = _resolve_path("INDEX_DIR", os.path.join(DATA_DIR, "index"))
DATABASE_PATH = _resolve_path(
    "DATABASE_PATH",
    os.path.join(DATA_DIR, "metadata.db"),
)

# Logging configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()


def configure_logging() -> None:
    """Configure readable structured logging across the application."""
    root_logger = logging.getLogger()
    level = getattr(logging, LOG_LEVEL, logging.INFO)

    if not root_logger.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    else:
        root_logger.setLevel(level)
