"""FastAPI endpoints for health checks, Drive sync, and RAG question answering."""

import logging

from fastapi import APIRouter, HTTPException
import httpx
from pydantic import BaseModel, Field

from app.connectors.auth import DriveAuthError
from app.connectors.gdrive import DriveAPIError
from app.embedding.embedder import EmbeddingError
from app.services.ingestion import ingest_drive_documents
from app.services.rag import UpstreamServiceError, answer_question

logger = logging.getLogger(__name__)

router = APIRouter()


class AskRequest(BaseModel):
    question: str = Field(..., description="Natural-language question about indexed documents.")


class SourceItem(BaseModel):
    doc_id: str | None = None
    file_name: str
    section: str
    sections: list[str] = Field(default_factory=list)
    pages: list[int] = Field(default_factory=list)
    similarity: float


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]


@router.get("/health")
def health_check():
    """Return API liveness status."""
    return {
        "status": "healthy",
        "message": "AI Platform RAG API is running",
    }


@router.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    """Answer a question using indexed Google Drive documents."""
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    try:
        return answer_question(question)

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    except httpx.RequestError:
        logger.error("Unable to reach Ollama service.")
        raise HTTPException(
            status_code=503,
            detail="Ollama is unavailable. Please check that it is running.",
        )

    except (httpx.HTTPStatusError, UpstreamServiceError, EmbeddingError):
        logger.error("Upstream Ollama error during /ask request.")
        raise HTTPException(
            status_code=502,
            detail="Error communicating with the Ollama service.",
        )

    except Exception:
        logger.exception("Unexpected error while handling /ask request.")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the question.",
        )


@router.post("/sync-drive")
def sync_drive():
    """Synchronize supported Google Drive documents into the local RAG index."""
    try:
        result = ingest_drive_documents()
        return {
            "message": "Google Drive synchronization completed.",
            "summary": result,
        }

    except FileNotFoundError:
        logger.error("Google Drive OAuth credentials file is missing.")
        raise HTTPException(
            status_code=503,
            detail="Google Drive credentials are not configured on the server.",
        )

    except DriveAuthError as error:
        logger.error("Google Drive authentication error: %s", error)
        raise HTTPException(
            status_code=401,
            detail="Google Drive authentication failed. Check local OAuth credentials.",
        )

    except DriveAPIError:
        logger.error("Google Drive API request failed during sync.")
        raise HTTPException(
            status_code=502,
            detail="Error communicating with the Google Drive API.",
        )

    except httpx.RequestError:
        logger.error("Ollama service unavailable during Drive synchronization.")
        raise HTTPException(
            status_code=503,
            detail="Ollama is unavailable. Please check that it is running.",
        )

    except Exception:
        logger.exception("Unexpected error during /sync-drive.")
        raise HTTPException(
            status_code=500,
            detail="Drive synchronization failed due to an internal error.",
        )
