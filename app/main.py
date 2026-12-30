"""FastAPI application entrypoint for AI Platform RAG."""

from fastapi import FastAPI

from app.api.routes import router
from app.config import configure_logging

configure_logging()

app = FastAPI(
    title="AI Platform RAG",
    description="Google Drive powered Retrieval Augmented Generation API",
    version="1.0.0",
)

app.include_router(router)


@app.get("/")
def root():
    return {
        "message": "Welcome to AI Platform RAG",
        "docs": "/docs",
        "health": "/health",
    }
