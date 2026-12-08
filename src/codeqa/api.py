"""Optional FastAPI wrapper for codeqa with local Vite CORS restriction."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from codeqa import __version__
from codeqa.answerer import DEFAULT_SCORE_THRESHOLD, create_answer_provider
from codeqa.models import Answer, IndexReport
from codeqa.retriever import HybridRetriever
from codeqa.store import index_repository, load_index

ALLOWED_VITE_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


class IndexRequest(BaseModel):
    """Request payload for POST /api/index."""

    path: str = Field(min_length=1)


class AskRequest(BaseModel):
    """Request payload for POST /api/ask."""

    path: str = Field(min_length=1)
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    threshold: float = Field(default=DEFAULT_SCORE_THRESHOLD, ge=0.0)


class HealthResponse(BaseModel):
    """Response payload for GET /api/health."""

    status: str
    version: str


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    api = FastAPI(title="CodeQA API", version=__version__)
    api.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_VITE_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @api.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__)

    @api.post("/api/index", response_model=IndexReport)
    async def index_endpoint(req: IndexRequest) -> IndexReport:
        repo = Path(req.path)
        if not repo.exists() or not repo.is_dir():
            raise HTTPException(
                status_code=404, detail=f"Repository directory not found: {req.path}"
            )
        return index_repository(repo.resolve())

    @api.post("/api/ask", response_model=Answer)
    async def ask_endpoint(req: AskRequest) -> Answer:
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question must not be empty.")
        repo = Path(req.path)
        if not repo.exists() or not repo.is_dir():
            raise HTTPException(
                status_code=404, detail=f"Repository directory not found: {req.path}"
            )
        root = repo.resolve()
        try:
            _, chunks = load_index(root)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        retriever = HybridRetriever(chunks)
        results = retriever.retrieve(question, top_k=req.top_k)
        provider = create_answer_provider(score_threshold=req.threshold, dotenv_path=root / ".env")
        return provider.answer(question, results)

    return api


app = create_app()
