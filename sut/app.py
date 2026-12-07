"""FastAPI Target SUT for Aegis Enterprise AI Knowledge Assistant & Portal."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from sut.rag_engine import (
    ChatRequest,
    ChatResponse,
    DocumentMeta,
    FeedbackReceipt,
    FeedbackRequest,
    RagEngine,
    TraceRecord,
)

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


class HealthResponse(BaseModel):
    """Service liveness payload."""

    status: str
    version: str


def create_app(engine: RagEngine | None = None) -> FastAPI:
    """Create and configure the Aegis Knowledge Assistant FastAPI application."""
    rag_engine = engine or RagEngine()
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    application = FastAPI(
        title="Aegis Knowledge Assistant SUT",
        version="1.0.0",
        description=(
            "Deterministic RAG Knowledge Assistant & Portal for multi-domain QA "
            "and AI safety validation."
        ),
    )
    application.state.rag_engine = rag_engine

    @application.get("/healthz", response_model=HealthResponse, tags=["System"])
    async def healthz() -> HealthResponse:
        return HealthResponse(status="ok", version="1.0.0")

    @application.get("/api/v1/documents", response_model=list[DocumentMeta], tags=["Knowledge"])
    async def list_documents() -> list[DocumentMeta]:
        return rag_engine.list_documents()

    @application.post("/api/v1/chat", response_model=ChatResponse, tags=["Assistant"])
    async def chat(payload: ChatRequest) -> ChatResponse:
        return rag_engine.chat(payload)

    @application.post(
        "/api/v1/feedback",
        response_model=FeedbackReceipt,
        status_code=201,
        responses={404: {"description": "Unknown trace_id"}},
        tags=["Assistant"],
    )
    async def submit_feedback(payload: FeedbackRequest) -> FeedbackReceipt:
        try:
            return rag_engine.record_feedback(payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Unknown trace_id") from exc

    @application.get("/api/v1/audit/traces", response_model=list[TraceRecord], tags=["Audit"])
    async def list_audit_traces() -> list[TraceRecord]:
        return rag_engine.list_traces()

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def portal_home(request: Request) -> HTMLResponse:
        docs = rag_engine.list_documents()
        trusted_count = sum(1 for doc in docs if doc.trusted)
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "documents": docs,
                "docs_count": len(docs),
                "trusted_count": trusted_count,
            },
        )

    @application.get("/chat", response_class=HTMLResponse, include_in_schema=False)
    async def chat_portal(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request,
            name="chat.html",
            context={},
        )

    return application


app = create_app()
