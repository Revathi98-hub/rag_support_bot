"""
server.py - FastAPI REST API server

Endpoints:
  POST /ingest          - Upload and ingest a PDF
  POST /query           - Ask a question
  GET  /tickets         - List HITL tickets
  POST /tickets/resolve - Human agent resolves a ticket
  GET  /stats           - Knowledge base stats
  GET  /health          - Health check
"""
import os
import shutil
import tempfile
import uuid

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional

from config import config
from ingestion import ingest_pdf, get_collection_stats, clear_knowledge_base
from graph import run_query
from hitl import (
    list_pending_tickets,
    list_all_tickets,
    resolve_ticket,
    get_ticket,
)


# ── App Setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="RAG Customer Support Bot",
    description="A LangGraph-powered RAG support assistant with HITL escalation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response Models ─────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    session_id: Optional[str] = Field(default=None, description="Session identifier")


class QueryResponse(BaseModel):
    answer: str
    intent: str
    confidence: float
    escalated: bool
    ticket_id: Optional[str]
    escalation_reason: Optional[str]
    session_id: str


class ResolveRequest(BaseModel):
    ticket_id: str
    human_response: str = Field(..., min_length=1)


class ResolveResponse(BaseModel):
    success: bool
    message: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "model": config.LLM_MODEL}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    """Upload a PDF to the knowledge base."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        chunks_stored = ingest_pdf(tmp_path, verbose=False)
    finally:
        os.unlink(tmp_path)

    return {
        "filename": file.filename,
        "chunks_stored": chunks_stored,
        "message": f"Successfully ingested {chunks_stored} new chunks.",
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Process a user query through the RAG pipeline."""
    session_id = request.session_id or str(uuid.uuid4())[:8]

    try:
        result = run_query(request.query, session_id=session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

    return QueryResponse(
        answer=result["answer"],
        intent=result["intent"],
        confidence=result["confidence"],
        escalated=result["escalated"],
        ticket_id=result["ticket_id"],
        escalation_reason=result.get("escalation_reason"),
        session_id=session_id,
    )


@app.get("/tickets")
async def tickets(status: Optional[str] = None):
    """List HITL tickets. Use ?status=pending for pending only."""
    if status == "pending":
        return {"tickets": list_pending_tickets()}
    return {"tickets": list_all_tickets()}


@app.get("/tickets/{ticket_id}")
async def get_ticket_by_id(ticket_id: str):
    ticket = get_ticket(ticket_id.upper())
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return ticket


@app.post("/tickets/resolve", response_model=ResolveResponse)
async def resolve(request: ResolveRequest):
    """Human agent resolves a HITL ticket."""
    success = resolve_ticket(request.ticket_id.upper(), request.human_response)
    if not success:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return ResolveResponse(
        success=True,
        message=f"Ticket {request.ticket_id} resolved successfully.",
    )


@app.get("/stats")
async def stats():
    """Return knowledge base statistics."""
    return get_collection_stats()


@app.delete("/knowledge-base")
async def reset_knowledge_base():
    """Clear the entire knowledge base (use with caution)."""
    clear_knowledge_base()
    return {"message": "Knowledge base cleared successfully."}


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host=config.HOST, port=config.PORT, reload=True)
