"""FastAPI service.

    uvicorn app.api:app --reload
    POST /ask             {"question": "..."}             -> grounded answer + citations
    POST /claims/process  {"text": "...claim email..."}   -> decision, findings, payable amount
    POST /ingest                                          -> rebuild the document index
    GET  /health
"""
from __future__ import annotations

import logging
import os
import time
from datetime import date
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.claims.workflow import ClaimOutcome, build_claims_workflow, load_policies
from app.guardrails import mask_pii
from app.llm import ROOT, get_llm
from app.rag.index import Index
from app.rag.qa import RAGAssistant

DOCS = Path(os.getenv("DOCS_DIR", ROOT / "docs"))
INDEX_PATH = Path(os.getenv("INDEX_PATH", ROOT / "data" / "index.pkl"))
POLICIES = Path(os.getenv("POLICIES_PATH", ROOT / "data" / "policies.json"))

log = logging.getLogger("rag-claims")
app = FastAPI(title="RAG Assistant & Claims Workflow", version="0.1.0")


@lru_cache
def llm():
    return get_llm()


@lru_cache
def index() -> Index:
    if INDEX_PATH.exists():
        return Index.load(INDEX_PATH)
    idx = Index.build(DOCS)
    idx.save(INDEX_PATH)
    return idx


@lru_cache
def rag() -> RAGAssistant:
    return RAGAssistant(index(), llm())


@lru_cache
def claims():
    today = date.fromisoformat(os.environ["CLAIMS_TODAY"]) if os.getenv("CLAIMS_TODAY") else None
    return build_claims_workflow(llm(), load_policies(POLICIES), history=[], today=today)


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class Source(BaseModel):
    n: int
    source: str
    text: str


class AskOut(BaseModel):
    answer: str
    answerable: bool
    sources: list[Source]
    latency_s: float


class ClaimIn(BaseModel):
    text: str = Field(min_length=10, max_length=20000)


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(index().chunks)}


@app.post("/ingest")
def ingest():
    idx = Index.build(DOCS)
    idx.save(INDEX_PATH)
    index.cache_clear()
    rag.cache_clear()
    return {"documents": len({c.source for c in idx.chunks}), "chunks": len(idx.chunks)}


@app.post("/ask", response_model=AskOut)
def ask(body: AskIn):
    t0 = time.perf_counter()
    r = rag().ask(body.question)
    log.info("ask q=%r answerable=%s", mask_pii(body.question), r.answerable)
    return AskOut(answer=r.answer, answerable=r.answerable, sources=r.sources,
                  latency_s=round(time.perf_counter() - t0, 3))


@app.post("/claims/process", response_model=ClaimOutcome)
def process_claim(body: ClaimIn):
    try:
        out = claims().invoke({"text": body.text})["outcome"]
    except Exception as e:  # extraction or model failure -> a handler looks at it
        log.exception("claim processing failed")
        raise HTTPException(502, f"claim could not be processed: {type(e).__name__}") from e
    log.info("claim decision=%s policy=%s", out.decision, out.claim.policy_number if out.claim else None)
    return out
