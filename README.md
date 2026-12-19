# Advanced RAG Assistant & AI Insurance Claims Workflow

A FastAPI service with two LLM features over the same insurance document library:

1. **RAG assistant**: document-grounded Q&A with hybrid retrieval and source citations.
2. **Claims workflow**: turns a free-text claim (email, form, call notes) into structured data, runs business-rule checks, and routes the claim: auto-approve, manual review, refer to fraud investigation, reject, or request missing information.

The policies, documents and claims in this repo are **fictional samples** ("Acme Mutual").

## RAG assistant

```
question ─► rephrase (standalone + keywords) ─► hybrid retrieval ×3 ─► grounding gate ─► cited answer
                                                 dense (embeddings)        refuse if      structured output:
                                                 + BM25, fused with RRF    nothing        answer, [n] citations,
                                                                           relevant       answerable flag
```

- **Chunking** splits on markdown headings, then paragraphs, with overlap; each chunk keeps its file, section and page, so citations read like `01-auto-policy.md § 3. Deductible`
- **Hybrid retrieval**: dense vectors (offline TF-IDF+SVD by default, or `sentence-transformers` with `EMBEDDINGS=sentence-transformers`) and BM25, merged with reciprocal rank fusion
- **Query rephrasing**: Claude rewrites the question as a standalone query plus a keyword list; all three are searched
- **Citations are checked**: numbers the model cites that weren't among the passages shown to it are dropped
- **Says "not found"** instead of guessing: a retrieval-score gate before the LLM, and an `answerable` flag from the LLM

## Claims workflow (LangGraph)

```
START ─► extract ─► check_completeness ──missing──► request_info ─► END
                          │ ok
                          ▼
                     apply_rules ─► route ─► END   (auto_approve | manual_review | refer_siu | reject)
```

- **extract**: Claude → `ClaimData` (Pydantic, structured output). Unknown fields stay `null`; nothing is guessed
- **apply_rules** (deterministic, from the policy record and the claims-handling guide): policy exists and was active on the incident date · peril covered · coverage limit · deductible by product and peril · 30-day reporting window · police report for theft over $5,000 · fraud indicators (new policy < 30 days, amount > 3× previous average, duplicate claim, reported > 60 days late)
- **route**: reject > fraud referral > manual review (any exception, or ≥ $2,000) > auto-approve with the payable amount
- **The LLM only extracts; it never decides.** Every decision lists the rules that fired and the policy clause behind each

| Sample claim | Decision | Why |
|---|---|---|
| `c1` cracked windscreen, $640 | auto_approve | covered, under $2,000; pays $390 after the $250 glass deductible |
| `c2` car theft $14,500, no police report | refer_siu | > 3× previous average claim; police report also missing |
| `c3` storm damage on an expired home policy | reject | policy not active on the incident date |
| `c4` "water coming through my ceiling" | request_info | no policy number, date or amount |
| `c5` collision 15 days after the policy started | refer_siu | new-policy fraud indicator |

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env              # add ANTHROPIC_API_KEY (.env is git-ignored)
uvicorn app.api:app --reload      # http://localhost:8000/docs

curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "What is the deductible if my car is stolen?"}'
curl -X POST localhost:8000/claims/process -H 'content-type: application/json' \
     -d "{\"text\": \"$(cat data/claims/c1_simple_glass.txt)\"}"

CLAIMS_TODAY=2025-11-10 python scripts/process_claims.py   # all sample claims
python -m pytest -q                                        # 17 tests, no API key needed
docker build -t rag-claims . && docker run -e ANTHROPIC_API_KEY -p 8000:8000 rag-claims
```

Add your own documents to `docs/` (markdown, text or PDF) and `POST /ingest`.

## Layout

```
app/rag/index.py          loaders, heading-aware chunking, dense + BM25 hybrid index (RRF), persistence
app/rag/qa.py             query rephrasing, grounding gate, cited answers
app/claims/workflow.py    ClaimData schema, business rules, LangGraph workflow
app/api.py                FastAPI endpoints
app/guardrails.py         PII masking for logs
docs/, data/              fictional policy wording, policies, sample claims
```
