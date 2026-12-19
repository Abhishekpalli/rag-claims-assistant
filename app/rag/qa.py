"""Document-grounded Q&A with citations.

    question -> query rephrasing (LLM: standalone question + keyword variant)
             -> hybrid retrieval for each variant, merged
             -> grounding gate (refuse if nothing relevant)
             -> answer with numbered citations (structured output), citations validated against
                the passages actually shown to the model
"""
from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from app.rag.index import Hit, Index


class Rephrased(BaseModel):
    standalone: str = Field(description="The question rewritten to stand alone, with abbreviations expanded")
    keywords: str = Field(description="5-10 search keywords, including likely synonyms")


class CitedAnswer(BaseModel):
    answer: str = Field(description="Answer using only the passages; put [n] after each claim")
    citations: list[int] = Field(description="Passage numbers used")
    answerable: bool = Field(description="False if the passages don't contain the answer")


REPHRASE = "Rewrite this question for searching an insurance policy document library.\nQuestion: {q}"
ANSWER = """Answer the question using ONLY the numbered passages below. Cite passages as [n] after each
claim. If the passages don't contain the answer, set answerable to false and say what is missing.

{passages}

Question: {q}"""

NOT_FOUND = "I couldn't find this in the documents."


@dataclass
class QAResult:
    question: str
    answer: str
    sources: list[dict] = field(default_factory=list)
    answerable: bool = True
    queries: list[str] = field(default_factory=list)


class RAGAssistant:
    def __init__(self, index: Index, llm, k: int = 5, min_dense: float = 0.08, rephrase: bool = True):
        self.index, self.k, self.min_dense, self.rephrase = index, k, min_dense, rephrase
        self.rephraser = llm.with_structured_output(Rephrased, method="json_schema") if rephrase else None
        self.answerer = llm.with_structured_output(CitedAnswer, method="json_schema")

    def retrieve(self, question: str) -> tuple[list[Hit], list[str]]:
        queries = [question]
        if self.rephraser:
            r: Rephrased = self.rephraser.invoke(REPHRASE.format(q=question))
            queries += [r.standalone, r.keywords]
        best: dict[int, Hit] = {}
        for q in queries:
            for h in self.index.search(q, self.k):
                if h.chunk.id not in best or h.score > best[h.chunk.id].score:
                    best[h.chunk.id] = h
        hits = sorted(best.values(), key=lambda h: -h.score)[: self.k]
        return hits, queries

    def ask(self, question: str) -> QAResult:
        hits, queries = self.retrieve(question)
        if not hits or max(h.dense for h in hits) < self.min_dense:
            return QAResult(question, NOT_FOUND, [], False, queries)
        passages = "\n\n".join(f"[{i}] ({h.chunk.cite()})\n{h.chunk.text}" for i, h in enumerate(hits, 1))
        out: CitedAnswer = self.answerer.invoke(ANSWER.format(passages=passages, q=question))
        valid = [n for n in dict.fromkeys(out.citations) if 1 <= n <= len(hits)]  # drop invented citations
        sources = [{"n": n, "source": hits[n - 1].chunk.cite(), "text": hits[n - 1].chunk.text} for n in valid]
        if not out.answerable:
            return QAResult(question, out.answer or NOT_FOUND, [], False, queries)
        return QAResult(question, out.answer, sources, True, queries)
