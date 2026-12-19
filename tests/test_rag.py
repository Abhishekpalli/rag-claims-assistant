from app.rag.index import chunk_text
from app.rag.qa import CitedAnswer, NOT_FOUND, RAGAssistant, Rephrased


def test_chunking_keeps_sections_and_bounds():
    text = "# Title\n\n## Deductible\n\n" + ("word " * 400) + "\n\n## Reporting\n\nReport within 30 days."
    chunks = chunk_text("p.md", text, max_chars=500, overlap=100)
    assert {c.section for c in chunks} == {"Deductible", "Reporting"}
    assert all(len(c.text) <= 750 for c in chunks)


def test_hybrid_retrieval_finds_right_section(index):
    top = index.search("How much is the deductible for a stolen car?", k=3)
    assert any(h.chunk.section == "3. Deductible" and "auto" in h.chunk.source for h in top)
    top = index.search("unoccupied home exclusion", k=2)
    assert top[0].chunk.source == "02-home-policy.md"


def test_answer_with_valid_citations_only(index, fake_llm):
    llm = fake_llm(Rephrased(standalone="auto theft deductible", keywords="theft deductible auto"),
                   CitedAnswer(answer="Theft claims carry a $1,000 deductible [1].", citations=[1, 1, 9],
                               answerable=True))
    r = RAGAssistant(index, llm).ask("deductible if my car is stolen?")
    assert r.answerable and [s["n"] for s in r.sources] == [1]   # duplicate and out-of-range citation dropped
    assert len(r.queries) == 3


def test_unanswerable_returns_no_sources(index, fake_llm):
    llm = fake_llm(Rephrased(standalone="pet insurance", keywords="pet dog cat"),
                   CitedAnswer(answer="The documents don't cover pet insurance.", citations=[], answerable=False))
    r = RAGAssistant(index, llm).ask("Does it cover my dog's vet bills?")
    assert not r.answerable and r.sources == []


def test_grounding_gate_refuses_when_nothing_relevant(index, fake_llm):
    r = RAGAssistant(index, fake_llm(), rephrase=False, min_dense=0.99).ask("zebra quantum soup")
    assert r.answer == NOT_FOUND
