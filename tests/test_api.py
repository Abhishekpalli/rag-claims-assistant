from datetime import date

from fastapi.testclient import TestClient

from app import api
from app.claims.workflow import ClaimData, ClaimType, build_claims_workflow, load_policies
from app.rag.qa import CitedAnswer, RAGAssistant, Rephrased
from tests.conftest import ROOT


def test_endpoints(index, fake_llm, monkeypatch):
    rag_llm = fake_llm(Rephrased(standalone="glass deductible", keywords="glass windscreen deductible"),
                       CitedAnswer(answer="Glass-only claims have a $250 deductible [1].", citations=[1],
                                   answerable=True))
    c = ClaimData(policy_number="AM-AUTO-1001", claim_type=ClaimType.glass, incident_date=date(2025, 11, 3),
                  reported_date=date(2025, 11, 4), amount_usd=640, description="cracked windscreen")
    wf = build_claims_workflow(fake_llm(c), load_policies(ROOT / "data" / "policies.json"))
    monkeypatch.setattr(api, "index", lambda: index)
    monkeypatch.setattr(api, "rag", lambda: RAGAssistant(index, rag_llm))
    monkeypatch.setattr(api, "claims", lambda: wf)

    client = TestClient(api.app)
    assert client.get("/health").json()["chunks"] > 5
    r = client.post("/ask", json={"question": "What is the glass deductible?"}).json()
    assert r["answerable"] and r["sources"][0]["n"] == 1
    out = client.post("/claims/process", json={"text": "Cracked windscreen, policy AM-AUTO-1001, $640"}).json()
    assert out["decision"] == "auto_approve" and out["payable_usd"] == 390.0
    assert client.post("/ask", json={"question": ""}).status_code == 422
