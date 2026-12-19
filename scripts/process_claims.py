"""Run every sample claim in data/claims through the workflow and print the decisions.

    CLAIMS_TODAY=2025-11-10 python scripts/process_claims.py
"""
import os
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.claims.workflow import build_claims_workflow, load_policies  # noqa: E402
from app.llm import ROOT, get_llm  # noqa: E402

today = date.fromisoformat(os.getenv("CLAIMS_TODAY", str(date.today())))
wf = build_claims_workflow(get_llm(), load_policies(ROOT / "data" / "policies.json"), today=today)
for p in sorted((ROOT / "data" / "claims").glob("*.txt")):
    out = wf.invoke({"text": p.read_text()})["outcome"]
    print(f"{p.name:<32} {out.decision.value:<14} payable={out.payable_usd}  {out.summary}")
