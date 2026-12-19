from datetime import date

import pytest

from app.claims.workflow import (ClaimData, ClaimType, Decision, apply_rules, build_claims_workflow, decide,
                                 load_policies)
from tests.conftest import ROOT

POLICIES = load_policies(ROOT / "data" / "policies.json")


def claim(**kw):
    base = dict(policy_number="AM-AUTO-1001", claimant_name="Priya Raman", claim_type=ClaimType.glass,
                incident_date=date(2025, 11, 3), reported_date=date(2025, 11, 4), amount_usd=640.0,
                description="windscreen cracked")
    return ClaimData(**{**base, **kw})


def run(c: ClaimData, fake_llm, history=None):
    wf = build_claims_workflow(fake_llm(c), POLICIES, history, today=date(2025, 11, 10))
    return wf.invoke({"text": "..."})["outcome"]


def test_small_glass_claim_auto_approved(fake_llm):
    out = run(claim(), fake_llm)
    assert out.decision == Decision.auto_approve and out.payable_usd == 390.0   # 640 - 250 glass deductible


def test_big_theft_without_police_report_goes_to_review(fake_llm):
    out = run(claim(claim_type=ClaimType.theft, amount_usd=14500, incident_date=date(2025, 10, 20),
                    reported_date=date(2025, 10, 25)), fake_llm)
    rules = {f.rule for f in out.findings}
    assert "police_report" in rules and "amount_outlier" in rules
    assert out.decision == Decision.refer_siu        # outlier is a fraud indicator, outranks review


def test_expired_policy_rejected(fake_llm):
    out = run(claim(policy_number="AM-HOME-2002", claim_type=ClaimType.storm, amount_usd=3800,
                    incident_date=date(2025, 3, 2), reported_date=date(2025, 3, 10)), fake_llm)
    assert out.decision == Decision.reject and out.payable_usd == 0.0
    assert any(f.rule == "policy_active" for f in out.findings)


def test_missing_fields_request_info(fake_llm):
    out = run(claim(policy_number=None, amount_usd=None, claim_type=ClaimType.water), fake_llm)
    assert out.decision == Decision.request_info
    assert set(out.missing_fields) == {"policy_number", "amount_usd"}


def test_new_policy_referred_to_siu(fake_llm):
    out = run(claim(policy_number="AM-AUTO-1002", claim_type=ClaimType.collision, amount_usd=6200,
                    incident_date=date(2025, 6, 25), reported_date=date(2025, 6, 27)), fake_llm)
    assert out.decision == Decision.refer_siu


def test_uncovered_peril_rejected():
    f, _ = apply_rules(claim(policy_number="AM-AUTO-1002", claim_type=ClaimType.theft, amount_usd=900,
                             incident_date=date(2025, 9, 1)), POLICIES["AM-AUTO-1002"])
    assert decide(f, 900) == Decision.reject


def test_duplicate_detected(fake_llm):
    hist = [{"policy_number": "AM-AUTO-1001", "incident_date": "2025-11-03", "amount_usd": 640.0}]
    assert run(claim(), fake_llm, hist).decision == Decision.refer_siu


def test_late_report_needs_review():
    f, _ = apply_rules(claim(incident_date=date(2025, 9, 20), reported_date=date(2025, 11, 1)),
                       POLICIES["AM-AUTO-1001"])
    assert decide(f, 640) == Decision.manual_review


def test_unknown_policy_rejected():
    f, payable = apply_rules(claim(policy_number="NOPE"), None)
    assert decide(f, 640) == Decision.reject and payable is None


@pytest.mark.parametrize("amount,expected", [(1999, Decision.auto_approve), (2000, Decision.manual_review)])
def test_auto_approval_limit(amount, expected):
    f, _ = apply_rules(claim(claim_type=ClaimType.collision, amount_usd=amount), POLICIES["AM-AUTO-1001"])
    assert decide(f, amount) == expected
