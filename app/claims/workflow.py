"""AI insurance claims workflow (LangGraph).

    START -> extract -> check_completeness --missing--> request_info -> END
                                 |
                                 ok
                                 v
                           apply_rules -> route -> END
                                           (auto_approve | manual_review | refer_siu | reject)

- extract: Claude turns a free-text claim (email, form, transcript) into a validated `ClaimData`
  (structured output); unknown fields stay null rather than guessed
- check_completeness: required fields present?
- apply_rules: deterministic business rules from the policy record + claims-handling guide
  (active policy, covered peril, limits, deductibles, reporting window, police report, fraud
  indicators, duplicates). Each rule produces a finding with a severity and the clause it comes from.
- route: hard failures -> reject; fraud indicators -> refer to the special investigations unit;
  any other exception or amount >= $2,000 -> manual review; else auto-approve with the payable amount.
The LLM never makes the decision; it only extracts. Decisions are explainable and testable.
"""
from __future__ import annotations

import json
from datetime import date
from enum import Enum
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.guardrails import mask_pii


class ClaimType(str, Enum):
    collision = "collision"
    theft = "theft"
    glass = "glass"
    weather = "weather"
    fire = "fire"
    storm = "storm"
    water = "water"
    other = "other"


class ClaimData(BaseModel):
    policy_number: str | None = Field(None, description="e.g. AM-AUTO-1001")
    claimant_name: str | None = None
    claim_type: ClaimType | None = Field(None, description="Peril that caused the loss")
    incident_date: date | None = None
    reported_date: date | None = Field(None, description="Date the claim was reported, if stated")
    amount_usd: float | None = Field(None, description="Amount claimed, in USD")
    police_report_number: str | None = None
    description: str = Field(description="One-sentence neutral summary of what happened")


class Severity(str, Enum):
    info = "info"
    exception = "exception"     # needs a human
    fraud = "fraud"             # refer to SIU
    reject = "reject"           # hard failure


class Finding(BaseModel):
    rule: str
    severity: Severity
    message: str
    clause: str | None = None


class Decision(str, Enum):
    auto_approve = "auto_approve"
    manual_review = "manual_review"
    refer_siu = "refer_siu"
    reject = "reject"
    request_info = "request_info"


class ClaimOutcome(BaseModel):
    decision: Decision
    claim: ClaimData | None
    findings: list[Finding]
    payable_usd: float | None = None
    missing_fields: list[str] = []
    summary: str


REQUIRED = ["policy_number", "claim_type", "incident_date", "amount_usd"]
DEDUCTIBLES = {("auto", "collision"): 500, ("auto", "glass"): 250, ("auto", "theft"): 1000,
               ("home", "water"): 1500}
DEFAULT_DEDUCTIBLE = {"auto": 500, "home": 1000}
AUTO_APPROVE_LIMIT = 2000
REPORT_WINDOW_DAYS = 30
SIU_LATE_DAYS = 60

EXTRACT_PROMPT = """Extract the insurance claim details from the message below. Use null for anything not
stated; do not guess. Dates as YYYY-MM-DD. If no reported date is given, use null.

Message:
{text}"""


def load_policies(path: str | Path) -> dict[str, dict]:
    return {p["policy_number"]: p for p in json.loads(Path(path).read_text())}


def apply_rules(c: ClaimData, policy: dict | None, history: list[dict] | None = None,
                today: date | None = None) -> tuple[list[Finding], float | None]:
    f: list[Finding] = []
    history = history or []
    if policy is None:
        return [Finding(rule="policy_exists", severity=Severity.reject,
                        message=f"No policy found with number {c.policy_number}.")], None

    start, end = date.fromisoformat(policy["start_date"]), date.fromisoformat(policy["end_date"])
    if not (start <= c.incident_date <= end):
        f.append(Finding(rule="policy_active", severity=Severity.reject,
                         message=f"Policy was not active on {c.incident_date} (cover {start} to {end}).",
                         clause="Claims Handling Guide: Rejections"))
    if c.claim_type.value not in policy["covered"]:
        f.append(Finding(rule="peril_covered", severity=Severity.reject,
                         message=f"'{c.claim_type.value}' is not covered by this policy "
                                 f"(covered: {', '.join(policy['covered'])}).",
                         clause="Policy wording §1"))
    if c.amount_usd > policy["coverage_limit_usd"]:
        f.append(Finding(rule="coverage_limit", severity=Severity.exception,
                         message=f"Amount ${c.amount_usd:,.0f} exceeds the ${policy['coverage_limit_usd']:,} limit; "
                                 "payable amount is capped."))

    reported = c.reported_date or today or date.today()
    delay = (reported - c.incident_date).days
    if delay < 0:
        f.append(Finding(rule="dates_consistent", severity=Severity.exception,
                         message="Reported date is before the incident date."))
    elif delay > SIU_LATE_DAYS:
        f.append(Finding(rule="late_report", severity=Severity.fraud,
                         message=f"Reported {delay} days after the incident (over {SIU_LATE_DAYS}).",
                         clause="Claims Handling Guide: Fraud indicators"))
    elif delay > REPORT_WINDOW_DAYS:
        f.append(Finding(rule="report_window", severity=Severity.exception,
                         message=f"Reported {delay} days after the incident (window is {REPORT_WINDOW_DAYS}).",
                         clause="Policy wording §4"))

    if c.claim_type == ClaimType.theft and c.amount_usd > 5000 and not c.police_report_number:
        f.append(Finding(rule="police_report", severity=Severity.exception,
                         message="Theft over $5,000 needs a police report number.", clause="Auto policy §4"))

    if (c.incident_date - start).days < 30:
        f.append(Finding(rule="new_policy", severity=Severity.fraud,
                         message=f"Incident {(c.incident_date - start).days} days after the policy started.",
                         clause="Claims Handling Guide: Fraud indicators"))
    prior = policy.get("prior_claims_usd") or []
    if prior and c.amount_usd > 3 * (sum(prior) / len(prior)):
        f.append(Finding(rule="amount_outlier", severity=Severity.fraud,
                         message=f"Amount is over 3x the average previous claim (${sum(prior) / len(prior):,.0f}).",
                         clause="Claims Handling Guide: Fraud indicators"))
    for h in history:
        if (h.get("policy_number") == c.policy_number and h.get("incident_date") == str(c.incident_date)
                and abs(float(h.get("amount_usd", -1)) - c.amount_usd) < 0.01):
            f.append(Finding(rule="duplicate", severity=Severity.fraud,
                             message="Same policy, incident date and amount were already claimed.",
                             clause="Claims Handling Guide: Fraud indicators"))
            break

    deductible = DEDUCTIBLES.get((policy["product"], c.claim_type.value), DEFAULT_DEDUCTIBLE[policy["product"]])
    payable = max(0.0, min(c.amount_usd, policy["coverage_limit_usd"]) - deductible)
    f.append(Finding(rule="deductible", severity=Severity.info,
                     message=f"Deductible ${deductible:,} applied; payable ${payable:,.2f}."))
    return f, round(payable, 2)


def decide(findings: list[Finding], amount: float) -> Decision:
    sev = {x.severity for x in findings}
    if Severity.reject in sev:
        return Decision.reject
    if Severity.fraud in sev:
        return Decision.refer_siu
    if Severity.exception in sev or amount >= AUTO_APPROVE_LIMIT:
        return Decision.manual_review
    return Decision.auto_approve


class ClaimState(TypedDict, total=False):
    text: str
    claim: ClaimData
    missing: list[str]
    findings: list[Finding]
    payable: float | None
    outcome: ClaimOutcome


def build_claims_workflow(llm, policies: dict[str, dict], history: list[dict] | None = None,
                          today: date | None = None):
    extractor = llm.with_structured_output(ClaimData, method="json_schema")

    def extract(s: ClaimState) -> ClaimState:
        return {"claim": extractor.invoke(EXTRACT_PROMPT.format(text=s["text"]))}

    def check_completeness(s: ClaimState) -> ClaimState:
        return {"missing": [k for k in REQUIRED if getattr(s["claim"], k) in (None, "")]}

    def request_info(s: ClaimState) -> ClaimState:
        miss = s["missing"]
        return {"outcome": ClaimOutcome(
            decision=Decision.request_info, claim=s["claim"], findings=[], missing_fields=miss,
            summary="Please provide: " + ", ".join(m.replace("_", " ") for m in miss) + ".")}

    def rules(s: ClaimState) -> ClaimState:
        c = s["claim"]
        findings, payable = apply_rules(c, policies.get((c.policy_number or "").upper()), history, today)
        return {"findings": findings, "payable": payable}

    def route(s: ClaimState) -> ClaimState:
        c, findings = s["claim"], s["findings"]
        d = decide(findings, c.amount_usd)
        reasons = [x.message for x in findings if x.severity != Severity.info]
        summary = {
            Decision.auto_approve: f"Approved automatically. Pay ${s['payable']:,.2f}.",
            Decision.manual_review: "Needs a claims handler: " + "; ".join(reasons or ["amount over auto-approval limit"]),
            Decision.refer_siu: "Refer to special investigations: " + "; ".join(reasons),
            Decision.reject: "Reject: " + "; ".join(reasons),
        }[d]
        return {"outcome": ClaimOutcome(decision=d, claim=c, findings=findings,
                                        payable_usd=s["payable"] if d != Decision.reject else 0.0,
                                        summary=mask_pii(summary))}

    g = StateGraph(ClaimState)
    for n, fn in [("extract", extract), ("check_completeness", check_completeness),
                  ("request_info", request_info), ("apply_rules", rules), ("route", route)]:
        g.add_node(n, fn)
    g.add_edge(START, "extract")
    g.add_edge("extract", "check_completeness")
    g.add_conditional_edges("check_completeness", lambda s: "request_info" if s["missing"] else "apply_rules",
                            ["request_info", "apply_rules"])
    g.add_edge("request_info", END)
    g.add_edge("apply_rules", "route")
    g.add_edge("route", END)
    return g.compile()
