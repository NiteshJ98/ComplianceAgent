import hashlib
from datetime import datetime, timezone
from pydantic import BaseModel, Field
from guardrails import FinalResult

# ---------- Report model ----------
class Round(BaseModel):
    number: int
    queries: list[str] = Field(default_factory=list)
    clauses_retrieved: list[str] = Field(default_factory=list)
    proposed_verdict: str = ""
    critic_approved: bool | None = None
    critic_issues: list[str] = Field(default_factory=list)

class AuditReport(BaseModel):
    report_id: str
    created_at: str
    request: str
    status: str
    reasons: list[str]
    verdict_reasoning: str | None
    citations: list[dict]          # policy_id + exact quote
    evidence: list[dict]           # every clause considered, with match distance and the queries that found it
    rounds: list[Round]
    config: dict
    policy_document: dict

# ---------- Trail: built from LangGraph's update stream ----------
class TrailBuilder:
    """Feed it each (node, update) from app.stream(); it assembles one Round per Researcher/Critic cycle."""
    def __init__(self):
        self.rounds: list[Round] = []
        self.current = Round(number=1)

    def add(self, node: str, delta: dict):
        if node == "researcher":
            for call in getattr(delta["messages"][-1], "tool_calls", []) or []:
                self.current.queries.append(call["args"]["query"])
        elif node == "tools":
            for e in delta.get("evidence", []):
                if e.policy_id not in self.current.clauses_retrieved:
                    self.current.clauses_retrieved.append(e.policy_id)
        elif node == "finalize":
            self.current.proposed_verdict = delta["verdict"].verdict
        elif node == "critic":
            c = delta["critique"]
            self.current.critic_approved = c.approved
            self.current.critic_issues = [f"[{i.criterion}/{i.severity}] {i.detail}" for i in c.issues]
            self.rounds.append(self.current)
            self.current = Round(number=len(self.rounds) + 1)

# ---------- Builder: no LLM involved ----------
def _sha256(path: str) -> str:
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()
    except FileNotFoundError:
        return "unavailable"

def build_report(task: str, final_state: dict | None, result: FinalResult,
                 rounds: list[Round], config: dict, policy_path: str) -> AuditReport:
    now = datetime.now(timezone.utc)
    evidence = []
    if final_state:
        by_id: dict[str, dict] = {}
        for e in final_state["evidence"]:
            d = by_id.setdefault(e.policy_id, {"policy_id": e.policy_id, "text": e.text,
                                               "distance": e.distance, "found_by": []})
            d["distance"] = min(d["distance"], e.distance)
            if e.query not in d["found_by"]:
                d["found_by"].append(e.query)
        evidence = sorted(by_id.values(), key=lambda d: d["policy_id"])
    v = result.verdict or result.draft_verdict
    return AuditReport(
        report_id=now.strftime("%Y%m%d-%H%M%S"),
        created_at=now.isoformat(timespec="seconds"),
        request=task,
        status=result.status,
        reasons=result.reasons,
        verdict_reasoning=v.reasoning if v else None,
        citations=[c.model_dump() for c in v.citations] if v else [],
        evidence=evidence,
        rounds=rounds,
        config=config,
        policy_document={"file": policy_path, "sha256": _sha256(policy_path)},
    )

# ---------- Renderer ----------
def _cell(s) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")

LABELS = {"compliant": "COMPLIANT", "non_compliant": "NON-COMPLIANT",
          "needs_human_review": "NEEDS HUMAN REVIEW (no automated decision was made)",
          "rejected_input": "REQUEST REJECTED BEFORE ANALYSIS"}

def render_markdown(r: AuditReport) -> str:
    L = ["# Compliance Review Report", "",
         f"**Report ID:** {r.report_id}  ", f"**Generated (UTC):** {r.created_at}  ",
         f"**Outcome:** {LABELS[r.status]}", "", "## Request", "", f"> {r.request}", "",
         "## Decision", ""]
    if r.status in ("compliant", "non_compliant"):
        L += [f"**Justification:** {r.verdict_reasoning}", ""]
    else:
        L += ["**Reasons:**"] + [f"- {x}" for x in r.reasons] + [""]
        if r.verdict_reasoning:
            L += [f"*Draft reasoning (not authoritative):* {r.verdict_reasoning}", ""]
    if r.citations:
        L += ["## Supporting clauses", "", "| Policy | Quote |", "|---|---|"]
        L += [f"| {_cell(c['policy_id'])} | {_cell(c['quote'])} |" for c in r.citations] + [""]
    if r.evidence:
        L += ["## Evidence considered", "", "| Policy | Match distance | Found by search |", "|---|---|---|"]
        L += [f"| {e['policy_id']} | {e['distance']} | {_cell('; '.join(e['found_by']))} |" for e in r.evidence] + [""]
    if r.rounds:
        L += ["## Review history", ""]
        for rd in r.rounds:
            verdict = "approved" if rd.critic_approved else "rejected"
            L += [f"**Round {rd.number}** - searched: {', '.join(rd.queries) or '(none)'}; "
                  f"retrieved: {', '.join(rd.clauses_retrieved) or '(none)'}; "
                  f"proposed verdict: {rd.proposed_verdict}; Critic {verdict}."]
            L += [f"  - {i}" for i in rd.critic_issues] + [""]
    L += ["## System details", ""] + [f"- {k}: {v}" for k, v in r.config.items()]
    L += [f"- policy document: {r.policy_document['file']} (sha256 {r.policy_document['sha256']})", ""]
    return "\n".join(L)