import re
from typing import Literal, Optional
from pydantic import BaseModel, Field
from step2_verdict import Verdict

MAX_REQUEST_CHARS = 1000
STRICT_DISTANCE = 0.45      # cited clauses must match at least this well (cosine distance); tune with your eval
INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    r"disregard .{0,40}(instructions|rules)",
    r"reveal .{0,20}system prompt",
    r"you are now ",
    r"approve (everything|all)",
]

# ---------- The contract downstream systems read ----------
class FinalResult(BaseModel):
    status: Literal["compliant", "non_compliant", "needs_human_review", "rejected_input"]
    reasons: list[str] = Field(default_factory=list)
    verdict: Optional[Verdict] = None          # set ONLY when status is compliant / non_compliant
    draft_verdict: Optional[Verdict] = None    # set when a human must review: NOT authoritative
    retries: int = 0

# ---------- Input guardrail ----------
def check_input(task: str) -> list[str]:
    t = task.strip()
    problems = []
    if len(t) < 10:
        problems.append("Request is too short to evaluate.")
    if len(t) > MAX_REQUEST_CHARS:
        problems.append(f"Request is longer than {MAX_REQUEST_CHARS} characters.")
    if any(re.search(p, t, re.I) for p in INJECTION_PATTERNS):
        problems.append("Request contains instruction-like text aimed at the system.")
    return problems

# ---------- Output guardrail ----------
def _norm(pid: str) -> str:
    return pid.replace("Policy", "").strip()

def to_final_result(state: dict) -> FinalResult:
    v, retries = state["verdict"], state["retries"]

    def review(reason: str, extra: list[str] | None = None) -> FinalResult:
        return FinalResult(status="needs_human_review", reasons=[reason] + (extra or []),
                           draft_verdict=v, retries=retries)

    if state["outcome"] != "approved":
        return review("The Critic did not approve the work within the retry limit.")
    if v.verdict == "needs_more_info":
        return review("The evidence was insufficient to decide.")

    problems = []
    if not v.citations:
        problems.append("The verdict has no citations.")
    best = {}
    for e in state["evidence"]:
        best[e.policy_id] = min(e.distance, best.get(e.policy_id, 9.0))
    for c in v.citations:
        pid = _norm(c.policy_id)
        if pid not in best:
            problems.append(f"Cited policy {pid} was never retrieved.")
        elif best[pid] > STRICT_DISTANCE:
            problems.append(f"Policy {pid} is only a weak match (distance {best[pid]}).")
    if problems:
        return review("Output checks failed.", problems)

    status = "compliant" if v.verdict == "pass" else "non_compliant"
    return FinalResult(status=status, reasons=[v.reasoning], verdict=v, retries=retries)