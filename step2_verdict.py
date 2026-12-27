import json
from typing import Literal
from pydantic import BaseModel, Field, ValidationError
from step1_agent import client, MODEL, TOOLS, MAX_STEPS
# from step1_agent import client, MODEL, TOOLS, search_policy, MAX_STEPS
from policy_store import search_policy


# ---------- The contract ----------
class Citation(BaseModel):
    policy_id: str = Field(description="e.g. '4.2'")
    quote: str = Field(description="Exact text copied from the evidence")

class Verdict(BaseModel):
    verdict: Literal["pass", "fail", "needs_more_info"]
    reasoning: str
    citations: list[Citation] = Field(default_factory=list)

# ---------- Phase 1: gather evidence (the Step 1 loop) ----------
def gather_evidence(task: str) -> list[str]:
    messages = [
        {"role": "system", "content": "Use the search_policy tool to find rules relevant to the request. Do not answer yet; just gather evidence."},
        {"role": "user", "content": task},
    ]
    evidence = []
    for step in range(MAX_STEPS):
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            break
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            result = search_policy(**args)
            print(f"[evidence] {args} -> {result}")
            evidence.append(result)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return evidence

# ---------- Phase 2: judge, validate, ground ----------
def get_verdict(task: str, evidence: list[str], max_retries: int = 2) -> Verdict:
    evidence_text = "\n".join(evidence) or "(no evidence found)"
    messages = [
        {"role": "system", "content": (
            "You are a compliance verifier. Reply with ONLY a JSON object matching this schema:\n"
            + json.dumps(Verdict.model_json_schema())
            + "\nUse ONLY the evidence provided. Copy citation quotes exactly. "
              "Verdict meanings: 'pass' = the request complies with policy; "
              "'fail' = the request violates policy; "
              "'needs_more_info' = evidence is insufficient to decide. "
              "If the evidence is insufficient, use 'needs_more_info'."
        )},
        {"role": "user", "content": f"Request: {task}\n\nEvidence:\n{evidence_text}"},
    ]
    for attempt in range(max_retries + 1):
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=0,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content
        problem = None
        try:
            verdict = Verdict.model_validate_json(raw)               # layer 2: schema
            fake = [c.quote for c in verdict.citations if c.quote not in evidence_text]
            if fake:                                                 # layer 3: grounding
                problem = f"These quotes are not in the evidence: {fake}"
        except ValidationError as e:
            problem = f"Schema error: {e}"

        if problem is None:
            return verdict
        print(f"[attempt {attempt}] rejected: {problem}")
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content": f"{problem}. Fix it and return JSON only."})
    raise RuntimeError("Could not get a valid, grounded verdict.")

# if __name__ == "__main__":
#     task = "Does a patient need prior authorization for an MRI?"
#     tasks=input("Please ask the query: ")
#     evidence = gather_evidence(tasks)
#     print(get_verdict(task, evidence).model_dump_json(indent=2))

if __name__ == "__main__":
    import sys
    task = sys.argv[1] if len(sys.argv) > 1 else "Does a patient need prior authorization for an MRI?"
    evidence = gather_evidence(task)
    print(get_verdict(task, evidence).model_dump_json(indent=2))

