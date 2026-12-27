import json
from typing import Literal

from pydantic import BaseModel, Field,ValidationError,model_validator
from step1_agent import client, MODEL

class Issue(BaseModel):
    criterion: Literal["coverage","support","external_knowledge","exceptions","verdict_logic"]
    severity:Literal["blocking","minor"]
    detail: str=Field(description="What is wrong: refer to policy ID's or request topics")

class CriticReport(BaseModel):
    approved:bool
    issues: list[Issue]=Field(default_factory=list)
    suggested_queries:list[str]=Field(
        default_factory=list,
        description="Searches the Researcher should run to close gaps",
    )

    @model_validator(mode="after")
    def check_consistency(self):
        has_blocking= any(i.severity=="blocking" for i in self.issues)
        if self.approved and has_blocking:
            raise ValueError("approved=true contradicts blocking issues")
        if not self.approved and not has_blocking:
            raise ValueError("approved=false requires at least one blocking isssue")
        return self


CRITIC_PROMPT = """You are the Critic in a compliance review. You audit another agent's work.
Your job is to FIND PROBLEMS. Approve only if you cannot find a blocking issue.

You receive: the original request, the policy evidence that was retrieved, and a proposed verdict.
You have no other information. Judge ONLY from what you are given.

Rubric (check every item):
1. coverage: every distinct topic or claim in the request is addressed by at least one evidence item.
   A topic with no evidence is a blocking issue.
2. support: the verdict follows from the cited clauses, and each citation really supports the claim made.
3. external_knowledge: the reasoning relies only on the evidence, with no outside assumptions.
4. exceptions: if any evidence text refers to another policy, an exception, or a condition
   ("unless", "except", "as described in Policy X") whose text is NOT in the evidence, that is a blocking issue.
5. verdict_logic: pass/fail/needs_more_info is correct given the evidence. 'needs_more_info' is only
   acceptable if the evidence is truly absent, not merely because the search was too narrow.

Reply with ONLY a JSON object matching this schema:
""" + json.dumps(CriticReport.model_json_schema()) + """
For every blocking issue, add one or more queries to suggested_queries that would fix it.
If approved is true, issues may contain only 'minor' items."""


def review(packet: dict, max_retries:int=2)-> CriticReport:
    messages=[
        {"role":"system","content": CRITIC_PROMPT},
        {"role":"user","content":json.dumps(packet,indent=2, default=lambda o:o.model_dump() if hasattr(o,"model_dump") else str(o),)},
    ]
    for attempt in range(max_retries+1):
        resp= client.chat.completions.create(
            model=MODEL,messages=messages, temperature=0,
            response_format={"type":"json_object"},
        )
        raw= resp.choices[0].message.content
        try:
            return CriticReport.model_validate_json(raw)
        except ValidationError as e:
            print(f"[critic attempt {attempt}] rejected: {e.errors()[0]['msg']}")
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"Invalid: {e}. Return corrected JSON only."})
    raise RuntimeError("Critic failed to produce a valid report.")