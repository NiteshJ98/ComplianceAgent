from typing import Optional
from langgraph.graph import END, START, StateGraph
from langchain_core.messages import HumanMessage

from step5_researcher import (ComplianceState, researcher, tools_node, finalize, route)
from critic import CriticReport, review

class ReviewedState(ComplianceState):
    critique: Optional[CriticReport]

def critic_node(state: ReviewedState) -> dict:
    # Context isolation: the Critic gets a clean packet, NOT the Researcher's chat or prompt.
    seen, evidence = set(), []
    for e in state["evidence"]:
        if e.policy_id not in seen:
            seen.add(e.policy_id)
            evidence.append({"policy_id": e.policy_id, "text": e.text})
    packet = {
        "request": state["task"],
        "evidence": evidence,
        "proposed_verdict": state["verdict"].model_dump(),
    }
    return {"critique": review(packet)}

g = StateGraph(ReviewedState)
g.add_node("researcher", researcher)
g.add_node("tools", tools_node)
g.add_node("finalize", finalize)
g.add_node("critic", critic_node)
g.add_edge(START, "researcher")
g.add_conditional_edges("researcher", route, {"tools": "tools", "finalize": "finalize"})
g.add_edge("tools", "researcher")
g.add_edge("finalize", "critic")
g.add_edge("critic", END)
app = g.compile()

if __name__ == "__main__":
    import sys
    task = sys.argv[1] if len(sys.argv) > 1 else \
        "A clinic submitted an MRI claim with no prior authorization. Is the claim compliant?"
    result = app.invoke(
        {"task": task, "messages": [HumanMessage(content=task)],
         "evidence": [], "verdict": None, "critique": None},
        config={"recursion_limit": 12},
    )
    print("\n=== Researcher's verdict ===")
    print(result["verdict"].model_dump_json(indent=2))
    print("\n=== Critic's report ===")
    print(result["critique"].model_dump_json(indent=2))