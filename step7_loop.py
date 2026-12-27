from typing import Literal, Optional
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from step5_researcher import researcher, tools_node, finalize, route
from step6_critic import ReviewedState, critic_node

MAX_RETRIES = 2          # business rule: how many times the Critic may send work back

class LoopState(ReviewedState):
    retries: int                                          # no reducer: each update overwrites
    outcome: Optional[Literal["approved", "escalated"]]

# ---------- Routing after the Critic ----------
def after_critic(state: LoopState) -> str:
    if state["critique"].approved:
        return "approve"
    if state["retries"] < MAX_RETRIES:
        return "retry"
    return "escalate"

# ---------- New nodes ----------
def prepare_retry(state: LoopState) -> dict:
    c = state["critique"]
    issues = "\n".join(f"- [{i.criterion}] {i.detail}" for i in c.issues if i.severity == "blocking")
    queries = "\n".join(f"- {q}" for q in c.suggested_queries) or "- (none suggested)"
    feedback = (
        "The Critic rejected your evidence. Fix these problems by searching with search_policy_tool:\n"
        f"{issues}\nSuggested searches:\n{queries}\n"
        "When you have the missing evidence, reply DONE."
    )
    return {"retries": state["retries"] + 1,
            "messages": [HumanMessage(content=feedback)]}

def approve(state: LoopState) -> dict:
    return {"outcome": "approved"}

def escalate(state: LoopState) -> dict:
    return {"outcome": "escalated"}      # a human reviews; the last verdict and critique stay in state

# ---------- Graph ----------
g = StateGraph(LoopState)
g.add_node("researcher", researcher)
g.add_node("tools", tools_node)
g.add_node("finalize", finalize)
g.add_node("critic", critic_node)
g.add_node("prepare_retry", prepare_retry)
g.add_node("approve", approve)
g.add_node("escalate", escalate)

g.add_edge(START, "researcher")
g.add_conditional_edges("researcher", route, {"tools": "tools", "finalize": "finalize"})
g.add_edge("tools", "researcher")
g.add_edge("finalize", "critic")
g.add_conditional_edges("critic", after_critic,
                        {"approve": "approve", "retry": "prepare_retry", "escalate": "escalate"})
g.add_edge("prepare_retry", "researcher")
g.add_edge("approve", END)
g.add_edge("escalate", END)
app = g.compile()

if __name__ == "__main__":
    import sys
    task = sys.argv[1] if len(sys.argv) > 1 else \
        "A CT scan was performed in the ER with no prior authorization. Is it compliant?"
    start = {"task": task, "messages": [HumanMessage(content=task)], "evidence": [],
             "verdict": None, "critique": None, "retries": 0, "outcome": None}

    final = None
    for mode, data in app.stream(start, config={"recursion_limit": 40},
                                 stream_mode=["updates", "values"]):
        if mode == "updates":
            print("->", ", ".join(data.keys()))
        else:
            final = data

    print("\n=== Outcome:", final["outcome"], "| retries used:", final["retries"], "===")
    print("Evidence:", sorted({e.policy_id for e in final["evidence"]}))
    print("\nVerdict:", final["verdict"].model_dump_json(indent=2))
    print("\nLast critique:", final["critique"].model_dump_json(indent=2))