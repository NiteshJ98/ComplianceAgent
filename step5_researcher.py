import operator
from typing import Annotated, Optional, TypedDict
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from policy_store import search_policy_hits
from step2_verdict import Verdict,get_verdict
load_dotenv()

class Evidence(BaseModel):
    query:str
    policy_id: str
    text:str
    text:str
    distance:float

class ComplianceState(TypedDict):
    task:str
    messages:Annotated[list,add_messages]
    evidence: Annotated[list[Evidence],operator.add]
    verdict: Optional[Verdict]

@tool
def search_policy_tool(query:str)->str:
    """Search  the insurance policy for clauses relevant to a query."""
    ...


RESEARCHER_PROMPT=(
    "You are the Researcher in a compliance review. Your ONLY job is to find policy "
    "clauses relevant to the request using the search_policy_tool. Search separately "
    "for each distinct topic in the request. Do NOT give a verdict or an answer. "
    "When you have gathered enough evidence, reply with the single word DONE."
)

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0).bind_tools([search_policy_tool])

def researcher(state: ComplianceState)->dict:
    reply = llm.invoke([SystemMessage(content=RESEARCHER_PROMPT)] +state["messages"])
    return {"messages":[reply]}

def tools_node(state:ComplianceState)->dict:
    """Run each tool call, and record structured evidence in state."""
    last= state["messages"][-1]
    tool_msgs, new_evidence = [],[]
    for call in last.tool_calls:
        query = call["args"]["query"]
        hits = search_policy_hits(query)
        new_evidence +=[Evidence(query=query, **h) for h in hits]
        content = "\n".join(f"[Policy {h['policy_id']}] {h['text']}" for h in hits) \
                  or "No matching policy found."
        tool_msgs.append(ToolMessage(content=content, tool_call_id=call["id"]))
        return {"messages":tool_msgs, "evidence":new_evidence}

def finalize(state:ComplianceState)->dict:
    """Turn collected evidence into a validated, grounded verdict"""
    seen, texts=set(),[]
    for e in state["evidence"]:
        if e.policy_id not in seen:
            seen.add(e.policy_id)
            texts.append(f"[Policy {e.policy_id}] {e.text}")
    return {"verdict": get_verdict(state["task"],texts)}

def route(state:ComplianceState)-> str:
    return "tools" if state["messages"][-1].tool_calls else "finalize"


g = StateGraph(ComplianceState)
g.add_node("researcher", researcher)
g.add_node("tools", tools_node)
g.add_node("finalize", finalize)
g.add_edge(START, "researcher")
g.add_conditional_edges("researcher", route, {"tools": "tools", "finalize": "finalize"})
g.add_edge("tools", "researcher")
g.add_edge("finalize", END)
app = g.compile()

if __name__== "__main__":
    import sys
    task = sys.argv[1] if (len(sys.argv)>1) else \
        "A clinic submitted an MRI claim with no prior authorization. Is the claim compliant?"
    result = app.invoke(
        {"task":task,"messages": [HumanMessage(content=task)], "evidence": [], "verdict": None},
        config={"recursion_limit":12},
    )
    print("\n=== Evidence collected ===")
    '''for e in result["evidence"]:
        print(f"  policy {e.policy_id}  distance={e.distance}  (query: {e.query!r})")'''
    print("\n=== Verdict ===")
    print(result["verdict"].model_dump_json(indent=2))
