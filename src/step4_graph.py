from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import END,START,StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from policy_store import search_policy
load_dotenv()

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

@tool
def search_policy_tool(query:str) -> str:
    """Search the relevant policy for rules relevant to a policy"""
    return search_policy(query)

TOOLS = [search_policy_tool]

llm=ChatGroq(model="openai/gpt-oss-120b", temperature=0).bind_tools(TOOLS)

def agent_node(state:AgentState)->dict:
    reply = llm.invoke(state["messages"])
    return {"messages":[reply]}

tools_node= ToolNode(TOOLS)

def route(state:AgentState)->str:
    last=state["messages"][-1]
    return "tools" if last.tool_calls else END

graph=StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tools_node)  # <-- make sure this line exists and matches exactly

graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", route, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")

app = graph.compile()

if __name__=="__main__":
    import sys
    task=sys.argv[1] if len(sys.argv) >1 else "Does a patient need prior authorization for an MRI?"
    print(app.get_graph().draw_mermaid())
    inputs={"messages":[
        SystemMessage(content="You verify healthcare requests against policy. Use the tool; never guess rules."),
        HumanMessage(content=task),
    ]}
    for update in app.stream(inputs, config={"recursion_limit":10}, stream_mode="updates"):
        for node,delta in update.items():
            msg=delta["messages"][-1]
            print(f"\n--- node: {node} ---")
            print(msg.content or f"(tool call: {msg.tool_calls})")
