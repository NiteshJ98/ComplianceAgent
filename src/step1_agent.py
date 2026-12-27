import json,os
from dotenv import load_dotenv
from groq import Groq
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")
# load_dotenv()
print("Key loaded:", bool(os.getenv("GROQ_API_KEY")))
client=Groq()

MODEL="openai/gpt-oss-120b"
MAX_STEPS=5

POLICIES={
    "prior authorization": "MRI scans require prior authorization (Policy 4.2).",
    "emergency": "Emergency services never require prior authorization (Policy 1.1).",
}

def search_policy(query: str)->str:
    hits=[text for key, text in POLICIES.items() if key in query.lower()]
    return "\n".join(hits) or "No matching policy found."

TOOLS=[{
    "type": "function",
    "function": {
        "name": "search_policy",
        "description": "Search the insurance policy for rules relevant to a query.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}]

def run_agent(task:str)->str:
    messages=[
        {"role":"system","content":"You verify healthcare requests against policy. Use the tool; never guess rules."},
        {"role": "user", "content": task},
    ]
    for step in range(MAX_STEPS):
        resp=client.chat.completions.create(model=MODEL, messages=messages, tools = TOOLS)
        msg=resp.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            return msg.content

        for call in msg.tool_calls:
            args=json.loads(call.function.arguments)
            result=search_policy(**args)
            print(f"[step {step}] tool={call.function.name} args={args}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

        return "Stopped: hit MAX_STEPS."

if __name__ == "__main__":
    print(run_agent("Does a patient need prior authorization for an MRI?"))