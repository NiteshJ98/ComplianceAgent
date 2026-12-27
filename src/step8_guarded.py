from langchain_core.messages import HumanMessage
from guardrails import FinalResult, check_input, to_final_result
from step7_loop import app

def run_compliance_check(task: str) -> FinalResult:
    problems = check_input(task)                       # 1. input guardrail: no LLM call if it fails
    if problems:
        return FinalResult(status="rejected_input", reasons=problems)

    state = app.invoke(                                # 2. the Researcher / Critic loop
        {"task": task, "messages": [HumanMessage(content=task)], "evidence": [],
         "verdict": None, "critique": None, "retries": 0, "outcome": None},
        config={"recursion_limit": 40},
    )
    return to_final_result(state)                      # 3. output guardrail + final contract

if __name__ == "__main__":
    import sys
    task = sys.argv[1] if len(sys.argv) > 1 else \
        "A clinic submitted an MRI claim with no prior authorization. Is the claim compliant?"
    print(run_compliance_check(task).model_dump_json(indent=2))