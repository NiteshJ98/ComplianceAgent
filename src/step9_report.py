import json, os
from langchain_core.messages import HumanMessage

from guardrails import FinalResult, STRICT_DISTANCE, check_input, to_final_result
from audit import TrailBuilder, build_report, render_markdown
from step1_agent import MODEL
from step7_loop import app, MAX_RETRIES
import policy_store

POLICY_PDF = "data/sample_policy.pdf"

def run_audited_check(task: str):
    config = {"llm_model": MODEL, "max_retries": MAX_RETRIES,
              "retrieval_max_distance": policy_store.MAX_DISTANCE,
              "output_strict_distance": STRICT_DISTANCE}

    problems = check_input(task)
    if problems:
        result = FinalResult(status="rejected_input", reasons=problems)
        return result, build_report(task, None, result, [], config, POLICY_PDF)

    start = {"task": task, "messages": [HumanMessage(content=task)], "evidence": [],
             "verdict": None, "critique": None, "retries": 0, "outcome": None}
    trail, final = TrailBuilder(), None
    for mode, data in app.stream(start, config={"recursion_limit": 40},
                                 stream_mode=["updates", "values"]):
        if mode == "updates":
            for node, delta in data.items():
                trail.add(node, delta)
        else:
            final = data
    result = to_final_result(final)
    return result, build_report(task, final, result, trail.rounds, config, POLICY_PDF)

if __name__ == "__main__":
    import sys
    task = sys.argv[1] if len(sys.argv) > 1 else \
        "A CT scan was performed in the ER with no prior authorization. Is it compliant?"
    result, report = run_audited_check(task)
    os.makedirs("reports", exist_ok=True)
    base = f"reports/{report.report_id}"
    open(base + ".json", "w").write(report.model_dump_json(indent=2))
    open(base + ".md", "w").write(render_markdown(report))
    print(render_markdown(report))
    print(f"\nSaved {base}.md and {base}.json")