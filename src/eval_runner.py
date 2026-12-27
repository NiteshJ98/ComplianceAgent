import json, time
from collections import Counter
from datetime import datetime
from step8_guarded import run_compliance_check

DELAY_SECONDS = 3       # be gentle with free-tier rate limits

def main():
    cases = json.load(open("eval/eval_cases.json"))
    rows = []
    for c in cases:
        started = time.time()
        try:
            r = run_compliance_check(c["task"])
            got, retries, error = r.status, r.retries, None
        except Exception as e:                       # rate limit, bad JSON, recursion limit...
            got, retries, error = "error", 0, str(e)[:100]
        rows.append({**c, "got": got, "retries": retries, "error": error,
                     "seconds": round(time.time() - started, 1)})
        mark = "PASS" if got == c["expected"] else "FAIL"
        print(f"{mark}  {c['id']:<22} expected={c['expected']:<19} got={got:<19} retries={retries}")
        time.sleep(DELAY_SECONDS)

    n = len(rows)
    passed = sum(r["got"] == r["expected"] for r in rows)
    false_approvals = [r["id"] for r in rows
                       if r["expected"] in ("non_compliant", "needs_human_review", "rejected_input")
                       and r["got"] == "compliant"]
    over_escalated = [r["id"] for r in rows
                      if r["expected"] in ("compliant", "non_compliant") and r["got"] == "needs_human_review"]
    easy_retried = [r["id"] for r in rows if r["easy"] and (r["retries"] or 0) > 0]

    print(f"\nAccuracy:             {passed}/{n}")
    print(f"False approvals:      {len(false_approvals)} {false_approvals}   <- the dangerous kind")
    print(f"Over-escalations:     {len(over_escalated)} {over_escalated}")
    print(f"Easy cases retried:   {len(easy_retried)} {easy_retried}   <- is the Critic too strict?")
    print(f"Avg retries:          {sum((r['retries'] or 0) for r in rows) / n:.2f}")
    print(f"Errors:               {sum(r['got'] == 'error' for r in rows)}")
    print("Mismatches:", dict(Counter((r["expected"], r["got"]) for r in rows if r["got"] != r["expected"])))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json.dump(rows, open(f"eval/results/eval_results_{stamp}.json", "w"), indent=2)
    print(f"Saved eval_results_{stamp}.json")

if __name__ == "__main__":
    main()