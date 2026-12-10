from contract import build_prompt, check, parse
from mock_llm import mock_extract


def extract(ticket_id, text, max_attempts):
    feedback = ""
    reason = ""
    prompt_chars = 0
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError:
            reason = "parse"
            feedback = "Your previous response was invalid: it was not a single JSON object."
            continue
        problems = check(result)
        if problems:
            reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems) + "."
            continue
        return {"ticket_id": ticket_id, "status": "accepted", "attempts": attempt,
                "failure_reason": "", "result": result, "prompt_chars": prompt_chars}
    return {"ticket_id": ticket_id, "status": "rejected", "attempts": max_attempts,
            "failure_reason": reason, "result": None, "prompt_chars": prompt_chars}


import json
import os

import pandas as pd

from contract import clean_for_prompt

CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical",
                     "sim": "technical", "cancellation": "cancellation", "other": "other"}


def run_all():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300)
    cleaned = [clean_for_prompt(t) for t in tickets["text"]]

    tradeoff = []
    results_for_2 = []
    for max_attempts in (1, 2, 3):
        outcomes = [extract(tid, txt, max_attempts) for tid, txt in zip(tickets["ticket_id"], cleaned)]
        accepted = sum(o["status"] == "accepted" for o in outcomes)
        calls = sum(o["attempts"] for o in outcomes)
        tradeoff.append((max_attempts, accepted, 300 - accepted, round(calls / 300, 4),
                         sum(o["prompt_chars"] for o in outcomes)))
        if max_attempts == 2:
            results_for_2 = outcomes

    pd.DataFrame(tradeoff, columns=["max_attempts", "accepted", "rejected", "mean_attempts",
                                    "prompt_chars"]).to_csv("outputs/extraction_tradeoff.csv", index=False)

    rows = []
    for o in results_for_2:
        r = o["result"]
        rows.append((o["ticket_id"], o["status"], o["attempts"], o["failure_reason"],
                     r["issue_type"] if r else "", r["urgency"] if r else ""))
    pd.DataFrame(rows, columns=["ticket_id", "status", "attempts", "failure_reason",
                                "issue_type", "urgency"]).to_csv("outputs/extraction_results.csv", index=False)

    before = sum(len(t) for t in tickets["text"])
    after = sum(len(c) for c in cleaned)
    with open("outputs/prompt_cleaning.json", "w") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round((before - after) / before * 100, 2)}, f, indent=2)

    category = dict(zip(tickets["ticket_id"], tickets["category"]))
    accepted_rows = [o for o in results_for_2 if o["status"] == "accepted"]
    agree = sum(o["result"]["issue_type"] == CATEGORY_TO_ISSUE[category[o["ticket_id"]]]
                for o in accepted_rows)
    with open("outputs/extraction_quality.json", "w") as f:
        json.dump({"accepted": len(accepted_rows),
                   "issue_type_agreement": round(agree / len(accepted_rows), 4)}, f, indent=2)

    for name in ["extraction_tradeoff.csv", "prompt_cleaning.json", "extraction_quality.json"]:
        print(open("outputs/" + name).read())


if __name__ == "__main__":
    run_all()
