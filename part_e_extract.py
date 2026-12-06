"""Part E1, Tasks 2-3: Retry-with-feedback extraction and measurement over the first 300 clean tickets."""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id: str, text: str, max_attempts: int) -> dict:
    """Run up to `max_attempts` extraction calls with validation feedback before MESSAGE:."""
    feedback = ""
    last_failure_reason = ""
    total_prompt_chars = 0

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        total_prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            parsed = parse(raw)
        except ValueError as exc:
            last_failure_reason = "parse"
            feedback = f"Your previous response was invalid: {exc}"
            continue

        problems = check(parsed)
        if problems:
            last_failure_reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems)
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": parsed["issue_type"],
            "urgency": parsed["urgency"],
            "prompt_chars": total_prompt_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": total_prompt_chars,
    }


def main():
    """Evaluate max_attempts 1, 2, 3 over the first 300 clean tickets and write E1 outputs."""
    os.makedirs("outputs", exist_ok=True)
    tickets = (
        pd.read_csv("data/clean/tickets.csv")
        .sort_values("ticket_id")
        .head(300)
        .reset_index(drop=True)
    )

    raw_texts = tickets["text"].astype(str).tolist()
    cleaned_texts = [clean_for_prompt(t) for t in raw_texts]

    chars_before = sum(len(t) for t in raw_texts)
    chars_after = sum(len(t) for t in cleaned_texts)
    reduction_pct = round(100.0 * (chars_before - chars_after) / chars_before, 2)
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "chars_before": chars_before,
                "chars_after": chars_after,
                "reduction_pct": reduction_pct,
            },
            f,
            indent=2,
        )

    tradeoff_rows = []
    results_by_k = {}
    for k in (1, 2, 3):
        recs = [
            extract(tid, txt, k)
            for tid, txt in zip(tickets["ticket_id"], cleaned_texts)
        ]
        results_by_k[k] = recs
        accepted = sum(1 for r in recs if r["status"] == "accepted")
        rejected = len(recs) - accepted
        total_calls = sum(r["attempts"] for r in recs)
        total_prompt_chars = sum(r["prompt_chars"] for r in recs)
        tradeoff_rows.append({
            "max_attempts": k,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": round(total_calls / len(recs), 4),
            "prompt_chars": total_prompt_chars,
        })

    pd.DataFrame(tradeoff_rows).to_csv("outputs/extraction_tradeoff.csv", index=False)

    res2 = pd.DataFrame(results_by_k[2])[
        ["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]
    ]
    res2.to_csv("outputs/extraction_results.csv", index=False)

    merged = res2.merge(tickets[["ticket_id", "category"]], on="ticket_id", how="left")
    acc = merged.loc[merged["status"] == "accepted"]
    expected_issue = acc["category"].map(CATEGORY_TO_ISSUE)
    agreement = round(float((acc["issue_type"] == expected_issue).mean()), 4)
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(
            {"accepted": int(len(acc)), "issue_type_agreement": agreement},
            f,
            indent=2,
        )

    print("Part E1 complete.")


if __name__ == "__main__":
    main()
