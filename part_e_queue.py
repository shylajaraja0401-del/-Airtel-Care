"""Part E5: Build urgency-only vs risk-aware priority queues and evaluate churn lift."""
import json
import os

import pandas as pd

URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def main():
    """Build priority queues over accepted extractions and write E5 evaluation outputs."""
    os.makedirs("outputs", exist_ok=True)
    ext = pd.read_csv("outputs/extraction_results.csv")
    accepted = ext.loc[ext["status"] == "accepted"].copy()

    tickets = pd.read_csv("data/clean/tickets.csv", usecols=["ticket_id", "subscriber_id", "created_at"])
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv", usecols=["subscriber_id", "churned"])

    df = (
        accepted.merge(tickets, on="ticket_id", how="left")
        .merge(scores, on="subscriber_id", how="left")
    )
    df["urgency_rank"] = df["urgency"].map(URGENCY_ORDER)
    df["risk_rank"] = df["risk_band"].map(RISK_ORDER)

    urgency_only = (
        df.sort_values(["urgency_rank", "created_at", "ticket_id"])
        .head(25)
        .reset_index(drop=True)
    )
    risk_aware = (
        df.sort_values(["urgency_rank", "risk_rank", "created_at", "ticket_id"])
        .head(25)
        .reset_index(drop=True)
    )

    queue_cols = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability",
    ]
    risk_aware[queue_cols].to_csv("outputs/priority_queue.csv", index=False)

    churn_by_sub = features.set_index("subscriber_id")["churned"]
    base_churn_rate = float(features["churned"].mean())

    u_subs = urgency_only["subscriber_id"].drop_duplicates()
    r_subs = risk_aware["subscriber_id"].drop_duplicates()
    u_churn_rate = float(churn_by_sub.loc[u_subs].mean())
    r_churn_rate = float(churn_by_sub.loc[r_subs].mean())

    eval_out = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": int(len(u_subs)),
        "urgency_only_churn_rate": round(u_churn_rate, 4),
        "risk_aware_distinct_subscribers": int(len(r_subs)),
        "risk_aware_churn_rate": round(r_churn_rate, 4),
        "risk_aware_lift": round(r_churn_rate / base_churn_rate, 2),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_out, f, indent=2)

    print("Part E5 priority queue evaluation complete:", eval_out)


if __name__ == "__main__":
    main()
