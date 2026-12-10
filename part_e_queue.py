import json
import os

import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
BAND_RANK = {"High": 0, "Medium": 1, "Low": 2}
QUEUE_SIZE = 25


def main():
    os.makedirs("outputs", exist_ok=True)
    res = pd.read_csv("outputs/extraction_results.csv")
    res = res[res["status"] == "accepted"][["ticket_id", "issue_type", "urgency"]]
    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    feat = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]

    df = res.merge(tickets, on="ticket_id").merge(scores, on="subscriber_id")
    df["u"] = df["urgency"].map(URGENCY_RANK)
    df["b"] = df["risk_band"].map(BAND_RANK)

    urgency_only = df.sort_values(["u", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware = df.sort_values(["u", "b", "created_at", "ticket_id"]).head(QUEUE_SIZE)

    cols = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    risk_aware[cols].to_csv("outputs/priority_queue.csv", index=False)

    def churn_rate(queue):
        subs = queue["subscriber_id"].unique()
        return float(feat[feat["subscriber_id"].isin(subs)]["churned"].mean())

    base = float(feat["churned"].mean())
    evaluation = {
        "base_churn_rate": round(base, 4),
        "urgency_only_distinct_subscribers": int(urgency_only["subscriber_id"].nunique()),
        "urgency_only_churn_rate": round(churn_rate(urgency_only), 4),
        "risk_aware_distinct_subscribers": int(risk_aware["subscriber_id"].nunique()),
        "risk_aware_churn_rate": round(churn_rate(risk_aware), 4),
        "risk_aware_lift": round(churn_rate(risk_aware) / base, 2),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w") as f:
        json.dump(evaluation, f, indent=2)

    print(json.dumps(evaluation, indent=2))
    print(pd.read_csv("outputs/priority_queue.csv").head(5).to_string())


if __name__ == "__main__":
    main()
