import os
import sqlite3

import pandas as pd

DB = "data/care.db"

SUB_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract",
            "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
            "signup_date", "cancellation_reason", "retention_offer_declined", "churned"]
TICKET_COLS = ["ticket_id", "subscriber_id", "created_at", "category", "channel",
               "priority", "city", "agent_id", "resolution_hours", "text"]

SUB_INSERT = ("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, "
              "tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned) "
              "VALUES (?,?,?,?,?,?,?,?,?,?,?)")


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")      # needed on EVERY connection
    return con


def insert_df(con, table, df, cols):
    df = df[cols].astype(object).where(df[cols].notna(), None)   # NaN -> real NULL
    marks = ", ".join("?" * len(cols))
    con.executemany("INSERT INTO %s (%s) VALUES (%s)" % (table, ", ".join(cols), marks),
                    df.values.tolist())


def build():
    os.makedirs("data", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)                             # fresh start, so every run is repeatable
    con = connect()
    con.executescript(open("schema.sql").read())

    plans = pd.read_csv("data/plans.csv")
    agents = pd.read_csv("data/agents.csv")
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    subs["autopay"] = (subs["autopay"] == "Yes").astype(int)

    insert_df(con, "plans", plans, list(plans.columns))
    insert_df(con, "agents", agents, list(agents.columns))
    insert_df(con, "subscribers", subs, SUB_COLS)
    insert_df(con, "tickets", tickets, TICKET_COLS)
    insert_df(con, "monthly_usage", usage, list(usage.columns))
    con.commit()
    return con


def write_counts(con):
    rows = []
    for t in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]:
        rows.append((t, con.execute("SELECT COUNT(*) FROM " + t).fetchone()[0]))
    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(rows, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)
    print(rows)


def valid_sub(sid, phone, plan="P01", name="Test Name"):
    return (sid, name, phone, "Delhi", plan, "one-year", 12, 299.0, 1, 0, 0)


def run_constraint_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    tests = [
        ("fk_unknown_plan", SUB_INSERT, valid_sub("X0001", "9000000001", plan="P99")),
        ("pk_duplicate", SUB_INSERT, valid_sub("S0001", "9000000002")),
        ("unique_phone", SUB_INSERT, valid_sub("X0003", existing_phone)),
        ("not_null_name", SUB_INSERT, valid_sub("X0004", "9000000004", name=None)),
        ("fk_unknown_subscriber",
         "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, "
         "priority, city, agent_id, resolution_hours, text) VALUES (?,?,?,?,?,?,?,?,?,?)",
         ("T9999", "S9999", "2026-08-02T10:00:00", "billing", "app", "Low", "Delhi",
          "A01", 5.0, "test")),
    ]
    rows = []
    for name, sql, params in tests:
        try:
            con.execute(sql, params)
            rows.append((name, False, ""))
        except sqlite3.IntegrityError as e:
            rows.append((name, True, str(e)))
        con.rollback()

    con.execute("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, "
                "tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned) "
                "VALUES ('X0006', 'Default Test', '9000000006', 'Delhi', 'P01', 'one-year', "
                "12, 299.0, 1, 0, 0)")
    country, calls = con.execute("SELECT country, support_calls_30d FROM subscribers "
                                 "WHERE subscriber_id = 'X0006'").fetchone()
    rows.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))
    con.rollback()

    out = pd.DataFrame(rows, columns=["test", "raised", "message"])
    out.to_csv("outputs/constraint_tests.csv", index=False)
    print(out)


def main():
    con = build()
    write_counts(con)
    run_constraint_tests(con)
    con.close()


if __name__ == "__main__":
    main()
