# Rounding note: SQLite's ROUND() rounds a half away from zero, while pandas rounds a half
# to the nearest even digit. On an exact half the two engines can therefore differ by 0.01
# (e.g. q08 S1861: SQLite -15.63, pandas -15.62). We compare numbers within
# abs(a - b) <= 0.01 + 1e-9, because a literal <= 0.01 fails on floating-point error.
import shutil

import numpy as np
import pandas as pd

shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})
plans = pd.read_csv("data/plans.csv")
agents = pd.read_csv("data/agents.csv")
tickets = pd.read_csv("data/clean/tickets.csv")
usage = pd.read_csv("data/clean/monthly_usage.csv")

results = []


def compare(query, engine, sql_df, other_df):
    a = sql_df.reset_index(drop=True)
    b = other_df.reset_index(drop=True)
    ok = list(a.columns) == list(b.columns) and len(a) == len(b)
    if ok:
        for c in a.columns:
            if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                ok = ok and bool(np.allclose(a[c].astype(float), b[c].astype(float),
                                             atol=0.01 + 1e-9, rtol=0, equal_nan=True))
            else:
                ok = ok and a[c].astype(str).tolist() == b[c].astype(str).tolist()
    results.append((query, engine, len(a), len(b), ok))
    print(query, engine, len(a), len(b), ok)


# ---------- q02 in pandas ----------
sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
m = subs.merge(plans, on="plan_id", how="inner")
g = m.groupby("plan_id")
pd_q02 = pd.DataFrame({
    "plan_id": g.size().index,
    "subscribers": g.size().values,
    "avg_charges_inr": g["monthly_charges_inr"].mean().round(2).values,
    "churn_rate_pct": (g["churned"].sum() * 100.0 / g.size()).round(2).values,
}).sort_values("plan_id")
compare("q02", "pandas", sql_q02, pd_q02)

# ---------- q03 in pandas ----------
sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
lj = plans.merge(subs[["subscriber_id", "plan_id"]], on="plan_id", how="left")
pd_q03 = (lj.groupby(["plan_id", "plan_name"])["subscriber_id"].count()
          .reset_index(name="subscribers").sort_values("plan_id"))
compare("q03", "pandas", sql_q03, pd_q03)

import re
import sqlite3
import time

import duckdb

# the SQL text of every named query, read from queries.sql
text = open("queries.sql", encoding="utf-8").read()
parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
SQL = {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}

# DuckDB finds these DataFrames by name, so the same SQL text can run on them
subscribers = subs
monthly_usage = usage

Q07_COLS = ["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk",
            "dense_rnk", "city_avg_charges_inr"]
Q08_COLS = ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]


# ---------- q05 in

import re
import sqlite3
import time

import duckdb

# the SQL text of every named query, read from queries.sql
text = open("queries.sql", encoding="utf-8").read()
parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
SQL = {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}

# DuckDB finds these DataFrames by name, so the same SQL text can run on them
subscribers = subs
monthly_usage = usage

Q07_COLS = ["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk",
            "dense_rnk", "city_avg_charges_inr"]
Q08_COLS = ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]


# ---------- q05 in pandas (Python sets) ----------
sql_q05 = pd.read_csv("outputs/sql_q05_set_operations.csv")
b = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
r = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
pd_q05 = pd.DataFrame({"n_union_all": [len(b) + len(r)], "n_union": [len(b | r)],
                       "n_intersect": [len(b & r)], "n_billing_only": [len(b - r)]})
compare("q05", "pandas", sql_q05, pd_q05)


# ---------- q07 in pandas (cumcount / rank / transform) ----------
def q07_pandas():
    d = subs[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    d = d.sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                      ascending=[True, False, True])
    g = d.groupby("city")["monthly_charges_inr"]
    d["row_num"] = d.groupby("city").cumcount() + 1
    d["rnk"] = g.rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = g.rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = g.transform("mean").round(2)
    return d[d["row_num"] <= 3].sort_values(["city", "row_num"])[Q07_COLS]


# ---------- q08 in pandas (shift / rolling) ----------
def q08_pandas():
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id")["data_gb"]
    u["prev_gb"] = g.shift(1)
    u["avg3"] = g.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    o = u[u["month"] == "2026-10"].copy()
    o["usage_change_pct"] = ((o["data_gb"] - o["prev_gb"]) * 100.0 / o["prev_gb"]).round(2)
    o["usage_3m_avg_gb"] = o["avg3"].round(2)
    o = o.rename(columns={"data_gb": "usage_oct_gb", "prev_gb": "usage_sep_gb"})
    return o.sort_values("subscriber_id")[Q08_COLS]


sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")
compare("q07", "pandas", sql_q07, q07_pandas())
compare("q08", "pandas", sql_q08, q08_pandas())


# ---------- q07 in DuckDB ----------
def q07_duckdb():
    return duckdb.sql(SQL["q07_top_per_city"]).df()


def q08_duckdb():
    return duckdb.sql(SQL["q08_usage_trend"]).df()


compare("q07", "duckdb", sql_q07, q07_duckdb())

pd.DataFrame(results, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
    "outputs/sql_pandas_reconciliation.csv", index=False)

# ---------- q01 without LIMIT / OFFSET ----------
con = sqlite3.connect("data/care.db")
con.execute("PRAGMA foreign_keys = ON")
unpaged = re.sub(r"\s*LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", SQL["q01_filter"])
n_unpaged = len(con.execute(unpaged).fetchall())
with open("outputs/q01_unpaged_rows.txt", "w") as f:
    f.write("%d\n" % n_unpaged)
print("q01 unpaged rows:", n_unpaged)


# ---------- engine timings (informational) ----------
def timed(fn):
    start = time.perf_counter()
    fn()
    return round(time.perf_counter() - start, 4)


def sqlite_run(name):
    return lambda: con.execute(SQL[name]).fetchall()


timings = [
    ("sqlite", "q07", timed(sqlite_run("q07_top_per_city"))),
    ("pandas", "q07", timed(q07_pandas)),
    ("duckdb", "q07", timed(q07_duckdb)),
    ("sqlite", "q08", timed(sqlite_run("q08_usage_trend"))),
    ("pandas", "q08", timed(q08_pandas)),
    ("duckdb", "q08", timed(q08_duckdb)),
]
pd.DataFrame(timings, columns=["engine", "query", "seconds"]).to_csv(
    "outputs/engine_comparison.csv", index=False)
print(pd.DataFrame(timings, columns=["engine", "query", "seconds"]))
con.close()
