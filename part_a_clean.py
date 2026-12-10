import hashlib
import json
import os
import random
from collections import Counter

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all, drop_duplicate_tickets
from schema_check import SCHEMA, validate_record

MISSING = ["", "NA", "null", "None"]
FINAL_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract",
              "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
              "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
              "tenure_months_imputed", "monthly_charges_inr_imputed",
              "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]
AUDIT_ORDER = ["rows", "exact_duplicate_rows", "key_duplicate_rows_after_exact",
               "missing_tenure_months", "missing_monthly_charges_inr",
               "missing_support_calls_30d", "missing_plan_id",
               "contract_distinct_raw", "city_distinct_raw",
               "tenure_out_of_range", "monthly_charges_not_positive",
               "billing_total_mismatch", "unparseable_signup_date", "unknown_plan_id"]


# ---------- audit ----------
def count_missing(series):
    return series.str.strip().isin(MISSING).sum()


def run_audit(raw, valid_ids):
    tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")
    plan = raw["plan_id"].str.strip()
    valid = (tenure >= 1) & (tenure <= 72) & (charges > 0)
    values = {
        "rows": len(raw),
        "exact_duplicate_rows": raw.duplicated().sum(),
        "key_duplicate_rows_after_exact": raw.drop_duplicates().duplicated(subset="subscriber_id").sum(),
        "missing_tenure_months": count_missing(raw["tenure_months"]),
        "missing_monthly_charges_inr": count_missing(raw["monthly_charges_inr"]),
        "missing_support_calls_30d": count_missing(raw["support_calls_30d"]),
        "missing_plan_id": count_missing(raw["plan_id"]),
        "contract_distinct_raw": raw["contract"].nunique(),
        "city_distinct_raw": raw["city"].nunique(),
        "tenure_out_of_range": ((tenure < 1) | (tenure > 72)).sum(),
        "monthly_charges_not_positive": (charges <= 0).sum(),
        "billing_total_mismatch": ((total != tenure * charges) & valid).sum(),
        "unparseable_signup_date": pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum(),
        "unknown_plan_id": ((plan != "") & (~plan.isin(valid_ids))).sum(),
    }
    audit = pd.DataFrame({"check": AUDIT_ORDER, "value": [int(values[k]) for k in AUDIT_ORDER]})
    audit.to_csv("outputs/audit_report.csv", index=False)


# ---------- cleaning rules ----------
def trim_all(df):
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].str.replace(r"\s+", " ", regex=True).str.strip()
    return df


def mark_missing(df):
    df = df.copy()
    for c in df.columns:
        if c != "cancellation_reason":
            df[c] = df[c].replace(MISSING, np.nan)
    return df


def standardise_text(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower()
                      .str.replace(" ", "-")
                      .str.replace("mnth-to-month", "month-to-month"))
    df["city"] = df["city"].str.title()
    return df


def drop_exact_duplicates(df):
    return df.drop_duplicates(keep="first").copy()


def keep_latest_per_key(df):
    df = df.copy()
    df["_pos"] = range(len(df))
    df = df.sort_values(["last_updated", "_pos"])
    df = df.drop_duplicates(subset="subscriber_id", keep="last")
    return df.drop(columns="_pos")


def reject_bad_plans(df, valid_ids):
    df = df.copy()
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(valid_ids)
    rejected = pd.concat([
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[missing, "subscriber_id"],
                      "reason": "missing_plan_id"}),
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[unknown, "subscriber_id"],
                      "reason": "unknown_plan_id"}),
    ])
    return df[~missing & ~unknown].copy(), rejected


def convert_numeric(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d",
              "total_billed_inr", "retention_offer_declined", "churned"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    return df


def impute(df):
    df = df.copy()
    for c in ["tenure_months", "support_calls_30d", "monthly_charges_inr"]:
        df[c + "_imputed"] = df[c].isna()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    return df


def fix_dates(df):
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], format="%Y-%m-%d", errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return df


def flag_billing(df):
    df = df.copy()
    ok = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = ok & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    return df


def finish(df):
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for c in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[c] = df[c].astype(int)
    return df[FINAL_COLS]


def clean_subscribers(raw_df, valid_ids):
    d = standardise_text(mark_missing(trim_all(raw_df)))
    n_start = len(d)
    d1 = drop_exact_duplicates(d)
    d2 = keep_latest_per_key(d1)
    kept, rejected = reject_bad_plans(d2, valid_ids)
    d6 = flag_billing(fix_dates(impute(convert_numeric(kept))))
    info = {
        "exact_duplicates_dropped": n_start - len(d1),
        "stale_key_duplicates_dropped": len(d1) - len(d2),
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(d6["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(d6["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(d6["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(d6["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(d6["signup_date_invalid"].sum()),
    }
    return finish(d6), info, rejected


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------- validation report ----------
def validate_file(path, stage):
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    counts = Counter()
    bad_rows = 0
    for record in data.to_dict("records"):
        problems = validate_record(record, SCHEMA)
        if problems:
            bad_rows += 1
        for field, rule in problems:
            counts[(field, rule)] += 1
    out = [(stage, f, r, n) for (f, r), n in sorted(counts.items())]
    out.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return out


# ---------- imputation experiment ----------
def imputation_experiment(subs):
    base = subs[~subs["monthly_charges_inr_imputed"]]
    base = base.sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    idx = rng.sample(range(len(base)), 200)
    hidden = base.loc[idx]
    rest = base.drop(index=idx)
    truth = hidden["monthly_charges_inr"]
    plan_medians = rest.groupby("plan_id")["monthly_charges_inr"].median()
    guesses = {
        "global_mean": rest["monthly_charges_inr"].mean(),
        "global_median": rest["monthly_charges_inr"].median(),
        "plan_median": hidden["plan_id"].map(plan_medians),
    }
    result = pd.DataFrame({
        "strategy": list(guesses),
        "mae_inr": [(truth - g).abs().mean() for g in guesses.values()],
    }).round(2)
    result.to_csv("outputs/imputation_experiment.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)

    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    valid_ids = set(pd.read_csv("data/plans.csv")["plan_id"])

    run_audit(raw, valid_ids)

    subs1, info, rej_subs = clean_subscribers(raw, valid_ids)
    subs1.to_csv("data/clean/subscribers.csv", index=False)
    hash1 = sha256_of("data/clean/subscribers.csv")
    subs, _, _ = clean_subscribers(raw, valid_ids)
    subs.to_csv("data/clean/subscribers.csv", index=False)
    hash2 = sha256_of("data/clean/subscribers.csv")
    good_ids = set(subs["subscriber_id"])

    rows, _ = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    tickets = pd.DataFrame(drop_duplicate_tickets(rows))
    orphan_t = ~tickets["subscriber_id"].isin(good_ids)
    rej_tickets = pd.DataFrame({"entity": "ticket", "record_id": tickets.loc[orphan_t, "ticket_id"],
                                "reason": "orphan_subscriber"})
    tickets = tickets[~orphan_t].copy()
    tickets["created_at"] = pd.to_datetime(tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    tickets = tickets.sort_values("ticket_id").reset_index(drop=True)
    tickets.to_csv("data/clean/tickets.csv", index=False)

    usage = pd.read_csv("data/monthly_usage.csv")
    orphan_u = ~usage["subscriber_id"].isin(good_ids)
    rej_usage = pd.DataFrame({
        "entity": "monthly_usage",
        "record_id": usage.loc[orphan_u, "subscriber_id"] + "|" + usage.loc[orphan_u, "month"],
        "reason": "orphan_subscriber"})
    usage = usage[~orphan_u].copy()
    usage.to_csv("data/clean/monthly_usage.csv", index=False)

    pd.concat([rej_subs, rej_tickets, rej_usage], ignore_index=True).to_csv(
        "outputs/rejected_rows.csv", index=False)

    log = dict(info)
    log.update({"subscribers_out": len(subs), "tickets_out": len(tickets),
                "usage_rows_out": len(usage), "rejected_tickets": len(rej_tickets),
                "rejected_usage_rows": len(rej_usage),
                "sha256_run1": hash1, "sha256_run2": hash2})
    with open("outputs/clean_log.json", "w") as f:
        json.dump(log, f, indent=2)

    report = (validate_file("data/raw_subscribers.csv", "raw")
              + validate_file("data/clean/subscribers.csv", "clean"))
    pd.DataFrame(report, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False)

    imputation_experiment(subs)
    print("part A clean done:", len(subs), len(tickets), len(usage), hash1 == hash2)


if __name__ == "__main__":
    main()
