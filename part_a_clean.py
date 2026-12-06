"""Part A, Tasks 3, 4, 5 and 6: Audit, Schema Validation, Cleaning and Imputation Experiment."""
import hashlib
import json
import os
import random
import re

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, validate_dataframe

MISSING_TOKENS = {"", "NA", "null", "None"}

SUBSCRIBER_OUTPUT_COLS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
]

TICKET_OUTPUT_COLS = [
    "ticket_id",
    "subscriber_id",
    "created_at",
    "category",
    "channel",
    "priority",
    "city",
    "agent_id",
    "resolution_hours",
    "text",
]


def is_missing(series: pd.Series) -> pd.Series:
    """Return boolean mask where values are empty after trimming or a missing placeholder."""
    return series.str.strip().isin(MISSING_TOKENS)


def audit_subscribers(raw_df: pd.DataFrame, plans_df: pd.DataFrame) -> pd.DataFrame:
    """Audit raw_subscribers.csv without modifying it and return the 14-check DataFrame."""
    df = raw_df.copy()
    no_exact = df.drop_duplicates()

    tenure_missing = is_missing(df["tenure_months"])
    charges_missing = is_missing(df["monthly_charges_inr"])
    calls_missing = is_missing(df["support_calls_30d"])
    plan_missing = is_missing(df["plan_id"])

    tenure_num = pd.to_numeric(df["tenure_months"].where(~tenure_missing), errors="coerce")
    charges_num = pd.to_numeric(df["monthly_charges_inr"].where(~charges_missing), errors="coerce")
    billed_num = pd.to_numeric(
        df["total_billed_inr"].where(~is_missing(df["total_billed_inr"])), errors="coerce"
    )

    tenure_in_range = tenure_num.notna() & (tenure_num >= 1) & (tenure_num <= 72)
    charges_positive = charges_num.notna() & (charges_num > 0)
    valid_for_billing = tenure_in_range & charges_positive & billed_num.notna()

    known_plans = set(plans_df["plan_id"].str.strip())
    plan_trimmed = df["plan_id"].str.strip()

    checks = [
        ("rows", len(df)),
        ("exact_duplicate_rows", int(df.duplicated().sum())),
        ("key_duplicate_rows_after_exact", int(no_exact.duplicated(subset=["subscriber_id"]).sum())),
        ("missing_tenure_months", int(tenure_missing.sum())),
        ("missing_monthly_charges_inr", int(charges_missing.sum())),
        ("missing_support_calls_30d", int(calls_missing.sum())),
        ("missing_plan_id", int(plan_missing.sum())),
        ("contract_distinct_raw", int(df["contract"].nunique(dropna=False))),
        ("city_distinct_raw", int(df["city"].nunique(dropna=False))),
        ("tenure_out_of_range", int((tenure_num.notna() & ~tenure_in_range).sum())),
        ("monthly_charges_not_positive", int((charges_num.notna() & (charges_num <= 0)).sum())),
        ("billing_total_mismatch", int((valid_for_billing & (billed_num != tenure_num * charges_num)).sum())),
        ("unparseable_signup_date", int(pd.to_datetime(df["signup_date"], errors="coerce").isna().sum())),
        ("unknown_plan_id", int((~plan_missing & ~plan_trimmed.isin(known_plans)).sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


def _collapse_spaces(val: str) -> str:
    return " ".join(val.split())


def clean_subscribers(raw_df: pd.DataFrame, plans_df: pd.DataFrame):
    """Apply cleaning steps 1-10 on a copy of raw_df; return (clean_df, rejected_rows, stats)."""
    # Step 1: work on a copy, trim every column and collapse repeated inner spaces
    df = raw_df.copy()
    for col in df.columns:
        df[col] = df[col].astype(str).map(_collapse_spaces)

    # Step 2: turn "", NA, null, None into missing in every column except cancellation_reason
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].where(~df[col].isin(MISSING_TOKENS), pd.NA)

    # Step 3: normalize name, phone, contract, city
    df["name"] = df["name"].astype("string").str.title()
    df["phone"] = df["phone"].astype("string").map(
        lambda x: pd.NA if pd.isna(x) else re.sub(r"\D", "", str(x))[-10:]
    )
    df["contract"] = (
        df["contract"]
        .astype("string")
        .str.lower()
        .str.replace(" ", "-", regex=False)
        .replace({"mnth-to-month": "month-to-month"})
    )
    df["city"] = df["city"].astype("string").str.title()

    # Step 4: drop exact duplicate rows (keep first), then stale subscriber_id duplicates
    rows_before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_duplicates_dropped = rows_before_exact - len(df)

    rows_before_key_dedup = len(df)
    df["_orig_pos"] = range(len(df))
    df["_last_updated_dt"] = pd.to_datetime(df["last_updated"], errors="coerce")
    df = (
        df.sort_values(["subscriber_id", "_last_updated_dt", "_orig_pos"], kind="mergesort")
        .drop_duplicates(subset=["subscriber_id"], keep="last")
        .drop(columns=["_orig_pos", "_last_updated_dt"])
        .copy()
    )
    stale_key_duplicates_dropped = rows_before_key_dedup - len(df)

    # Step 5: reject missing or unknown plan_id
    known_plans = set(plans_df["plan_id"].astype(str).str.strip())
    missing_plan_mask = df["plan_id"].isna()
    unknown_plan_mask = (~missing_plan_mask) & (~df["plan_id"].isin(known_plans))
    reject_mask = missing_plan_mask | unknown_plan_mask

    rejected_subs = []
    for _, row in df.loc[reject_mask].iterrows():
        reason = "missing_plan_id" if pd.isna(row["plan_id"]) else "unknown_plan_id"
        rejected_subs.append(
            {"entity": "subscriber", "record_id": row["subscriber_id"], "reason": reason}
        )

    df = df.loc[~reject_mask].copy()

    # Step 6: convert numeric columns and invalidate out-of-range tenure / non-positive charges
    for num_col in [
        "tenure_months",
        "monthly_charges_inr",
        "total_billed_inr",
        "support_calls_30d",
        "retention_offer_declined",
        "churned",
    ]:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = pd.NA
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = pd.NA

    # Step 7: flag and impute tenure_months, support_calls_30d, monthly_charges_inr
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    tenure_median = df["tenure_months"].median()
    calls_median = df["support_calls_30d"].median()
    plan_charge_medians = df.groupby("plan_id")["monthly_charges_inr"].median()

    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)
    df["support_calls_30d"] = df["support_calls_30d"].fillna(calls_median)
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(
        df["plan_id"].map(plan_charge_medians)
    )

    # Step 8: signup_date parsing
    parsed_signup = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_signup.isna()
    df["signup_date"] = parsed_signup.dt.strftime("%Y-%m-%d").fillna("")

    # Step 9: billing_mismatch on non-imputed tenure and charges
    neither_imputed = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    df["billing_mismatch"] = neither_imputed & (
        df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"]
    )

    # Step 10: sort, reset index, cast integers, select exact columns
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for int_col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[int_col] = df[int_col].round().astype(int)

    for bool_col in [
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid",
    ]:
        df[bool_col] = df[bool_col].astype(bool)

    clean_df = df[SUBSCRIBER_OUTPUT_COLS].copy()
    stats = {
        "exact_duplicates_dropped": int(exact_duplicates_dropped),
        "stale_key_duplicates_dropped": int(stale_key_duplicates_dropped),
        "rejected_subscribers": int(len(rejected_subs)),
        "imputed_tenure_months": int(clean_df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean_df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean_df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean_df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean_df["signup_date_invalid"].sum()),
        "subscribers_out": int(len(clean_df)),
    }
    return clean_df, rejected_subs, stats


def clean_tickets(ticket_rows: list[dict], valid_subscriber_ids: set[str]):
    """Filter orphan tickets, parse created_at, sort by ticket_id."""
    df = pd.DataFrame(ticket_rows).copy()
    orphan_mask = ~df["subscriber_id"].isin(valid_subscriber_ids)

    rejected = [
        {"entity": "ticket", "record_id": tid, "reason": "orphan_subscriber"}
        for tid in df.loc[orphan_mask, "ticket_id"]
    ]

    clean_df = df.loc[~orphan_mask].copy()
    clean_df["created_at"] = pd.to_datetime(clean_df["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    clean_df = clean_df.sort_values("ticket_id").reset_index(drop=True)
    clean_df = clean_df[TICKET_OUTPUT_COLS].copy()
    return clean_df, rejected


def clean_monthly_usage(usage_df: pd.DataFrame, valid_subscriber_ids: set[str]):
    """Drop monthly usage rows whose subscriber_id is not in the clean subscribers table."""
    df = usage_df.copy()
    orphan_mask = ~df["subscriber_id"].isin(valid_subscriber_ids)

    rejected = [
        {
            "entity": "monthly_usage",
            "record_id": f"{row['subscriber_id']}|{row['month']}",
            "reason": "orphan_subscriber",
        }
        for _, row in df.loc[orphan_mask].iterrows()
    ]

    clean_df = df.loc[~orphan_mask].reset_index(drop=True)
    return clean_df, rejected


def file_sha256(path: str) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cleaning_pipeline(raw_df: pd.DataFrame, plans_df: pd.DataFrame, usage_df: pd.DataFrame):
    """Execute one complete cleaning pass across subscribers, tickets and monthly_usage."""
    clean_subs, rejected_subs, sub_stats = clean_subscribers(raw_df, plans_df)
    valid_ids = set(clean_subs["subscriber_id"])

    ticket_rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    clean_tix, rejected_tix = clean_tickets(ticket_rows, valid_ids)
    clean_usage, rejected_usage = clean_monthly_usage(usage_df, valid_ids)

    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    clean_subs.to_csv("data/clean/subscribers.csv", index=False)
    clean_tix.to_csv("data/clean/tickets.csv", index=False)
    clean_usage.to_csv("data/clean/monthly_usage.csv", index=False)

    rejected_all = rejected_subs + rejected_tix + rejected_usage
    pd.DataFrame(rejected_all, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False
    )

    log = {
        **sub_stats,
        "tickets_out": int(len(clean_tix)),
        "usage_rows_out": int(len(clean_usage)),
        "rejected_tickets": int(len(rejected_tix)),
        "rejected_usage_rows": int(len(rejected_usage)),
    }
    return clean_subs, log


def run_imputation_experiment(clean_subs: pd.DataFrame) -> pd.DataFrame:
    """Measure MAE of global_mean, global_median and plan_median on 200 hidden charges."""
    eligible = (
        clean_subs.loc[~clean_subs["monthly_charges_inr_imputed"]]
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )
    rng = random.Random(7)
    hidden_idx = set(rng.sample(range(len(eligible)), 200))
    mask = eligible.index.isin(hidden_idx)

    train = eligible.loc[~mask]
    test = eligible.loc[mask]

    global_mean_pred = train["monthly_charges_inr"].mean()
    global_median_pred = train["monthly_charges_inr"].median()
    plan_medians = train.groupby("plan_id")["monthly_charges_inr"].median()
    plan_median_pred = test["plan_id"].map(plan_medians)

    rows = [
        ("global_mean", round(float((test["monthly_charges_inr"] - global_mean_pred).abs().mean()), 2)),
        ("global_median", round(float((test["monthly_charges_inr"] - global_median_pred).abs().mean()), 2)),
        ("plan_median", round(float((test["monthly_charges_inr"] - plan_median_pred).abs().mean()), 2)),
    ]
    return pd.DataFrame(rows, columns=["strategy", "mae_inr"])


def main():
    """Run Task 3 audit, Task 4 validation, Task 5 repeated clean, and Task 6 imputation experiment."""
    os.makedirs("outputs", exist_ok=True)
    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    usage_df = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)

    # Task 3: audit
    audit_df = audit_subscribers(raw_df, plans_df)
    audit_df.to_csv("outputs/audit_report.csv", index=False)

    # Task 5: run cleaning twice to prove repeatability via SHA-256
    _, _ = run_cleaning_pipeline(raw_df, plans_df, usage_df)
    sha256_run1 = file_sha256("data/clean/subscribers.csv")

    clean_subs, log = run_cleaning_pipeline(raw_df, plans_df, usage_df)
    sha256_run2 = file_sha256("data/clean/subscribers.csv")
    assert sha256_run1 == sha256_run2, "Cleaning pipeline is not repeatable!"

    log["sha256_run1"] = sha256_run1
    log["sha256_run2"] = sha256_run2
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    # Task 4: schema validation on raw and clean (read back as strings)
    clean_subs_str = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    validation_rows = validate_dataframe(raw_df, "raw", SCHEMA) + validate_dataframe(
        clean_subs_str, "clean", SCHEMA
    )
    pd.DataFrame(validation_rows, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False
    )

    # Task 6: imputation experiment
    imp_df = run_imputation_experiment(clean_subs)
    imp_df.to_csv("outputs/imputation_experiment.csv", index=False)

    print("Audit, validation, cleaning (repeatable SHA-256), and imputation experiment complete.")


if __name__ == "__main__":
    main()
