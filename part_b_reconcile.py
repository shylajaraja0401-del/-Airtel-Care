"""Part B, Task 4: Reconcile SQLite query results against pandas and DuckDB.

Note on rounding differences between SQLite and pandas:
SQL rounds a half away from zero while pandas rounds it to the even digit,
so the two engines can differ by 0.01 on an exact half (for example, S1861 in q08
is -15.63 in SQLite vs -15.62 in pandas). Because binary floating-point subtraction
produces 0.010000000000001563, comparisons use tolerance 0.01 + 1e-9.
"""
import os
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

DB_PATH = "data/care.db"
TOL = 0.01 + 1e-9


def frames_match(df_sql: pd.DataFrame, df_other: pd.DataFrame) -> bool:
    """Compare two aligned DataFrames within numeric tolerance 0.01 + 1e-9."""
    if df_sql.shape != df_other.shape or list(df_sql.columns) != list(df_other.columns):
        return False
    a_df = df_sql.reset_index(drop=True)
    b_df = df_other.reset_index(drop=True)
    for col in a_df.columns:
        if pd.api.types.is_numeric_dtype(a_df[col]) or pd.api.types.is_numeric_dtype(b_df[col]):
            a_vals = a_df[col].astype(float).to_numpy()
            b_vals = b_df[col].astype(float).to_numpy()
            if not np.allclose(a_vals, b_vals, atol=TOL, rtol=0, equal_nan=True):
                return False
        else:
            if not (a_df[col].astype(str) == b_df[col].astype(str)).all():
                return False
    return True


def compute_q02_pandas(subs: pd.DataFrame, plans: pd.DataFrame) -> pd.DataFrame:
    merged = subs.merge(plans[["plan_id"]], on="plan_id", how="inner")
    out = (
        merged.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", lambda s: 100.0 * s.sum() / len(s)),
        )
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = out["churn_rate_pct"].round(2)
    return out


def compute_q03_pandas(subs: pd.DataFrame, plans: pd.DataFrame) -> pd.DataFrame:
    counts = subs.groupby("plan_id", as_index=False).agg(subscribers=("subscriber_id", "count"))
    out = (
        plans[["plan_id", "plan_name"]]
        .merge(counts, on="plan_id", how="left")
        .fillna({"subscribers": 0})
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    out["subscribers"] = out["subscribers"].astype(int)
    return out


def compute_q05_pandas(tickets: pd.DataFrame) -> pd.DataFrame:
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def compute_q07_pandas(subs: pd.DataFrame) -> pd.DataFrame:
    df = subs.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True],
    ).copy()
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    df["city_avg_charges_inr"] = df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    out = (
        df.loc[df["row_num"] <= 3, [
            "city", "subscriber_id", "monthly_charges_inr",
            "row_num", "rnk", "dense_rnk", "city_avg_charges_inr",
        ]]
        .sort_values(["city", "row_num"])
        .reset_index(drop=True)
    )
    return out


def compute_q08_pandas(usage: pd.DataFrame) -> pd.DataFrame:
    df = usage.sort_values(["subscriber_id", "month"]).copy()
    df["usage_sep_gb"] = df.groupby("subscriber_id")["data_gb"].shift(1)
    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .round(2)
    )
    df["usage_change_pct"] = (100.0 * (df["data_gb"] - df["usage_sep_gb"]) / df["usage_sep_gb"]).round(2)
    oct_df = df.loc[df["month"] == "2026-10"].rename(columns={"data_gb": "usage_oct_gb"})
    return (
        oct_df[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )


def compute_q07_duckdb(subs: pd.DataFrame) -> pd.DataFrame:
    return duckdb.sql(
        """
        WITH ranked AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,
                ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
            FROM subs
        )
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
        FROM ranked
        WHERE row_num <= 3
        ORDER BY city ASC, row_num ASC
        """
    ).df()


def compute_q08_duckdb(usage: pd.DataFrame) -> pd.DataFrame:
    return duckdb.sql(
        """
        WITH usage_win AS (
            SELECT
                subscriber_id,
                month,
                data_gb AS usage_oct_gb,
                LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ASC) AS usage_sep_gb,
                ROUND(AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month ASC
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ), 2) AS usage_3m_avg_gb
            FROM usage
        )
        SELECT
            subscriber_id,
            usage_oct_gb,
            usage_sep_gb,
            ROUND(100.0 * (usage_oct_gb - usage_sep_gb) / usage_sep_gb, 2) AS usage_change_pct,
            usage_3m_avg_gb
        FROM usage_win
        WHERE month = '2026-10'
        ORDER BY subscriber_id ASC
        """
    ).df()


def _load_named_queries() -> dict[str, str]:
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def main():
    os.makedirs("outputs", exist_ok=True)

    # Copy q09 output to outputs/subscriber_features.csv
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    try:
        # Unpaged q01 row count
        unpaged_count = con.execute(
            """
            SELECT COUNT(*)
            FROM subscribers
            WHERE city IN ('Delhi', 'Pune')
              AND monthly_charges_inr BETWEEN 600 AND 900
              AND name LIKE 'A%'
            """
        ).fetchone()[0]
        with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
            f.write(f"{unpaged_count}\n")

        # Load clean tables for pandas & DuckDB recomputations
        plans = pd.read_csv("data/plans.csv")
        subs = pd.read_csv("data/clean/subscribers.csv")
        tickets = pd.read_csv("data/clean/tickets.csv")
        usage = pd.read_csv("data/clean/monthly_usage.csv")

        sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
        sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
        sql_q05 = pd.read_csv("outputs/sql_q05_set_operations.csv")
        sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
        sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")

        pd_q02 = compute_q02_pandas(subs, plans)
        pd_q03 = compute_q03_pandas(subs, plans)
        pd_q05 = compute_q05_pandas(tickets)
        pd_q07 = compute_q07_pandas(subs)
        pd_q08 = compute_q08_pandas(usage)
        ddb_q07 = compute_q07_duckdb(subs)

        reconciliations = [
            ("q02", "pandas", len(sql_q02), len(pd_q02), frames_match(sql_q02, pd_q02)),
            ("q03", "pandas", len(sql_q03), len(pd_q03), frames_match(sql_q03, pd_q03)),
            ("q05", "pandas", len(sql_q05), len(pd_q05), frames_match(sql_q05, pd_q05)),
            ("q07", "pandas", len(sql_q07), len(pd_q07), frames_match(sql_q07, pd_q07)),
            ("q08", "pandas", len(sql_q08), len(pd_q08), frames_match(sql_q08, pd_q08)),
            ("q07", "duckdb", len(sql_q07), len(ddb_q07), frames_match(sql_q07, ddb_q07)),
        ]
        rec_df = pd.DataFrame(
            reconciliations,
            columns=["query", "engine", "rows_sql", "rows_other", "match"],
        )
        rec_df.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

        # Engine comparison timing for q07 and q08 across sqlite, pandas, duckdb
        queries = _load_named_queries()
        timings = []

        for qname, sql_key in [("q07", "q07_top_per_city"), ("q08", "q08_usage_trend")]:
            t0 = time.perf_counter()
            pd.read_sql_query(queries[sql_key], con)
            timings.append(("sqlite", qname, round(time.perf_counter() - t0, 6)))

        for qname, fn, arg in [
            ("q07", compute_q07_pandas, subs),
            ("q08", compute_q08_pandas, usage),
        ]:
            t0 = time.perf_counter()
            fn(arg)
            timings.append(("pandas", qname, round(time.perf_counter() - t0, 6)))

        for qname, fn, arg in [
            ("q07", compute_q07_duckdb, subs),
            ("q08", compute_q08_duckdb, usage),
        ]:
            t0 = time.perf_counter()
            fn(arg)
            timings.append(("duckdb", qname, round(time.perf_counter() - t0, 6)))

        eng_df = pd.DataFrame(timings, columns=["engine", "query", "seconds"])
        eng_df.to_csv("outputs/engine_comparison.csv", index=False)

        print("Wrote outputs/sql_pandas_reconciliation.csv:")
        print(rec_df.to_string(index=False))
        print("Wrote outputs/engine_comparison.csv:")
        print(eng_df.to_string(index=False))
        print("Wrote outputs/q01_unpaged_rows.txt:", unpaged_count)
    finally:
        con.close()


if __name__ == "__main__":
    main()
