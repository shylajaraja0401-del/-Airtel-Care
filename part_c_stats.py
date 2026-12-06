"""Part C, Tasks 1-4: Descriptive stats, outliers, sampling, CLT, hypothesis tests, CIs and error rates."""
import json
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed_tickets(path: str = "data/clean/tickets.csv") -> pd.DataFrame:
    """Load clean tickets and keep closed tickets (non-empty resolution_hours) in file order."""
    df = pd.read_csv(path)
    return df.loc[df["resolution_hours"].notna()].reset_index(drop=True)


def compute_descriptives_and_outliers(closed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 1: Compute descriptive statistics and IQR/z-score outlier counts."""
    vals = closed["resolution_hours"]
    n = int(len(vals))
    mean = float(vals.mean())
    median = float(vals.median())
    std_sample = float(vals.std(ddof=1))
    std_pop = float(vals.std(ddof=0))
    skew = float(vals.skew())
    q1 = float(vals.quantile(0.25))
    q3 = float(vals.quantile(0.75))
    iqr = q3 - q1

    desc_rows = [
        ("n", n),
        ("mean", round(mean, 4)),
        ("median", round(median, 4)),
        ("std_sample", round(std_sample, 4)),
        ("std_population", round(std_pop, 4)),
        ("skew", round(skew, 4)),
        ("q1", round(q1, 4)),
        ("q3", round(q3, 4)),
    ]
    desc_df = pd.DataFrame(desc_rows, columns=["metric", "value"])

    z_scores = (vals - mean) / std_pop
    outlier_rows = [
        ("iqr", 1.0, int((vals > q3 + 1.0 * iqr).sum())),
        ("iqr", 1.5, int((vals > q3 + 1.5 * iqr).sum())),
        ("iqr", 3.0, int((vals > q3 + 3.0 * iqr).sum())),
        ("z_score", 3, int((z_scores.abs() > 3).sum())),
    ]
    outliers_df = pd.DataFrame(outlier_rows, columns=["method", "parameter", "count"])
    return desc_df, outliers_df


def compute_sampling_and_clt(closed: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Task 2: Compare SRS, stratified, convenience sampling and verify CLT."""
    pop_mean = float(closed["resolution_hours"].mean())
    pop_shares = closed["city"].value_counts(normalize=True)
    all_cities = pop_shares.index

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    sampling_rows = []
    for method, sample_df in [
        ("srs", srs),
        ("stratified", stratified),
        ("convenience", convenience),
    ]:
        samp_shares = sample_df["city"].value_counts(normalize=True).reindex(all_cities, fill_value=0.0)
        tvd = float(0.5 * (samp_shares - pop_shares).abs().sum())
        mean_err = float(abs(sample_df["resolution_hours"].mean() - pop_mean))
        sampling_rows.append({
            "method": method,
            "n": int(len(sample_df)),
            "mean_error": round(mean_err, 4),
            "city_tvd": round(tvd, 4),
        })
    sampling_df = pd.DataFrame(sampling_rows, columns=["method", "n", "mean_error", "city_tvd"])

    values = closed["resolution_hours"].to_numpy()
    rng = np.random.default_rng(42)
    sample_means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])

    pop_std = float(np.std(values, ddof=0))
    theoretical_se = pop_std / math.sqrt(50)
    empirical_sd = float(np.std(sample_means, ddof=1))

    clt = {
        "empirical_sd_of_means": round(empirical_sd, 4),
        "theoretical_se": round(theoretical_se, 4),
        "ratio": round(empirical_sd / theoretical_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(float(closed["resolution_hours"].skew()), 4),
    }
    return sampling_df, clt


def compute_hypothesis_tests(closed: pd.DataFrame, agents: pd.DataFrame) -> pd.DataFrame:
    """Task 3: Run T1 through T5 at alpha = 0.05."""
    alpha = 0.05
    rows = []

    # T1: one-sample t-test H0: mu = 24
    vals = closed["resolution_hours"].to_numpy()
    n1 = len(vals)
    t1_stat = float((np.mean(vals) - 24.0) / (np.std(vals, ddof=1) / np.sqrt(n1)))
    t1_df = n1 - 1
    t1_p = float(2.0 * stats.t.sf(abs(t1_stat), df=t1_df))
    rows.append({
        "test_id": "T1",
        "description": "One-sample t-test: closed resolution_hours mean = 24h",
        "statistic": round(t1_stat, 4),
        "df": t1_df,
        "p_value": t1_p,
        "decision": "reject_H0" if t1_p < alpha else "fail_to_reject_H0",
    })

    # T2: two-sample weekday vs weekend (Welch SE with n1 + n2 - 2 df)
    dow = pd.to_datetime(closed["created_at"]).dt.day_of_week
    weekday = closed.loc[dow < 5, "resolution_hours"].to_numpy()
    weekend = closed.loc[dow >= 5, "resolution_hours"].to_numpy()
    se_2 = np.sqrt(np.var(weekday, ddof=1) / len(weekday) + np.var(weekend, ddof=1) / len(weekend))
    t2_stat = float((np.mean(weekday) - np.mean(weekend)) / se_2)
    t2_df = len(weekday) + len(weekend) - 2
    t2_p = float(2.0 * stats.t.sf(abs(t2_stat), df=t2_df))
    rows.append({
        "test_id": "T2",
        "description": "Two-sample t-test: weekday vs weekend closed resolution_hours",
        "statistic": round(t2_stat, 4),
        "df": t2_df,
        "p_value": t2_p,
        "decision": "reject_H0" if t2_p < alpha else "fail_to_reject_H0",
    })

    # T3: paired t-test on agents hours_before - hours_after
    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t3_stat = float(np.mean(diff) / (np.std(diff, ddof=1) / np.sqrt(len(diff))))
    t3_df = len(diff) - 1
    t3_p = float(2.0 * stats.t.sf(abs(t3_stat), df=t3_df))
    rows.append({
        "test_id": "T3",
        "description": "Paired t-test: agent hours_before - hours_after",
        "statistic": round(t3_stat, 4),
        "df": t3_df,
        "p_value": t3_p,
        "decision": "reject_H0" if t3_p < alpha else "fail_to_reject_H0",
    })

    # T4: one-way ANOVA across the four metro cities
    metro = closed.loc[closed["city"].isin(METRO_CITIES)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"].to_numpy() for c in METRO_CITIES]
    f_stat, t4_p = stats.f_oneway(*groups)
    rows.append({
        "test_id": "T4",
        "description": "One-way ANOVA: closed resolution_hours across 4 metro cities",
        "statistic": round(float(f_stat), 4),
        "df": len(METRO_CITIES) - 1,
        "p_value": float(t4_p),
        "decision": "reject_H0" if t4_p < alpha else "fail_to_reject_H0",
    })

    # T5: chi-square test of independence: 4 metro cities x channel
    ct = pd.crosstab(metro["city"], metro["channel"])
    chi2_stat, t5_p, chi2_df, _ = stats.chi2_contingency(ct)
    rows.append({
        "test_id": "T5",
        "description": "Chi-square independence: 4 metro cities vs channel",
        "statistic": round(float(chi2_stat), 4),
        "df": int(chi2_df),
        "p_value": float(t5_p),
        "decision": "reject_H0" if t5_p < alpha else "fail_to_reject_H0",
    })

    return pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value", "decision"])


def compute_confidence_intervals(closed: pd.DataFrame) -> pd.DataFrame:
    """Task 4a: 95% t-intervals for the four metro cities."""
    rows = []
    for city in METRO_CITIES:
        vals = closed.loc[closed["city"] == city, "resolution_hours"].to_numpy()
        n = len(vals)
        mean = float(np.mean(vals))
        s = float(np.std(vals, ddof=1))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        margin = t_crit * s / math.sqrt(n)
        rows.append({
            "city": city,
            "n": n,
            "mean": round(mean, 4),
            "ci_low": round(mean - margin, 4),
            "ci_high": round(mean + margin, 4),
        })
    return pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"])


def compute_error_rates(closed: pd.DataFrame) -> pd.DataFrame:
    """Task 4b: Simulated Type I error and power across 2,000 studies per scenario."""
    base_vals = closed["resolution_hours"].to_numpy()
    base_mean = float(np.mean(base_vals))
    scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]

    rows = []
    for true_mean, sample_size in scenarios:
        pop = base_vals - base_mean + true_mean
        rng = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, df=sample_size - 1))
        rejections = 0
        for _ in range(2000):
            samp = rng.choice(pop, size=sample_size, replace=True)
            t_stat = (np.mean(samp) - 24.0) / (np.std(samp, ddof=1) / np.sqrt(sample_size))
            if abs(t_stat) > t_crit:
                rejections += 1
        rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": round(rejections / 2000.0, 4),
        })
    return pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"])


def main():
    """Run all Part C statistical computations and write outputs under outputs/."""
    os.makedirs("outputs", exist_ok=True)
    closed = load_closed_tickets()
    agents = pd.read_csv("data/agents.csv")

    desc_df, outliers_df = compute_descriptives_and_outliers(closed)
    desc_df.to_csv("outputs/descriptives.csv", index=False)
    outliers_df.to_csv("outputs/outliers.csv", index=False)

    sampling_df, clt = compute_sampling_and_clt(closed)
    sampling_df.to_csv("outputs/sampling.csv", index=False)
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt, f, indent=2)

    tests_df = compute_hypothesis_tests(closed, agents)
    tests_df.to_csv("outputs/hypothesis_tests.csv", index=False)

    ci_df = compute_confidence_intervals(closed)
    ci_df.to_csv("outputs/confidence_intervals.csv", index=False)

    err_df = compute_error_rates(closed)
    err_df.to_csv("outputs/error_rates.csv", index=False)

    print("Part C statistics written to outputs/.")


if __name__ == "__main__":
    main()
