"""Part D, Tasks 1-6: Leakage scan, CV model benchmark, imbalance handling, cost-threshold selection, and OOF scoring."""
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CATEGORICAL_CANDIDATES = ["line", "contract"]
CANDIDATE_FEATURES = NUMERIC_CANDIDATES + CATEGORICAL_CANDIDATES

CONTACT_COST_INR = 500
RETENTION_RATE = 0.35
RETAINED_VALUE_INR = 4800


def load_feature_data(path: str = "outputs/subscriber_features.csv"):
    """Load subscriber_features.csv in file order, fill empty ticket counts with 0, and encode."""
    df = pd.read_csv(path)
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    X = pd.get_dummies(
        df[CANDIDATE_FEATURES], columns=CATEGORICAL_CANDIDATES, drop_first=True
    ).astype(float)
    y = df["churned"].astype(int)
    return df, X, y


def make_lr_pipeline():
    """Return the fixed preprocessing + logistic regression pipeline."""
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    )


def run_leakage_analysis(df: pd.DataFrame, X_train, X_test, y_train, y_test):
    """Task 2: Scan 9 numeric candidates + 2 leak columns for single-feature AUC and compare LR."""
    scan_df = df[NUMERIC_CANDIDATES].copy()
    scan_df["avg_resolution_hours"] = scan_df["avg_resolution_hours"].fillna(
        scan_df["avg_resolution_hours"].median()
    )
    scan_df["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
    scan_df["cancellation_reason"] = (
        df["cancellation_reason"].notna() & (df["cancellation_reason"].astype(str).str.strip() != "")
    ).astype(float)

    y_all = df["churned"].astype(int)
    scan_rows = []
    for col in scan_df.columns:
        auc = roc_auc_score(y_all, scan_df[col])
        sf_auc = max(auc, 1.0 - auc)
        scan_rows.append({
            "feature": col,
            "single_feature_auc": round(float(sf_auc), 4),
            "flagged": bool(sf_auc >= 0.90),
        })
    leakage_scan = pd.DataFrame(scan_rows).sort_values(
        "single_feature_auc", ascending=False
    ).reset_index(drop=True)

    # Compare LR on clean vs clean + leaks
    leak_cols = pd.DataFrame(
        {
            "retention_offer_declined": scan_df["retention_offer_declined"],
            "cancellation_reason": scan_df["cancellation_reason"],
        },
        index=df.index,
    )
    X_train_leaks = pd.concat([X_train, leak_cols.loc[X_train.index]], axis=1)
    X_test_leaks = pd.concat([X_test, leak_cols.loc[X_test.index]], axis=1)

    comp_rows = []
    for variant, Xtr, Xte in [
        ("clean", X_train, X_test),
        ("with_leaks", X_train_leaks, X_test_leaks),
    ]:
        pipe = make_lr_pipeline()
        pipe.fit(Xtr, y_train)
        probs = pipe.predict_proba(Xte)[:, 1]
        auc = roc_auc_score(y_test, probs)
        abs_coefs = np.sort(np.abs(pipe.named_steps["logisticregression"].coef_[0]))
        largest = float(abs_coefs[-1])
        median_other = float(np.median(abs_coefs[:-1]))
        comp_rows.append({
            "variant": variant,
            "test_auc": round(float(auc), 4),
            "largest_abs_coefficient": round(largest, 4),
            "median_abs_other_coefficients": round(median_other, 4),
        })
    leakage_comp = pd.DataFrame(comp_rows)
    return leakage_scan, leakage_comp


def run_model_comparison(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Task 3: 5-fold stratified CV across all 16 models inside the fixed pipeline."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = [
        ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=RANDOM_STATE)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=RANDOM_STATE)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=RANDOM_STATE)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=RANDOM_STATE)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=RANDOM_STATE)),
    ]

    rows = []
    for name, estimator in models:
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)
        res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        f1_mean = float(np.mean(res["test_f1"]))
        f1_std = float(np.std(res["test_f1"], ddof=1))
        auc_mean = float(np.mean(res["test_roc_auc"]))
        auc_std = float(np.std(res["test_roc_auc"], ddof=1))
        rows.append({
            "model": name,
            "cv_f1_mean": round(f1_mean, 4),
            "cv_f1_std": round(f1_std, 4),
            "cv_auc_mean": round(auc_mean, 4),
            "cv_auc_std": round(auc_std, 4),
            "cv_auc_low": round(auc_mean - 2.0 * auc_std, 4),
            "cv_auc_high": round(auc_mean + 2.0 * auc_std, 4),
            "cv_accuracy_mean": round(float(np.mean(res["test_accuracy"])), 4),
            "train_accuracy_mean": round(float(np.mean(res["train_accuracy"])), 4),
            "fit_seconds_mean": round(float(np.mean(res["fit_time"])), 4),
        })
    return pd.DataFrame(rows)


def run_imbalance_comparison(X_train, X_test, y_train, y_test):
    """Task 4: Compare none, class_weight_balanced, and SMOTE on scaled training rows."""
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_te_scaled = scaler.transform(imputer.transform(X_test))

    X_smote, y_smote = SMOTE(random_state=RANDOM_STATE).fit_resample(X_tr_scaled, y_train)

    configs = [
        ("none", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), X_tr_scaled, y_train),
        ("class_weight_balanced", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE), X_tr_scaled, y_train),
        ("smote", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), X_smote, y_smote),
    ]

    rows = []
    for strategy, clf, Xtr, ytr in configs:
        clf.fit(Xtr, ytr)
        preds = clf.predict(X_te_scaled)
        probs = clf.predict_proba(X_te_scaled)[:, 1]
        rows.append({
            "strategy": strategy,
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        })

    return pd.DataFrame(rows), int(len(y_smote)), int(np.sum(y_smote))


def run_threshold_analysis(lr_pipe, X_test, y_test):
    """Task 5: Score test set over thresholds 0.10..0.70 and pick optimal net-value threshold."""
    probs = lr_pipe.predict_proba(X_test)[:, 1]
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    y_true = y_test.to_numpy()

    rows = []
    for t in thresholds:
        preds = (probs >= t).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        net_val = tp * RETENTION_RATE * RETAINED_VALUE_INR - (tp + fp) * CONTACT_COST_INR
        rows.append({
            "threshold": t,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "net_value_inr": round(float(net_val), 2),
        })

    table = pd.DataFrame(rows)
    best_net_row = table.loc[table["net_value_inr"].idxmax()]
    best_f1_row = table.loc[table["f1"].idxmax()]  # idxmax returns first (lowest threshold) on ties
    chosen = {
        "threshold": float(best_net_row["threshold"]),
        "net_value_inr": float(best_net_row["net_value_inr"]),
        "f1_optimal_threshold": float(best_f1_row["threshold"]),
        "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"]),
    }
    return table, chosen


def score_everyone(df, X, y, lr_pipe, chosen_threshold: float):
    """Task 6: Export standardised LR coefficients and 5-fold OOF churn scores."""
    coefs = pd.DataFrame({
        "feature": list(X.columns),
        "coefficient": np.round(lr_pipe.named_steps["logisticregression"].coef_[0], 4),
    })

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = cross_val_predict(
        make_lr_pipeline(), X, y, cv=cv, method="predict_proba"
    )[:, 1]
    oof_rounded = np.round(oof_probs, 4)

    def assign_band(p: float) -> str:
        if p >= chosen_threshold:
            return "High"
        if p >= chosen_threshold / 2.0:
            return "Medium"
        return "Low"

    bands = [assign_band(float(p)) for p in oof_rounded]
    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": oof_rounded,
        "risk_band": bands,
    })

    oof_auc = round(float(roc_auc_score(y, oof_probs)), 4)
    rows_per_band = {}
    churn_rate_per_band = {}
    for band in ["High", "Medium", "Low"]:
        mask = scores_df["risk_band"] == band
        rows_per_band[band] = int(mask.sum())
        churn_rate_per_band[band] = round(float(y.loc[mask].mean()), 4) if mask.any() else 0.0

    summary = {
        "oof_roc_auc": oof_auc,
        "threshold": chosen_threshold,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    return coefs, scores_df, summary


def main():
    """Run all Part D modeling, evaluation and scoring steps and write outputs."""
    os.makedirs("outputs", exist_ok=True)
    df, X, y = load_feature_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Task 1: Split & lazy baseline
    split_baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float((y_test == 0).mean()), 4),
        "lazy_recall": 0,
    }

    # Task 2: Leakage scan and model comparison
    leakage_scan, leakage_comp = run_leakage_analysis(df, X_train, X_test, y_train, y_test)
    leakage_scan.to_csv("outputs/leakage_scan.csv", index=False)
    leakage_comp.to_csv("outputs/leakage_model_comparison.csv", index=False)

    # Task 3: 16-model CV comparison
    model_comp = run_model_comparison(X_train, y_train)
    model_comp.to_csv("outputs/model_comparison.csv", index=False)

    # Task 4: Imbalance comparison + SMOTE training counts
    imb_comp, smote_rows, smote_churners = run_imbalance_comparison(
        X_train, X_test, y_train, y_test
    )
    imb_comp.to_csv("outputs/imbalance_comparison.csv", index=False)
    split_baseline["smote_train_rows"] = smote_rows
    split_baseline["smote_train_churners"] = smote_churners
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_baseline, f, indent=2)

    # Task 5: Cost-based threshold optimization using plain LR fitted on training split
    lr_pipe = make_lr_pipeline()
    lr_pipe.fit(X_train, y_train)
    threshold_table, chosen_threshold = run_threshold_analysis(lr_pipe, X_test, y_test)
    threshold_table.to_csv("outputs/threshold_table.csv", index=False)
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen_threshold, f, indent=2)

    # Task 6: LR coefficients + OOF churn scores for all 2,388 subscribers
    coefs_df, scores_df, scores_summary = score_everyone(
        df, X, y, lr_pipe, chosen_threshold["threshold"]
    )
    coefs_df.to_csv("outputs/lr_coefficients.csv", index=False)
    scores_df.to_csv("outputs/churn_scores.csv", index=False)
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(scores_summary, f, indent=2)

    print("Part D modeling and scoring complete.")


if __name__ == "__main__":
    main()
