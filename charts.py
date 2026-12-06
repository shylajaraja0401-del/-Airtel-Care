"""Part C, Task 5: Chart-drawing functions returning matplotlib Figures (never saved to disk)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets: pd.DataFrame) -> plt.Figure:
    """Return a bar chart of mean closed-ticket resolution hours for the four metro cities."""
    closed = tickets.loc[
        tickets["resolution_hours"].notna() & tickets["city"].isin(METRO_CITIES)
    ]
    means = closed.groupby("city")["resolution_hours"].mean().reindex(METRO_CITIES)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(means.index, means.values, color=["#2b5c8f", "#4a7eb7", "#c0392b", "#4a7eb7"])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Metro City")
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_title(
        f"Hyderabad averages {means['Hyderabad']:.1f}h vs Bengaluru {means['Bengaluru']:.1f}h across 4 metro cities"
    )
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets: pd.DataFrame) -> plt.Figure:
    """Return a histogram of closed-ticket resolution_hours."""
    vals = tickets.loc[tickets["resolution_hours"].notna(), "resolution_hours"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(vals, bins=25, color="#2b5c8f", edgecolor="white")
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Closed Tickets")
    ax.set_title(
        f"Closed ticket resolution skews right (mean {vals.mean():.2f}h, median {vals.median():.1f}h, n={len(vals)})"
    )
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features: pd.DataFrame) -> plt.Figure:
    """Return a correlation matrix heatmap for numeric columns in subscriber_features.csv."""
    num_df = features.select_dtypes(include="number")
    corr = num_df.corr()
    churn_corr = corr["churned"].drop("churned")
    top_col = churn_corr.abs().idxmax()
    top_val = float(churn_corr[top_col])

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, ax=ax, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    ax.set_title(
        f"Subscriber feature correlations (n={len(features)}; {top_col} vs churned r={top_val:+.2f})"
    )
    fig.tight_layout()
    return fig
