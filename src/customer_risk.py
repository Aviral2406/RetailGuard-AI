"""Module 3: personalized inactivity risk from each customer's purchase cycle.

Heuristic scores, not trained churn probabilities.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retail_analysis import CHART_DIR, OUT_DIR, money, pct

# Documented heuristic thresholds — not fitted on a holdout.
RATIO_HEALTHY = 1.0
RATIO_ATTENTION = 2.0
RATIO_AT_RISK = 3.0
MIN_DISTINCT_DATES_FOR_PERSONALIZED = 3
IRREGULAR_CV = 1.0
STRONG_EVIDENCE_DATES = 6
STRONG_EVIDENCE_CV = 0.5
MODERATE_EVIDENCE_DATES = 4


def _risk_category(ratio: float) -> str:
    if ratio < RATIO_HEALTHY:
        return "Healthy"
    if ratio < RATIO_ATTENTION:
        return "Needs Attention"
    if ratio < RATIO_AT_RISK:
        return "At Risk"
    return "Critical"


def _evidence_level(n_dates: int, n_intervals: int, cv: float | None) -> str:
    if n_dates < MIN_DISTINCT_DATES_FOR_PERSONALIZED:
        return "Insufficient"
    cv_val = float("inf") if cv is None or np.isnan(cv) else float(cv)
    if n_dates >= STRONG_EVIDENCE_DATES and cv_val <= STRONG_EVIDENCE_CV and n_intervals >= 5:
        return "Strong"
    if n_dates >= MODERATE_EVIDENCE_DATES and cv_val <= IRREGULAR_CV:
        return "Moderate"
    return "Limited"


def purchase_intervals(identified_purchases: pd.DataFrame) -> pd.DataFrame:
    """One row per customer with interval stats from distinct calendar dates.

    Same-day invoices are collapsed only here. RFM Frequency still counts invoices.
    """
    d = identified_purchases.loc[:, ["CustomerID", "InvoiceDate"]].copy()
    d["PurchaseDate"] = d["InvoiceDate"].dt.normalize()
    d = d.drop_duplicates(["CustomerID", "PurchaseDate"]).sort_values(["CustomerID", "PurchaseDate"])
    d["interval_days"] = d.groupby("CustomerID")["PurchaseDate"].diff().dt.days
    # After date consolidation, interval_days is null on first purchase only; never 0.
    counts = d.groupby("CustomerID").agg(
        DistinctPurchaseDates=("PurchaseDate", "size"),
        FirstPurchaseDate=("PurchaseDate", "min"),
        LastPurchaseDate=("PurchaseDate", "max"),
    )
    iv = d.dropna(subset=["interval_days"])
    if iv.empty:
        stats = pd.DataFrame(
            columns=[
                "CustomerID",
                "MeanPurchaseInterval",
                "MedianPurchaseInterval",
                "PurchaseIntervalStd",
                "ObservedIntervals",
            ]
        )
    else:
        stats = iv.groupby("CustomerID")["interval_days"].agg(
            MeanPurchaseInterval="mean",
            MedianPurchaseInterval="median",
            PurchaseIntervalStd="std",
            ObservedIntervals="size",
        )
        stats = stats.reset_index()
    out = counts.reset_index().merge(stats, on="CustomerID", how="left")
    out["ObservedIntervals"] = out["ObservedIntervals"].fillna(0).astype(int)
    mean = out["MeanPurchaseInterval"]
    std = out["PurchaseIntervalStd"]
    out["PurchaseIntervalVariability"] = np.where(
        mean.gt(0), std / mean, np.nan
    )
    return out


def build_customer_risk(
    rfm: pd.DataFrame,
    identified_purchases: pd.DataFrame,
    reference_date: pd.Timestamp,
) -> pd.DataFrame:
    intervals = purchase_intervals(identified_purchases)
    df = rfm.merge(intervals, on="CustomerID", how="left", suffixes=("", "_iv"))
    for col in ("FirstPurchaseDate", "LastPurchaseDate", "DistinctPurchaseDates"):
        src = f"{col}_iv"
        if src in df.columns:
            df[col] = df[src].combine_first(df[col])
            df = df.drop(columns=[src])
    ref = pd.Timestamp(reference_date).normalize()
    df["AnalysisReferenceDate"] = ref
    df["Recency"] = (ref - df["LastPurchaseDate"].dt.normalize()).dt.days
    n_dates = df["DistinctPurchaseDates"].fillna(0).astype(int)
    eligible = n_dates >= MIN_DISTINCT_DATES_FOR_PERSONALIZED
    median_iv = df["MedianPurchaseInterval"]
    # Guard: median interval must be > 0; after date consolidation it should be >= 1.
    safe_median = median_iv.where(median_iv.gt(0))
    ratio = pd.Series(np.nan, index=df.index, dtype=float)
    ratio.loc[eligible] = df.loc[eligible, "Recency"] / safe_median.loc[eligible]
    df["InactivityRatio"] = ratio
    df["ExpectedNextPurchaseDate"] = pd.NaT
    df.loc[eligible, "ExpectedNextPurchaseDate"] = (
        df.loc[eligible, "LastPurchaseDate"].dt.normalize()
        + pd.to_timedelta(df.loc[eligible, "MedianPurchaseInterval"], unit="D")
    )
    overdue = df["Recency"] - df["MedianPurchaseInterval"]
    df["DaysOverdue"] = np.where(eligible, np.maximum(0, overdue), np.nan)
    df["RiskScore"] = np.where(
        eligible & ratio.notna(), np.minimum(100.0, 25.0 * ratio), np.nan
    )
    cats = []
    evid = []
    expl = []
    for i, row in df.iterrows():
        nd = int(row["DistinctPurchaseDates"]) if pd.notna(row["DistinctPurchaseDates"]) else 0
        n_iv = int(row["ObservedIntervals"]) if pd.notna(row["ObservedIntervals"]) else 0
        cv = row["PurchaseIntervalVariability"] if pd.notna(row.get("PurchaseIntervalVariability", np.nan)) else None
        ev = _evidence_level(nd, n_iv, cv)
        evid.append(ev)
        cid = int(row["CustomerID"])
        rec = int(row["Recency"]) if pd.notna(row["Recency"]) else None
        if nd < MIN_DISTINCT_DATES_FOR_PERSONALIZED:
            cats.append("Insufficient Evidence")
            if nd <= 1:
                expl.append(
                    f"Customer {cid} has {nd} distinct purchase date(s) in the analysis window. "
                    "Personalized cycle scoring needs at least 3 distinct dates; they are not labelled Critical."
                )
            else:
                expl.append(
                    f"Customer {cid} has only {nd} distinct purchase dates, so a typical interval cannot be "
                    "estimated reliably. Risk category is Insufficient Evidence, not a churn probability."
                )
            continue
        r = row["InactivityRatio"]
        if pd.isna(r) or pd.isna(row["MedianPurchaseInterval"]):
            cats.append("Insufficient Evidence")
            expl.append(
                f"Customer {cid} lacks a positive median purchase interval; personalized ratio is unavailable."
            )
            continue
        cat = _risk_category(float(r))
        cats.append(cat)
        med = float(row["MedianPurchaseInterval"])
        overdue_days = float(row["DaysOverdue"])
        irregular = cv is not None and not np.isnan(cv) and cv >= IRREGULAR_CV
        text = (
            f"Customer {cid} normally purchases every {med:.1f} days (median interval across {n_iv} gaps). "
            f"Their last purchase was {rec} days before {ref.date()}, making them {float(r):.2f} times their "
            f"typical cycle ({overdue_days:.0f} days overdue). Personalized inactivity category is {cat}."
        )
        text += (
            " Risk score is min(100, 25 × inactivity ratio); it is not a probability of churn."
        )
        if irregular:
            text += (
                f" Warning: interval CV is {cv:.2f} (>= {IRREGULAR_CV}), so the expected next purchase date "
                "may be unreliable because buying is irregular."
            )
        expl.append(text)
    df["RiskCategory"] = cats
    df["EvidenceLevel"] = evid
    df["RiskExplanation"] = expl
    df["RFMSegment"] = df.get("RFMSegment", pd.Series(["Unassigned"] * len(df)))
    cols = [
        "CustomerID",
        "RFMSegment",
        "Recency",
        "Frequency",
        "Monetary",
        "AverageOrderValue",
        "FirstPurchaseDate",
        "LastPurchaseDate",
        "DistinctPurchaseDates",
        "MeanPurchaseInterval",
        "MedianPurchaseInterval",
        "PurchaseIntervalVariability",
        "ExpectedNextPurchaseDate",
        "DaysOverdue",
        "InactivityRatio",
        "RiskScore",
        "RiskCategory",
        "EvidenceLevel",
        "RiskExplanation",
        "AnalysisReferenceDate",
    ]
    extra = [c for c in ("Cluster", "CustomerTenure", "TotalOrders") if c in df.columns]
    out = df.loc[:, cols + extra]
    if out["CustomerID"].duplicated().any():
        raise ValueError("Customer ID is not unique in the risk table")
    return out


def risk_summary(risk: pd.DataFrame) -> dict:
    cats = [
        "Healthy",
        "Needs Attention",
        "At Risk",
        "Critical",
        "Insufficient Evidence",
    ]
    counts = {c: int((risk["RiskCategory"] == c).sum()) for c in cats}
    eligible = risk["RiskCategory"].ne("Insufficient Evidence")
    scored = int(eligible.sum())
    spend = (
        risk.groupby("RiskCategory", dropna=False)["Monetary"]
        .sum()
        .map(money)
        .to_dict()
    )
    by_seg = (
        pd.crosstab(risk["RFMSegment"], risk["RiskCategory"])
        .reset_index()
        .to_dict(orient="records")
    )
    high_value = (
        risk.loc[eligible & risk["InactivityRatio"].notna()]
        .sort_values(["Monetary", "InactivityRatio"], ascending=False)
    )
    return {
        "thresholds": {
            "Healthy": "inactivity_ratio < 1",
            "Needs Attention": "1 <= ratio < 2",
            "At Risk": "2 <= ratio < 3",
            "Critical": "ratio >= 3",
            "Insufficient Evidence": f"distinct purchase dates < {MIN_DISTINCT_DATES_FOR_PERSONALIZED}",
            "risk_score": "min(100, 25 * inactivity_ratio); ranking uses uncapped ratio",
            "caveat": "Heuristics, not trained churn probabilities.",
        },
        "evidence_levels": {
            "Insufficient": f"<{MIN_DISTINCT_DATES_FOR_PERSONALIZED} distinct purchase dates",
            "Limited": "eligible but fewer than 4 dates or interval CV > 1",
            "Moderate": f">={MODERATE_EVIDENCE_DATES} dates and CV <= {IRREGULAR_CV}",
            "Strong": f">={STRONG_EVIDENCE_DATES} dates, >=5 intervals, CV <= {STRONG_EVIDENCE_CV}",
            "note": "Evidence levels describe history length/stability, not statistical confidence probabilities.",
        },
        "counts": counts,
        "personalized_scoring_coverage_pct": pct(scored, len(risk)),
        "customers_total": int(len(risk)),
        "customers_personalized": scored,
        "historical_spend_by_risk_category": spend,
        "spend_caveat": "Historical positive-purchase value associated with the category, not guaranteed recoverable revenue.",
        "risk_by_rfm_segment": by_seg,
        "one_time_customers": int((risk["DistinctPurchaseDates"] <= 1).sum()),
    }


def overdue_high_value(risk: pd.DataFrame, n: int = 50) -> pd.DataFrame:
    elig = risk.loc[
        risk["RiskCategory"].ne("Insufficient Evidence") & risk["InactivityRatio"].notna()
    ].copy()
    elig = elig.sort_values(["InactivityRatio", "Monetary", "CustomerID"], ascending=[False, False, True])
    overdue = elig.loc[elig["DaysOverdue"] > 0]
    cols = [
        "CustomerID",
        "RFMSegment",
        "Monetary",
        "Recency",
        "MedianPurchaseInterval",
        "InactivityRatio",
        "DaysOverdue",
        "RiskScore",
        "RiskCategory",
        "EvidenceLevel",
        "LastPurchaseDate",
        "RiskExplanation",
    ]
    return overdue.loc[:, cols].head(n)


def make_risk_charts(risk: pd.DataFrame, identified_purchases: pd.DataFrame) -> list[str]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    order = ["Healthy", "Needs Attention", "At Risk", "Critical", "Insufficient Evidence"]
    counts = risk["RiskCategory"].value_counts().reindex(order).fillna(0)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(counts.index, counts.values)
    ax.set_title("Personalized risk category counts (heuristics)")
    ax.set_ylabel("Customers")
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    p = CHART_DIR / "risk_category_distribution.png"
    plt.savefig(p, dpi=120)
    plt.close()
    saved.append(str(p))

    elig = risk.loc[risk["InactivityRatio"].notna()]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(elig["InactivityRatio"].clip(upper=10), np.log1p(elig["Monetary"]), s=10, alpha=0.5)
    ax.set_title("Inactivity ratio vs log spending (eligible customers)")
    ax.set_xlabel("Inactivity ratio (capped at 10 for display)")
    ax.set_ylabel("log1p(monetary)")
    plt.tight_layout()
    p = CHART_DIR / "risk_vs_monetary.png"
    plt.savefig(p, dpi=120)
    plt.close()
    saved.append(str(p))

    med = elig["MedianPurchaseInterval"].dropna()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(med.clip(upper=med.quantile(0.99)), bins=40)
    ax.set_title("Median purchase interval (eligible customers)")
    ax.set_xlabel("Days")
    ax.set_ylabel("Customers")
    plt.tight_layout()
    p = CHART_DIR / "purchase_interval_distribution.png"
    plt.savefig(p, dpi=120)
    plt.close()
    saved.append(str(p))

    ct = pd.crosstab(risk["RFMSegment"], risk["RiskCategory"])
    fig, ax = plt.subplots(figsize=(9, 5))
    ct.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title("Risk category by RFM segment")
    ax.set_ylabel("Customers")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    p = CHART_DIR / "risk_by_segment.png"
    plt.savefig(p, dpi=120)
    plt.close()
    saved.append(str(p))

    # Real eligible customer timelines
    examples = (
        elig.sort_values("InactivityRatio", ascending=False)
        .head(3)["CustomerID"]
        .tolist()
    )
    if examples:
        fig, axes = plt.subplots(len(examples), 1, figsize=(8, 2.2 * len(examples)), sharex=False)
        if len(examples) == 1:
            axes = [axes]
        ref = pd.Timestamp(risk["AnalysisReferenceDate"].iloc[0])
        for ax, cid in zip(axes, examples):
            dates = (
                identified_purchases.loc[identified_purchases["CustomerID"] == cid, "InvoiceDate"]
                .dt.normalize()
                .drop_duplicates()
                .sort_values()
            )
            ax.vlines(dates, 0, 1, color="C0")
            ax.set_ylim(0, 1.2)
            ax.set_yticks([])
            row = risk.loc[risk["CustomerID"] == cid].iloc[0]
            ax.set_title(
                f"Customer {int(cid)} last={pd.Timestamp(row['LastPurchaseDate']).date()} "
                f"ratio={row['InactivityRatio']:.2f} {row['RiskCategory']}"
            )
            ax.axvline(ref, color="C3", linestyle="--", label="reference")
            ax.legend(loc="upper left", fontsize=7)
        plt.tight_layout()
        p = CHART_DIR / "example_customer_timelines.png"
        plt.savefig(p, dpi=120)
        plt.close()
        saved.append(str(p))
    return saved


def write_risk_outputs(risk: pd.DataFrame, identified_purchases: pd.DataFrame) -> dict[str, str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    risk_path = OUT_DIR / "customer_risk.csv"
    risk.to_csv(risk_path, index=False)
    ov = overdue_high_value(risk)
    ov_path = OUT_DIR / "overdue_high_value_customers.csv"
    ov.to_csv(ov_path, index=False)
    summary = risk_summary(risk)
    summary["charts"] = make_risk_charts(risk, identified_purchases)
    sp = OUT_DIR / "risk_summary.json"
    tmp = sp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, sp)
    return {
        "customer_risk.csv": str(risk_path),
        "risk_summary.json": str(sp),
        "overdue_high_value_customers.csv": str(ov_path),
    }
