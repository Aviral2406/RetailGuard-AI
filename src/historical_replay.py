"""Module 4: historical replay of inactivity rankings vs recency and random.

Offline evaluation only. Non-return in a finite window is not permanent churn.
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
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from customer_risk import (
    MIN_DISTINCT_DATES_FOR_PERSONALIZED,
    build_customer_risk,
)
from retail_analysis import CHART_DIR, OUT_DIR, compute_rfm, money, pct

DEFAULT_CUTOFF = pd.Timestamp("2011-09-01")
DEFAULT_VALID_END = pd.Timestamp("2011-12-01")
TOP_KS = (50, 100, 250, 500)
N_RANDOM_SEEDS = 30


def _assert_coverage(purchases: pd.DataFrame, cutoff: pd.Timestamp, valid_end: pd.Timestamp) -> None:
    dmin, dmax = purchases["InvoiceDate"].min(), purchases["InvoiceDate"].max()
    if cutoff <= dmin:
        raise ValueError(f"Cutoff {cutoff.date()} is not after data start {dmin}")
    if valid_end > dmax + pd.Timedelta(days=1):
        raise ValueError(
            f"Validation end {valid_end.date()} is beyond dataset max {dmax}; period unavailable."
        )
    hist = purchases.loc[purchases["InvoiceDate"] < cutoff]
    fut = purchases.loc[(purchases["InvoiceDate"] >= cutoff) & (purchases["InvoiceDate"] < valid_end)]
    if hist.empty or fut.empty:
        raise ValueError("Historical or validation window has no identified positive purchases.")


def eligible_historical_customers(
    identified_purchases: pd.DataFrame,
    cutoff: pd.Timestamp,
    valid_end: pd.Timestamp,
) -> tuple[pd.DataFrame, dict]:
    """Features from history only; outcomes from the future window only."""
    _assert_coverage(identified_purchases, cutoff, valid_end)
    hist = identified_purchases.loc[identified_purchases["InvoiceDate"] < cutoff]
    future = identified_purchases.loc[
        (identified_purchases["InvoiceDate"] >= cutoff) & (identified_purchases["InvoiceDate"] < valid_end)
    ]
    rfm, ref = compute_rfm(hist, historical_cutoff=cutoff)
    if rfm.empty:
        raise ValueError("No historical RFM customers")
    # First observed after cutoff must not enter evaluation: RFM already uses history only.
    risk = build_customer_risk(rfm, hist, ref)
    future_counts = future.groupby("CustomerID")["Invoice"].nunique().rename("FuturePurchaseCount")
    risk = risk.merge(future_counts, on="CustomerID", how="left")
    risk["FuturePurchaseCount"] = risk["FuturePurchaseCount"].fillna(0).astype(int)
    risk["Returned"] = (risk["FuturePurchaseCount"] > 0).astype(int)
    risk["DidNotReturn"] = (risk["Returned"] == 0).astype(int)
    risk["HistoricalCutoff"] = cutoff
    risk["ValidationEndDate"] = valid_end

    n_hist_customers = int(len(risk))
    eligible_mask = risk["RiskCategory"].ne("Insufficient Evidence") & risk["InactivityRatio"].notna()
    excluded = n_hist_customers - int(eligible_mask.sum())
    pop = risk.loc[eligible_mask].copy()
    # Deterministic ranks: higher score first, CustomerID as tie-break
    pop = pop.sort_values(["InactivityRatio", "CustomerID"], ascending=[False, True])
    pop["PersonalizedRiskRank"] = np.arange(1, len(pop) + 1)
    pop = pop.sort_values(["Recency", "CustomerID"], ascending=[False, True])
    pop["RecencyRank"] = np.arange(1, len(pop) + 1)
    pop = pop.sort_values("CustomerID").reset_index(drop=True)
    meta = {
        "historical_cutoff": str(cutoff.date()),
        "validation_end": str(valid_end.date()),
        "validation_window": f"[{cutoff.date()}, {valid_end.date()})",
        "historical_identified_customers": n_hist_customers,
        "eligible_for_ranking": int(len(pop)),
        "excluded_insufficient_evidence": excluded,
        "exclusion_reason": (
            f"Fewer than {MIN_DISTINCT_DATES_FOR_PERSONALIZED} distinct historical purchase dates "
            "or missing median interval. Excluded from ALL three ranking methods."
        ),
        "population_non_return_rate": float(pop["DidNotReturn"].mean()) if len(pop) else None,
        "outcome_note": (
            "DidNotReturn means no identified positive purchase in the finite validation window. "
            "That is not evidence of permanent churn."
        ),
        "leakage_controls": (
            "RFM, intervals, recency, and eligibility use only transactions with InvoiceDate < cutoff. "
            "Validation rows are used only for Returned / FuturePurchaseCount."
        ),
    }
    return pop, meta


def _topk_metrics(y: np.ndarray, selected: np.ndarray, base_rate: float) -> dict:
    k = int(selected.sum())
    if k == 0:
        return {
            "k": 0,
            "precision_at_k": None,
            "recall_at_k": None,
            "lift_at_k": None,
            "true_non_return": 0,
            "false_alarm_returned": 0,
            "undefined_reason": "k=0",
        }
    n_non = int(y.sum())
    tp = int((y & selected).sum())
    fp = int(((1 - y) & selected).sum())
    prec = tp / k
    rec = (tp / n_non) if n_non else None
    lift = (prec / base_rate) if base_rate else None
    return {
        "k": k,
        "precision_at_k": float(prec),
        "recall_at_k": None if rec is None else float(rec),
        "lift_at_k": None if lift is None else float(lift),
        "true_non_return": tp,
        "false_alarm_returned": fp,
    }


def evaluate_rankings(
    pop: pd.DataFrame,
    top_ks: tuple[int, ...] = TOP_KS,
    n_random_seeds: int = N_RANDOM_SEEDS,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    n = len(pop)
    y = pop["DidNotReturn"].to_numpy(dtype=int)
    base = float(y.mean()) if n else 0.0
    ks = []
    for k in top_ks:
        actual_k = min(int(k), n)
        if actual_k > 0 and actual_k not in ks:
            ks.append(actual_k)

    recency_order = pop.sort_values(["Recency", "CustomerID"], ascending=[False, True]).index.to_numpy()
    perso_order = pop.sort_values(["InactivityRatio", "CustomerID"], ascending=[False, True]).index.to_numpy()

    rows = []
    for k in ks:
        rec_mask = np.zeros(n, dtype=int)
        rec_mask[list(recency_order[:k])] = 1
        per_mask = np.zeros(n, dtype=int)
        per_mask[list(perso_order[:k])] = 1

        rec_m = _topk_metrics(y, rec_mask, base)
        per_m = _topk_metrics(y, per_mask, base)
        rnd_prec, rnd_rec, rnd_lift = [], [], []
        seeds = [random_seed + i for i in range(n_random_seeds)]
        for s in seeds:
            r = np.random.RandomState(s)
            pick = r.choice(n, size=k, replace=False)
            mask = np.zeros(n, dtype=int)
            mask[pick] = 1
            m = _topk_metrics(y, mask, base)
            rnd_prec.append(m["precision_at_k"])
            rnd_rec.append(m["recall_at_k"] if m["recall_at_k"] is not None else np.nan)
            rnd_lift.append(m["lift_at_k"] if m["lift_at_k"] is not None else np.nan)

        delta_pp = (per_m["precision_at_k"] - rec_m["precision_at_k"]) * 100
        for name, m in (("traditional_recency", rec_m), ("personalized_inactivity", per_m)):
            rows.append(
                {
                    "method": name,
                    "requested_k": k,
                    "actual_k": m["k"],
                    "precision_at_k": m["precision_at_k"],
                    "recall_at_k": m["recall_at_k"],
                    "lift_at_k": m["lift_at_k"],
                    "true_non_return": m["true_non_return"],
                    "false_alarm_returned": m["false_alarm_returned"],
                    "precision_vs_recency_pp": None
                    if name == "traditional_recency"
                    else float(delta_pp),
                }
            )
        rows.append(
            {
                "method": "random",
                "requested_k": k,
                "actual_k": k,
                "precision_at_k": float(np.mean(rnd_prec)),
                "precision_at_k_std": float(np.std(rnd_prec, ddof=1)),
                "recall_at_k": float(np.nanmean(rnd_rec)),
                "recall_at_k_std": float(np.nanstd(rnd_rec, ddof=1)),
                "lift_at_k": float(np.nanmean(rnd_lift)),
                "lift_at_k_std": float(np.nanstd(rnd_lift, ddof=1)),
                "true_non_return": None,
                "false_alarm_returned": None,
                "random_seeds": n_random_seeds,
                "precision_vs_recency_pp": None,
            }
        )

    table = pd.DataFrame(rows)
    auc = {}
    if y.min() != y.max():
        auc["recency_roc_auc"] = float(roc_auc_score(y, pop["Recency"]))
        auc["inactivity_ratio_roc_auc"] = float(roc_auc_score(y, pop["InactivityRatio"]))
        auc["recency_average_precision"] = float(average_precision_score(y, pop["Recency"]))
        auc["inactivity_ratio_average_precision"] = float(
            average_precision_score(y, pop["InactivityRatio"])
        )
    else:
        auc = {
            "recency_roc_auc": None,
            "inactivity_ratio_roc_auc": None,
            "recency_average_precision": None,
            "inactivity_ratio_average_precision": None,
            "undefined_reason": "Only one outcome class in the eligible population",
        }
    summary = {
        "eligible_n": n,
        "non_return_count": int(y.sum()),
        "return_count": int((1 - y).sum()),
        "population_non_return_rate": base,
        "ranking_scores": auc,
        "interpretation_rule": (
            "If personalized Precision@K is lower than recency, report that result. "
            "Do not claim the engine is superior without the lift numbers."
        ),
    }
    return table, summary


def make_replay_charts(pop: pd.DataFrame, metrics: pd.DataFrame, cutoff, valid_end) -> list[str]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    fig, ax = plt.subplots(figsize=(8, 2.2))
    ax.plot([pd.Timestamp("2009-12-01"), cutoff], [1, 1], lw=8, label="Historical features")
    ax.plot([cutoff, valid_end], [1, 1], lw=8, label="Validation outcomes")
    ax.set_yticks([])
    ax.set_title("Historical vs validation windows")
    ax.legend(loc="upper left")
    plt.tight_layout()
    p = CHART_DIR / "replay_timeline.png"
    plt.savefig(p, dpi=120)
    plt.close()
    saved.append(str(p))

    pivot_p = metrics[metrics["method"] != "random"].pivot(
        index="actual_k", columns="method", values="precision_at_k"
    )
    rnd = metrics[metrics["method"] == "random"].set_index("actual_k")["precision_at_k"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for col in pivot_p.columns:
        ax.plot(pivot_p.index, pivot_p[col], marker="o", label=col)
    ax.plot(rnd.index, rnd.values, marker="x", linestyle="--", label="random (mean)")
    ax.set_title("Precision@K (DidNotReturn in validation window)")
    ax.set_xlabel("K")
    ax.set_ylabel("Precision")
    ax.legend()
    plt.tight_layout()
    p = CHART_DIR / "precision_at_k.png"
    plt.savefig(p, dpi=120)
    plt.close()
    saved.append(str(p))

    pivot_l = metrics[metrics["method"] != "random"].pivot(
        index="actual_k", columns="method", values="lift_at_k"
    )
    rndl = metrics[metrics["method"] == "random"].set_index("actual_k")["lift_at_k"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for col in pivot_l.columns:
        ax.plot(pivot_l.index, pivot_l[col], marker="o", label=col)
    ax.plot(rndl.index, rndl.values, marker="x", linestyle="--", label="random (mean)")
    ax.axhline(1.0, color="gray", lw=0.8)
    ax.set_title("Lift@K vs eligible-population non-return rate")
    ax.set_xlabel("K")
    ax.set_ylabel("Lift")
    ax.legend()
    plt.tight_layout()
    p = CHART_DIR / "lift_at_k.png"
    plt.savefig(p, dpi=120)
    plt.close()
    saved.append(str(p))

    fig, ax = plt.subplots(figsize=(6, 4))
    kmax = int(metrics["actual_k"].max())
    sub = metrics.loc[metrics["actual_k"] == kmax]
    ax.bar(sub["method"], sub["precision_at_k"])
    ax.set_title(f"Precision@{kmax} by method")
    ax.set_ylabel("Precision")
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    p = CHART_DIR / "baseline_precision_comparison.png"
    plt.savefig(p, dpi=120)
    plt.close()
    saved.append(str(p))

    y = pop["DidNotReturn"].to_numpy(dtype=int)
    if y.min() != y.max():
        fig, ax = plt.subplots(figsize=(5, 5))
        for label, score in (
            ("Recency", pop["Recency"]),
            ("Inactivity ratio", pop["InactivityRatio"]),
        ):
            fpr, tpr, _ = roc_curve(y, score)
            ax.plot(fpr, tpr, label=label)
        ax.plot([0, 1], [0, 1], color="gray", lw=0.8)
        ax.set_title("ROC: score vs DidNotReturn")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend()
        plt.tight_layout()
        p = CHART_DIR / "replay_roc.png"
        plt.savefig(p, dpi=120)
        plt.close()
        saved.append(str(p))

        fig, ax = plt.subplots(figsize=(5, 5))
        for label, score in (
            ("Recency", pop["Recency"]),
            ("Inactivity ratio", pop["InactivityRatio"]),
        ):
            prec, rec, _ = precision_recall_curve(y, score)
            ax.plot(rec, prec, label=label)
        ax.set_title("Precision-recall: score vs DidNotReturn")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend()
        plt.tight_layout()
        p = CHART_DIR / "replay_pr.png"
        plt.savefig(p, dpi=120)
        plt.close()
        saved.append(str(p))

    fig, ax = plt.subplots(figsize=(7, 4))
    rates = pop.groupby("RiskCategory")["DidNotReturn"].mean().sort_values()
    ax.bar(rates.index.astype(str), rates.values)
    ax.set_title("Observed validation non-return rate by historical risk category")
    ax.set_ylabel("DidNotReturn rate")
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    p = CHART_DIR / "nonreturn_by_risk_category.png"
    plt.savefig(p, dpi=120)
    plt.close()
    saved.append(str(p))

    # Example: one non-return and one return among top personalized ranks
    top = pop.sort_values("PersonalizedRiskRank").head(20)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.scatter(top["PersonalizedRiskRank"], top["DidNotReturn"], c=top["DidNotReturn"], cmap="coolwarm")
    ax.set_title("Top-20 personalized ranks: 1=DidNotReturn in window")
    ax.set_xlabel("Personalized rank")
    ax.set_ylabel("DidNotReturn")
    plt.tight_layout()
    p = CHART_DIR / "example_historical_outcomes.png"
    plt.savefig(p, dpi=120)
    plt.close()
    saved.append(str(p))
    return saved


def run_historical_replay(
    identified_purchases: pd.DataFrame,
    cutoff: pd.Timestamp = DEFAULT_CUTOFF,
    valid_end: pd.Timestamp = DEFAULT_VALID_END,
    extra_cutoffs: list[tuple[pd.Timestamp, pd.Timestamp]] | None = None,
) -> dict:
    pop, meta = eligible_historical_customers(identified_purchases, cutoff, valid_end)
    metrics, summary = evaluate_rankings(pop)
    charts = make_replay_charts(pop, metrics, cutoff, valid_end)

    customer_out = pop[
        [
            "CustomerID",
            "HistoricalCutoff",
            "ValidationEndDate",
            "Recency",
            "MedianPurchaseInterval",
            "InactivityRatio",
            "RiskCategory",
            "RecencyRank",
            "PersonalizedRiskRank",
            "FuturePurchaseCount",
            "Returned",
            "DidNotReturn",
        ]
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cpath = OUT_DIR / "historical_replay.csv"
    customer_out.to_csv(cpath, index=False)
    bpath = OUT_DIR / "baseline_comparison.csv"
    metrics.to_csv(bpath, index=False)

    # Honest headline vs recency at largest K
    kmax = int(metrics["actual_k"].max())
    rec_p = float(
        metrics.loc[
            (metrics["method"] == "traditional_recency") & (metrics["actual_k"] == kmax),
            "precision_at_k",
        ].iloc[0]
    )
    per_p = float(
        metrics.loc[
            (metrics["method"] == "personalized_inactivity") & (metrics["actual_k"] == kmax),
            "precision_at_k",
        ].iloc[0]
    )
    delta_pp = (per_p - rec_p) * 100
    if delta_pp > 0.5:
        headline = (
            f"Personalized inactivity ranking improved Precision@{kmax} by {delta_pp:.2f} pp vs recency "
            f"({per_p:.3f} vs {rec_p:.3f})."
        )
    elif delta_pp < -0.5:
        headline = (
            f"Personalized inactivity ranking underperformed recency at Precision@{kmax} by {abs(delta_pp):.2f} pp "
            f"({per_p:.3f} vs {rec_p:.3f}). Recency already captures long absences; irregular buyers can inflate ratios."
        )
    else:
        headline = (
            f"Personalized inactivity and recency were similar at Precision@{kmax} "
            f"({per_p:.3f} vs {rec_p:.3f})."
        )

    extra_results = []
    if extra_cutoffs:
        for c, e in extra_cutoffs:
            try:
                p2, m2 = eligible_historical_customers(identified_purchases, c, e)
                met2, sum2 = evaluate_rankings(p2)
                extra_results.append(
                    {
                        "cutoff": str(c.date()),
                        "valid_end": str(e.date()),
                        "eligible_n": sum2["eligible_n"],
                        "population_non_return_rate": sum2["population_non_return_rate"],
                        "ranking_scores": sum2["ranking_scores"],
                        "precision_rows": met2.to_dict(orient="records"),
                    }
                )
            except ValueError as exc:
                extra_results.append({"cutoff": str(c.date()), "error": str(exc)})

    payload = {
        **meta,
        **summary,
        "headline": headline,
        "personalized_minus_recency_precision_pp_at_kmax": delta_pp,
        "kmax": kmax,
        "charts": charts,
        "robustness_earlier_cutoffs": extra_results,
        "status": "tested",
    }
    vpath = OUT_DIR / "validation_metrics.json"
    tmp = vpath.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, vpath)
    return payload
