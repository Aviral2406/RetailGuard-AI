"""Phase 2, Feature 1: Marketing Budget Optimizer.

Prioritizes eligible At Risk / Critical customers for retention outreach under
a fixed marketing budget and per-customer contact cost.

This is budget-constrained customer prioritization using configurable heuristic
weights, not a learned optimal campaign-response or causal uplift model.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retail_analysis import CHART_DIR, OUT_DIR, money, pct

EVIDENCE_ORDER = {
    "Insufficient": 0,
    "Limited": 1,
    "Moderate": 2,
    "Strong": 3,
}

DEFAULT_WEIGHTS: dict[str, float] = {
    "inactivity": 0.40,
    "aov": 0.25,
    "monetary": 0.20,
    "frequency": 0.15,
}

DEFAULT_ASSUMPTIONS: dict[str, Any] = {
    "budget_gbp": 5000.0,
    "contact_cost_gbp": 15.0,
    "min_inactivity_ratio": 2.0,
    "min_evidence_level": "Limited",
    "allowed_risk_categories": ("At Risk", "Critical"),
    "weights": dict(DEFAULT_WEIGHTS),
    "assumptions_label": "HYPOTHETICAL_EXAMPLE_CONFIGURATION",
}


def _clean_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf and numpy scalars into strict JSON values."""
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if pd.isna(obj) if not isinstance(obj, (str, bytes, bool)) else False:
        return None
    return obj


def _json_dump_strict(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_clean_json(obj), indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def normalize_weights(weights: dict[str, float] | None = None) -> dict[str, float]:
    """Validate non-negative priority weights and normalize them to sum to 1.0."""
    raw = dict(DEFAULT_WEIGHTS if weights is None else weights)
    expected_keys = ("inactivity", "aov", "monetary", "frequency")
    for k in expected_keys:
        if k not in raw:
            raise ValueError(f"Missing priority weight '{k}'")
        v = float(raw[k])
        if math.isnan(v) or math.isinf(v) or v < 0:
            raise ValueError(f"Priority weight '{k}' must be finite and non-negative, got {raw[k]}")
    total = sum(float(raw[k]) for k in expected_keys)
    if total <= 0:
        raise ValueError("Sum of priority weights must be strictly positive")
    return {k: float(raw[k]) / total for k in expected_keys}


def validate_budget_inputs(budget_gbp: float, contact_cost_gbp: float) -> tuple[float, float]:
    """Validate budget and per-customer contact cost."""
    b = float(budget_gbp)
    c = float(contact_cost_gbp)
    if math.isnan(b) or math.isinf(b) or b < 0:
        raise ValueError(f"Marketing budget must be finite and >= 0, got {budget_gbp}")
    if math.isnan(c) or math.isinf(c) or c <= 0:
        raise ValueError(f"Contact cost per customer must be finite and > 0, got {contact_cost_gbp}")
    return b, c


def prepare_campaign_candidates(
    risk_df: pd.DataFrame,
    min_inactivity_ratio: float = 2.0,
    min_evidence_level: str = "Limited",
    allowed_risk_categories: tuple[str, ...] = ("At Risk", "Critical"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split customer risk table into eligible campaign candidates and manual-review list.

    Customers with Insufficient Evidence are never placed in automatic retention
    targeting and are separated into the manual-review DataFrame.
    """
    if min_evidence_level not in EVIDENCE_ORDER:
        raise ValueError(f"Unknown min_evidence_level: {min_evidence_level}")
    if risk_df.empty:
        return risk_df.copy(), risk_df.copy()

    df = risk_df.copy()
    if df["CustomerID"].duplicated().any():
        raise ValueError("CustomerID must be unique in risk_df")

    min_ev_rank = max(1, EVIDENCE_ORDER[min_evidence_level])
    ev_rank = df["EvidenceLevel"].map(EVIDENCE_ORDER).fillna(0).astype(int)

    has_id = df["CustomerID"].notna()
    has_evidence = (df["RiskCategory"] != "Insufficient Evidence") & (ev_rank >= min_ev_rank)
    has_positive_spend = df["Monetary"].gt(0) & df["AverageOrderValue"].gt(0)
    has_valid_ratio = df["InactivityRatio"].notna() & (df["InactivityRatio"] >= float(min_inactivity_ratio))
    in_risk_cat = df["RiskCategory"].isin(allowed_risk_categories)

    eligible_mask = has_id & has_evidence & has_positive_spend & has_valid_ratio & in_risk_cat
    candidates = df.loc[eligible_mask].copy().reset_index(drop=True)

    manual_mask = df["RiskCategory"].eq("Insufficient Evidence") | (~has_evidence)
    manual_review = df.loc[manual_mask].copy().reset_index(drop=True)
    manual_review["ManualReviewReason"] = np.where(
        manual_review["RiskCategory"].eq("Insufficient Evidence"),
        "Insufficient purchase history (<3 distinct dates); do not auto-spend retention budget",
        f"EvidenceLevel below minimum threshold ({min_evidence_level})",
    )
    return candidates, manual_review


def score_candidates(
    candidates: pd.DataFrame,
    weights: dict[str, float] | None = None,
    use_recency_for_inactivity: bool = False,
) -> pd.DataFrame:
    """Compute transparent percentile-normalized heuristic PriorityScore (0-100)."""
    norm_w = normalize_weights(weights)
    df = candidates.copy()
    if df.empty:
        df["InactivityComponent"] = pd.Series(dtype=float)
        df["AOVComponent"] = pd.Series(dtype=float)
        df["MonetaryComponent"] = pd.Series(dtype=float)
        df["FrequencyComponent"] = pd.Series(dtype=float)
        df["PriorityScore"] = pd.Series(dtype=float)
        return df

    inact_col = "Recency" if use_recency_for_inactivity else "InactivityRatio"
    df["InactivityComponent"] = df[inact_col].rank(pct=True, method="average")
    df["AOVComponent"] = df["AverageOrderValue"].rank(pct=True, method="average")
    df["MonetaryComponent"] = df["Monetary"].rank(pct=True, method="average")
    df["FrequencyComponent"] = df["Frequency"].rank(pct=True, method="average")

    df["PriorityScore"] = 100.0 * (
        norm_w["inactivity"] * df["InactivityComponent"]
        + norm_w["aov"] * df["AOVComponent"]
        + norm_w["monetary"] * df["MonetaryComponent"]
        + norm_w["frequency"] * df["FrequencyComponent"]
    )
    return df


def select_campaign_targets(
    scored_candidates: pd.DataFrame,
    budget_gbp: float,
    contact_cost_gbp: float,
    ranking_strategy: str = "priority_score",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rank eligible candidates and select up to floor(budget / contact_cost)."""
    b, c = validate_budget_inputs(budget_gbp, contact_cost_gbp)
    max_affordable = int(math.floor(b / c))

    df = scored_candidates.copy()
    if df.empty:
        df["PriorityRank"] = pd.Series(dtype=int)
        df["ContactCost"] = pd.Series(dtype=float)
        df["SelectedForCampaign"] = pd.Series(dtype=bool)
        df["SelectionReason"] = pd.Series(dtype=str)
        meta = {
            "budget_gbp": money(b),
            "contact_cost_gbp": money(c),
            "max_affordable_customers": max_affordable,
            "eligible_customers": 0,
            "selected_customers": 0,
            "total_contact_cost_gbp": 0.0,
            "remaining_budget_gbp": money(b),
            "ranking_strategy": ranking_strategy,
        }
        return df, meta

    sort_map = {
        "priority_score": (["PriorityScore", "InactivityRatio", "Monetary", "CustomerID"], [False, False, False, True]),
        "inactivity": (["InactivityRatio", "Monetary", "CustomerID"], [False, False, True]),
        "recency": (["Recency", "Monetary", "CustomerID"], [False, False, True]),
        "monetary": (["Monetary", "InactivityRatio", "CustomerID"], [False, False, True]),
    }
    if ranking_strategy not in sort_map:
        raise ValueError(f"Unsupported ranking_strategy: {ranking_strategy}")

    cols, asc = sort_map[ranking_strategy]
    df = df.sort_values(cols, ascending=asc).reset_index(drop=True)
    df["PriorityRank"] = np.arange(1, len(df) + 1)

    selected_n = min(max_affordable, len(df))
    df["ContactCost"] = money(c)
    df["SelectedForCampaign"] = df["PriorityRank"] <= selected_n

    reasons = []
    for _, row in df.iterrows():
        if row["SelectedForCampaign"]:
            reasons.append(
                f"Selected (Rank {int(row['PriorityRank'])}/{len(df)} via {ranking_strategy}): "
                f"{row['RiskCategory']} (ratio={row['InactivityRatio']:.2f}, "
                f"Monetary=£{row['Monetary']:,.2f}, Evidence={row['EvidenceLevel']})"
            )
        elif max_affordable == 0:
            reasons.append("Not selected: budget insufficient for 1 customer contact")
        else:
            reasons.append(
                f"Not selected: rank {int(row['PriorityRank'])} exceeds budget capacity ({selected_n})"
            )
    df["SelectionReason"] = reasons

    total_cost = money(selected_n * c)
    meta = {
        "budget_gbp": money(b),
        "contact_cost_gbp": money(c),
        "max_affordable_customers": max_affordable,
        "eligible_customers": int(len(df)),
        "selected_customers": int(selected_n),
        "total_contact_cost_gbp": total_cost,
        "remaining_budget_gbp": money(b - total_cost),
        "budget_exceeds_eligible": max_affordable > len(df),
        "ranking_strategy": ranking_strategy,
    }
    return df, meta


def compare_targeting_strategies(
    scored_candidates: pd.DataFrame,
    budget_gbp: float,
    contact_cost_gbp: float,
    n_random_seeds: int = 30,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Compare targeting strategies on the exact same eligible population and budget."""
    b, c = validate_budget_inputs(budget_gbp, contact_cost_gbp)
    max_affordable = int(math.floor(b / c))
    n = len(scored_candidates)
    selected_n = min(max_affordable, n)

    if n == 0 or selected_n == 0:
        return pd.DataFrame(
            columns=[
                "strategy",
                "eligible_customers",
                "selected_count",
                "total_contact_cost_gbp",
                "total_historical_monetary_gbp",
                "mean_monetary_gbp",
                "mean_aov_gbp",
                "mean_frequency",
                "mean_inactivity_ratio",
                "mean_recency_days",
                "pct_critical",
                "pct_at_risk",
                "note",
            ]
        )

    def _summarize(sub: pd.DataFrame, name: str, note: str) -> dict[str, Any]:
        return {
            "strategy": name,
            "eligible_customers": n,
            "selected_count": int(len(sub)),
            "total_contact_cost_gbp": money(len(sub) * c),
            "total_historical_monetary_gbp": money(sub["Monetary"].sum()),
            "mean_monetary_gbp": money(sub["Monetary"].mean()),
            "mean_aov_gbp": money(sub["AverageOrderValue"].mean()),
            "mean_frequency": round(float(sub["Frequency"].mean()), 2),
            "mean_inactivity_ratio": round(float(sub["InactivityRatio"].mean()), 2),
            "mean_recency_days": round(float(sub["Recency"].mean()), 1),
            "pct_critical": pct(int((sub["RiskCategory"] == "Critical").sum()), len(sub)),
            "pct_at_risk": pct(int((sub["RiskCategory"] == "At Risk").sum()), len(sub)),
            "note": note,
        }

    rows = []
    # 1. Random selection (averaged across seeds)
    rnd_stats = []
    for i in range(n_random_seeds):
        rng = np.random.RandomState(random_seed + i)
        idx = rng.choice(n, size=selected_n, replace=False)
        rnd_stats.append(_summarize(scored_candidates.iloc[idx], "random", ""))
    rnd_df = pd.DataFrame(rnd_stats)
    rows.append(
        {
            "strategy": "random",
            "eligible_customers": n,
            "selected_count": selected_n,
            "total_contact_cost_gbp": money(selected_n * c),
            "total_historical_monetary_gbp": money(rnd_df["total_historical_monetary_gbp"].mean()),
            "mean_monetary_gbp": money(rnd_df["mean_monetary_gbp"].mean()),
            "mean_aov_gbp": money(rnd_df["mean_aov_gbp"].mean()),
            "mean_frequency": round(float(rnd_df["mean_frequency"].mean()), 2),
            "mean_inactivity_ratio": round(float(rnd_df["mean_inactivity_ratio"].mean()), 2),
            "mean_recency_days": round(float(rnd_df["mean_recency_days"].mean()), 1),
            "pct_critical": round(float(rnd_df["pct_critical"].mean()), 2),
            "pct_at_risk": round(float(rnd_df["pct_at_risk"].mean()), 2),
            "note": f"Mean across {n_random_seeds} random seeds; descriptive only, not causal uplift.",
        }
    )

    # 2-5. Deterministic strategies
    strategies = [
        ("historical_spending", ["Monetary", "CustomerID"], [False, True], "Ranks by historical Monetary value."),
        ("personalized_inactivity", ["InactivityRatio", "CustomerID"], [False, True], "Ranks by uncapped InactivityRatio."),
        ("traditional_recency", ["Recency", "CustomerID"], [False, True], "Alternative baseline: ranks by Recency days."),
        ("combined_priority_score", ["PriorityScore", "InactivityRatio", "Monetary", "CustomerID"], [False, False, False, True], "Configurable weighted percentile score."),
    ]
    for name, cols, asc, note in strategies:
        sub = scored_candidates.sort_values(cols, ascending=asc).head(selected_n)
        rows.append(_summarize(sub, name, note))

    return pd.DataFrame(rows)


def make_budget_charts(ranked: pd.DataFrame, comparison: pd.DataFrame) -> list[str]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    saved = []

    if not comparison.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(comparison["strategy"][::-1], comparison["total_historical_monetary_gbp"][::-1])
        ax.set_title("Selected historical spend by targeting strategy (descriptive, not campaign profit)")
        ax.set_xlabel("Historical Monetary Value (GBP)")
        plt.tight_layout()
        p = CHART_DIR / "budget_strategy_comparison.png"
        plt.savefig(p, dpi=120)
        plt.close()
        saved.append(str(p))

    if not ranked.empty:
        fig, ax = plt.subplots(figsize=(7, 4))
        sel = ranked.loc[ranked["SelectedForCampaign"], "PriorityScore"]
        unsel = ranked.loc[~ranked["SelectedForCampaign"], "PriorityScore"]
        bins = np.linspace(0, 100, 26)
        ax.hist(unsel, bins=bins, alpha=0.6, label="Eligible (not selected)")
        ax.hist(sel, bins=bins, alpha=0.8, label="Selected for campaign")
        ax.set_title("Priority score distribution among eligible At Risk / Critical customers")
        ax.set_xlabel("Heuristic Priority Score (0-100)")
        ax.set_ylabel("Customers")
        ax.legend()
        plt.tight_layout()
        p = CHART_DIR / "priority_score_distribution.png"
        plt.savefig(p, dpi=120)
        plt.close()
        saved.append(str(p))

    return saved


def run_budget_optimizer(
    risk_df: pd.DataFrame | None = None,
    validation_summary: dict[str, Any] | None = None,
    budget_gbp: float = DEFAULT_ASSUMPTIONS["budget_gbp"],
    contact_cost_gbp: float = DEFAULT_ASSUMPTIONS["contact_cost_gbp"],
    min_inactivity_ratio: float = DEFAULT_ASSUMPTIONS["min_inactivity_ratio"],
    min_evidence_level: str = DEFAULT_ASSUMPTIONS["min_evidence_level"],
    weights: dict[str, float] | None = None,
    ranking_strategy: str = "priority_score",
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Execute the Marketing Budget Optimizer end-to-end."""
    if risk_df is None:
        risk_path = OUT_DIR / "customer_risk.csv"
        if not risk_path.exists():
            raise FileNotFoundError(f"Missing {risk_path}; run Phase 1 first.")
        risk_df = pd.read_csv(risk_path)

    if validation_summary is None:
        val_path = OUT_DIR / "validation_metrics.json"
        if val_path.exists():
            validation_summary = json.loads(val_path.read_text(encoding="utf-8"))

    norm_weights = normalize_weights(weights)
    candidates, manual_review = prepare_campaign_candidates(
        risk_df,
        min_inactivity_ratio=min_inactivity_ratio,
        min_evidence_level=min_evidence_level,
    )

    # Check historical replay reliability note
    replay_note = "Historical replay validation not provided."
    recency_outperformed = False
    if validation_summary:
        delta_pp = validation_summary.get("personalized_minus_recency_precision_pp_at_kmax")
        headline = validation_summary.get("headline", "")
        if delta_pp is not None and float(delta_pp) < 0:
            recency_outperformed = True
            replay_note = (
                f"LIMITATION: {headline} Traditional recency is supported as an alternative "
                "ranking strategy (`ranking_strategy='recency'`). Historical Replay validates only "
                "the risk-ranking component on past non-return, not the combined priority score "
                "or causal campaign effectiveness."
            )
        else:
            replay_note = (
                f"Historical replay context: {headline} Replay validates only the risk component "
                "on past non-return, not the combined priority score or causal campaign lift."
            )

    scored = score_candidates(candidates, weights=norm_weights)
    ranked, sel_meta = select_campaign_targets(
        scored,
        budget_gbp=budget_gbp,
        contact_cost_gbp=contact_cost_gbp,
        ranking_strategy=ranking_strategy,
    )
    comparison = compare_targeting_strategies(scored, budget_gbp=budget_gbp, contact_cost_gbp=contact_cost_gbp)

    out_cols = [
        "CustomerID",
        "RFMSegment",
        "Monetary",
        "Frequency",
        "AverageOrderValue",
        "Recency",
        "InactivityRatio",
        "RiskScore",
        "RiskCategory",
        "EvidenceLevel",
        "PriorityScore",
        "PriorityRank",
        "ContactCost",
        "SelectedForCampaign",
        "SelectionReason",
    ]
    existing_cols = [c for c in out_cols if c in ranked.columns]
    ranked_out = ranked.loc[:, existing_cols].copy()
    targets_out = ranked_out.loc[ranked_out["SelectedForCampaign"]].copy()

    charts: list[str] = []
    if write_outputs:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        ranked_out.to_csv(OUT_DIR / "budget_candidates.csv", index=False)
        targets_out.to_csv(OUT_DIR / "campaign_targets.csv", index=False)
        comparison.to_csv(OUT_DIR / "targeting_strategy_comparison.csv", index=False)
        charts = make_budget_charts(ranked_out, comparison)

    summary = {
        "status": "completed",
        "assumptions_label": "HYPOTHETICAL_EXAMPLE_CONFIGURATION",
        "parameters": {
            "budget_gbp": sel_meta["budget_gbp"],
            "contact_cost_gbp": sel_meta["contact_cost_gbp"],
            "min_inactivity_ratio": float(min_inactivity_ratio),
            "min_evidence_level": min_evidence_level,
            "weights_normalized": norm_weights,
            "ranking_strategy": ranking_strategy,
        },
        "population": {
            "total_identified_customers": int(len(risk_df)),
            "eligible_candidates": sel_meta["eligible_customers"],
            "manual_review_insufficient_or_low_evidence": int(len(manual_review)),
            "max_affordable_customers": sel_meta["max_affordable_customers"],
            "selected_customers": sel_meta["selected_customers"],
            "total_contact_cost_gbp": sel_meta["total_contact_cost_gbp"],
            "remaining_budget_gbp": sel_meta["remaining_budget_gbp"],
            "budget_exceeds_eligible": sel_meta.get("budget_exceeds_eligible", False),
        },
        "selected_portfolio_historical_stats": {
            "total_historical_monetary_gbp": money(targets_out["Monetary"].sum()) if len(targets_out) else 0.0,
            "mean_historical_monetary_gbp": money(targets_out["Monetary"].mean()) if len(targets_out) else 0.0,
            "mean_aov_gbp": money(targets_out["AverageOrderValue"].mean()) if len(targets_out) else 0.0,
            "critical_count": int((targets_out["RiskCategory"] == "Critical").sum()) if len(targets_out) else 0,
            "at_risk_count": int((targets_out["RiskCategory"] == "At Risk").sum()) if len(targets_out) else 0,
        },
        "recency_outperformed_personalized_in_replay": recency_outperformed,
        "validation_caveat": replay_note,
        "methodology_caveats": [
            "Priority weights are configurable heuristics, not learned optimal marketing weights.",
            "Selected historical Monetary value is past spend, not guaranteed recoverable revenue.",
            "Customers with Insufficient Evidence are excluded from automated targeting.",
        ],
        "strategy_comparison": comparison.to_dict(orient="records"),
        "charts": charts,
    }

    if write_outputs:
        _json_dump_strict(OUT_DIR / "budget_summary.json", summary)

    return {
        "summary": summary,
        "candidates": ranked_out,
        "targets": targets_out,
        "manual_review": manual_review,
        "comparison": comparison,
    }
