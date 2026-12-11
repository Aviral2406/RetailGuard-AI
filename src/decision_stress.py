"""Phase 2, Feature 2: Decision Stress Testing.

Evaluates whether recommended retention campaign customer lists remain
consistent when reasonable data-cleaning policies, outlier treatments,
priority weights, and eligibility thresholds change.

Stability metrics represent robustness to tested assumptions, not statistical
confidence or campaign success probabilities.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from budget_optimizer import (
    DEFAULT_ASSUMPTIONS,
    DEFAULT_WEIGHTS,
    _json_dump_strict,
    prepare_campaign_candidates,
    score_candidates,
    select_campaign_targets,
)
from customer_risk import build_customer_risk
from retail_analysis import (
    CHART_DIR,
    OUT_DIR,
    PROCESSED_DIR,
    add_features,
    coerce_types,
    compute_rfm,
    money,
    pct,
    read_dataframe,
)

log = logging.getLogger("retailguard")

CLOUD_DIR = Path(__file__).resolve().parents[1] / "data" / "cloud"
CLOUD_STRESS_PATH = CLOUD_DIR / "stress_scenario_features.parquet"
CLOUD_TIMELINE_PATH = CLOUD_DIR / "customer_daily_purchases.parquet"
CLOUD_META_PATH = CLOUD_DIR / "cloud_meta.json"

STABLE_THRESHOLD = 0.80
MODERATE_THRESHOLD = 0.50


def stability_category(rate: float, stable_min: float = STABLE_THRESHOLD, moderate_min: float = MODERATE_THRESHOLD) -> str:
    if rate >= stable_min:
        return "Stable"
    if rate >= moderate_min:
        return "Moderate Stability"
    return "Unstable"


def compute_set_overlap(baseline_ids: set[int], scenario_ids: set[int]) -> dict[str, Any]:
    """Compute baseline overlap and Jaccard similarity between two customer ID sets."""
    inter = len(baseline_ids & scenario_ids)
    union = len(baseline_ids | scenario_ids)
    b_n = len(baseline_ids)
    s_n = len(scenario_ids)
    return {
        "baseline_count": b_n,
        "scenario_count": s_n,
        "intersection_count": inter,
        "union_count": union,
        "baseline_overlap": (inter / b_n) if b_n > 0 else None,
        "jaccard_similarity": (inter / union) if union > 0 else None,
    }


def _select_from_risk(
    risk_df: pd.DataFrame,
    budget_gbp: float,
    contact_cost_gbp: float,
    min_inactivity_ratio: float = 2.0,
    min_evidence_level: str = "Limited",
    weights: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, set[int], int]:
    candidates, _ = prepare_campaign_candidates(
        risk_df,
        min_inactivity_ratio=min_inactivity_ratio,
        min_evidence_level=min_evidence_level,
    )
    scored = score_candidates(candidates, weights=weights)
    ranked, meta = select_campaign_targets(
        scored,
        budget_gbp=budget_gbp,
        contact_cost_gbp=contact_cost_gbp,
    )
    selected_ids = set(
        ranked.loc[ranked["SelectedForCampaign"], "CustomerID"].astype(int).tolist()
    )
    return ranked, selected_ids, int(meta["eligible_customers"])


def _build_s2_alt_duplicates_risk(
    raw_tx: pd.DataFrame,
    base_risk: pd.DataFrame,
    ref_date: pd.Timestamp,
) -> pd.DataFrame:
    """Scenario 2: keep exact duplicate rows instead of dropping them."""
    typed, _ = coerce_types(raw_tx)
    typed = add_features(typed)
    valid = typed.loc[typed["IsValidRecord"]]
    ident_pos = valid.loc[valid["PositivePurchaseFlag"] & ~valid["IsMissingCustomer"]]
    rfm, _ = compute_rfm(valid, reference_date=ref_date)
    if "RFMSegment" in base_risk.columns:
        seg_map = base_risk.set_index("CustomerID")["RFMSegment"]
        rfm["RFMSegment"] = rfm["CustomerID"].map(seg_map).fillna("Unassigned")
    return build_customer_risk(rfm, ident_pos, ref_date)


def _build_s3_net_spending_risk(
    valid_tx: pd.DataFrame,
    base_risk: pd.DataFrame,
) -> pd.DataFrame:
    """Scenario 3: replace gross positive Monetary/AOV with signed net customer spending.

    Preserves positive-purchase dates, Frequency, and InactivityRatio definitions.
    """
    ident_valid = valid_tx.loc[~valid_tx["IsMissingCustomer"] & (valid_tx["PositivePurchaseFlag"] | valid_tx["NegativeAdjustmentFlag"])]
    net_spend = ident_valid.groupby("CustomerID")["Revenue"].sum().rename("NetMonetary")

    df = base_risk.copy()
    df["Monetary"] = df["CustomerID"].map(net_spend).fillna(0.0).astype(float)
    safe_freq = df["Frequency"].where(df["Frequency"].gt(0), np.nan)
    df["AverageOrderValue"] = df["Monetary"] / safe_freq
    return df


def _build_s4_outlier_cap_risk(
    valid_tx: pd.DataFrame,
    base_risk: pd.DataFrame,
    cap_quantile: float = 0.999,
) -> tuple[pd.DataFrame, float]:
    """Scenario 4: cap positive-purchase line Revenue at 99.9th percentile without deleting wholesale customers."""
    ident_pos = valid_tx.loc[valid_tx["PositivePurchaseFlag"] & ~valid_tx["IsMissingCustomer"], ["CustomerID", "Revenue"]].copy()
    cap_val = float(ident_pos["Revenue"].quantile(cap_quantile)) if len(ident_pos) else 0.0
    ident_pos["CappedRevenue"] = ident_pos["Revenue"].clip(upper=cap_val)
    capped_mon = ident_pos.groupby("CustomerID")["CappedRevenue"].sum().rename("CappedMonetary")

    df = base_risk.copy()
    df["Monetary"] = df["CustomerID"].map(capped_mon).fillna(df["Monetary"]).astype(float)
    safe_freq = df["Frequency"].where(df["Frequency"].gt(0), np.nan)
    df["AverageOrderValue"] = df["Monetary"] / safe_freq
    return df, cap_val


def export_cloud_artifacts(
    risk_df: pd.DataFrame | None = None,
    valid_tx: pd.DataFrame | None = None,
    raw_tx: pd.DataFrame | None = None,
    cloud_dir: Path = CLOUD_DIR,
) -> dict[str, Any]:
    """Export compact Parquet artifacts (<1 MB) for Streamlit Community Cloud.

    Produces:
    - stress_scenario_features.parquet: customer-level features for S2, S3, S4
    - customer_daily_purchases.parquet: daily purchase totals per CustomerID
    - cloud_meta.json: metadata including S4 line-cap threshold
    """
    if risk_df is None:
        risk_df = pd.read_csv(OUT_DIR / "customer_risk.csv")
    if valid_tx is None:
        all_tx = read_dataframe(PROCESSED_DIR / "transactions.parquet")
        valid_tx = all_tx.loc[all_tx["IsValidRecord"]]
    if raw_tx is None:
        raw_tx = read_dataframe(PROCESSED_DIR / "transactions_raw.parquet")

    ref_date = pd.Timestamp(risk_df["AnalysisReferenceDate"].iloc[0])
    keep_cols = [
        "CustomerID",
        "RFMSegment",
        "Recency",
        "Frequency",
        "Monetary",
        "AverageOrderValue",
        "InactivityRatio",
        "RiskScore",
        "RiskCategory",
        "EvidenceLevel",
    ]

    s2_risk = _build_s2_alt_duplicates_risk(raw_tx, risk_df, ref_date).loc[:, keep_cols].copy()
    s2_risk["ScenarioID"] = "S2_alt_duplicates"

    s3_risk = _build_s3_net_spending_risk(valid_tx, risk_df).loc[:, keep_cols].copy()
    s3_risk["ScenarioID"] = "S3_net_spending"

    s4_risk, cap_val = _build_s4_outlier_cap_risk(valid_tx, risk_df, cap_quantile=0.999)
    s4_risk = s4_risk.loc[:, keep_cols].copy()
    s4_risk["ScenarioID"] = "S4_outlier_cap"

    stress_cloud = pd.concat([s2_risk, s3_risk, s4_risk], ignore_index=True)
    stress_cloud["CustomerID"] = stress_cloud["CustomerID"].astype("int32")

    ident = valid_tx.loc[
        valid_tx["PositivePurchaseFlag"] & ~valid_tx["IsMissingCustomer"],
        ["CustomerID", "InvoiceDate", "Revenue"],
    ].copy()
    ident["PurchaseDate"] = ident["InvoiceDate"].dt.normalize()
    daily = ident.groupby(["CustomerID", "PurchaseDate"], as_index=False)["Revenue"].sum()
    daily["CustomerID"] = daily["CustomerID"].astype("int32")

    cloud_dir.mkdir(parents=True, exist_ok=True)
    stress_path = cloud_dir / "stress_scenario_features.parquet"
    timeline_path = cloud_dir / "customer_daily_purchases.parquet"
    meta_path = cloud_dir / "cloud_meta.json"

    stress_cloud.to_parquet(stress_path, index=False)
    daily.to_parquet(timeline_path, index=False)
    meta = {
        "reference_date": str(ref_date.date()),
        "s4_line_cap_gbp": float(cap_val),
        "stress_rows": int(len(stress_cloud)),
        "timeline_rows": int(len(daily)),
        "stress_bytes": int(stress_path.stat().st_size),
        "timeline_bytes": int(timeline_path.stat().st_size),
    }
    _json_dump_strict(meta_path, meta)
    return meta


def make_stress_charts(
    scenario_df: pd.DataFrame,
    stability_df: pd.DataFrame,
) -> list[str]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    saved = []

    eval_df = scenario_df.loc[scenario_df["status"] == "evaluated"].copy()
    if not eval_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(eval_df["scenario_label"][::-1], eval_df["baseline_overlap_pct"][::-1])
        ax.set_xlim(0, 105)
        ax.set_title("Baseline overlap (%) across stress-test scenarios")
        ax.set_xlabel("Baseline Overlap (%)")
        plt.tight_layout()
        p = CHART_DIR / "stress_baseline_overlap.png"
        plt.savefig(p, dpi=120)
        plt.close()
        saved.append(str(p))

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(eval_df["scenario_label"][::-1], eval_df["jaccard_similarity"][::-1])
        ax.set_xlim(0, 1.05)
        ax.set_title("Jaccard similarity to baseline selection across scenarios")
        ax.set_xlabel("Jaccard Similarity (0-1)")
        plt.tight_layout()
        p = CHART_DIR / "stress_jaccard_similarity.png"
        plt.savefig(p, dpi=120)
        plt.close()
        saved.append(str(p))

    if not stability_df.empty:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(stability_df["selection_stability_pct"], bins=10, range=(0, 100), edgecolor="white")
        ax.set_title("Customer selection stability distribution (selected in >=1 scenario)")
        ax.set_xlabel("Selection Stability (% of evaluated scenarios)")
        ax.set_ylabel("Customers")
        plt.tight_layout()
        p = CHART_DIR / "stress_stability_distribution.png"
        plt.savefig(p, dpi=120)
        plt.close()
        saved.append(str(p))

        order = ["Stable", "Moderate Stability", "Unstable"]
        counts = stability_df["StabilityCategory"].value_counts().reindex(order).fillna(0)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(counts.index, counts.values)
        ax.set_title("Stable vs Moderate vs Unstable campaign targets")
        ax.set_ylabel("Customers")
        plt.tight_layout()
        p = CHART_DIR / "stress_stable_vs_unstable.png"
        plt.savefig(p, dpi=120)
        plt.close()
        saved.append(str(p))

    return saved


def run_decision_stress_test(
    risk_df: pd.DataFrame | None = None,
    valid_tx: pd.DataFrame | None = None,
    raw_tx: pd.DataFrame | None = None,
    budget_gbp: float = DEFAULT_ASSUMPTIONS["budget_gbp"],
    contact_cost_gbp: float = DEFAULT_ASSUMPTIONS["contact_cost_gbp"],
    write_outputs: bool = True,
    allow_cloud_cache: bool = True,
) -> dict[str, Any]:
    """Run all 7 decision stress-test scenarios and compute customer stability."""
    if risk_df is None:
        risk_path = OUT_DIR / "customer_risk.csv"
        if not risk_path.exists():
            raise FileNotFoundError(f"Missing {risk_path}; run Phase 1 first.")
        risk_df = pd.read_csv(risk_path)

    explicit_empty_tx = (
        valid_tx is not None and valid_tx.empty and raw_tx is not None and raw_tx.empty
    )

    cloud_stress_df: pd.DataFrame | None = None
    cloud_cap_val: float | None = None
    if allow_cloud_cache and not explicit_empty_tx and CLOUD_STRESS_PATH.exists():
        try:
            cloud_stress_df = pd.read_parquet(CLOUD_STRESS_PATH)
            if CLOUD_META_PATH.exists():
                import json

                cloud_cap_val = json.loads(CLOUD_META_PATH.read_text(encoding="utf-8")).get("s4_line_cap_gbp")
        except Exception as exc:
            log.warning("Could not load cloud stress features: %s", exc)
            cloud_stress_df = None

    # Only load heavy local transaction caches if cloud features are unavailable
    if valid_tx is None and cloud_stress_df is None:
        tx_path = PROCESSED_DIR / "transactions.parquet"
        if tx_path.exists() or tx_path.with_suffix(".pkl").exists():
            all_tx = read_dataframe(tx_path)
            valid_tx = all_tx.loc[all_tx["IsValidRecord"]]

    if raw_tx is None and cloud_stress_df is None:
        raw_path = PROCESSED_DIR / "transactions_raw.parquet"
        if raw_path.exists() or raw_path.with_suffix(".pkl").exists():
            try:
                raw_tx = read_dataframe(raw_path)
            except Exception as exc:
                log.warning("Could not load raw transaction cache for S2: %s", exc)
                raw_tx = None

    ref_date = pd.Timestamp(risk_df["AnalysisReferenceDate"].iloc[0])

    # Baseline (S1)
    base_ranked, base_ids, base_elig_n = _select_from_risk(
        risk_df,
        budget_gbp=budget_gbp,
        contact_cost_gbp=contact_cost_gbp,
        min_inactivity_ratio=2.0,
        min_evidence_level="Limited",
        weights=DEFAULT_WEIGHTS,
    )

    scenario_records: list[dict[str, Any]] = []
    scenario_selections: dict[str, set[int]] = {}

    def _record(
        sid: str,
        label: str,
        category: str,
        description: str,
        status: str,
        sel_ids: set[int] | None = None,
        elig_n: int | None = None,
        reason: str = "",
    ) -> None:
        if status != "evaluated" or sel_ids is None:
            scenario_records.append(
                {
                    "scenario_id": sid,
                    "scenario_label": label,
                    "category": category,
                    "description": description,
                    "status": status,
                    "unavailable_reason": reason,
                    "eligible_customers": None,
                    "selected_customers": None,
                    "baseline_overlap": None,
                    "baseline_overlap_pct": None,
                    "jaccard_similarity": None,
                    "intersection_count": None,
                    "union_count": None,
                }
            )
            return
        ov = compute_set_overlap(base_ids, sel_ids)
        scenario_selections[sid] = sel_ids
        scenario_records.append(
            {
                "scenario_id": sid,
                "scenario_label": label,
                "category": category,
                "description": description,
                "status": "evaluated",
                "unavailable_reason": "",
                "eligible_customers": elig_n,
                "selected_customers": len(sel_ids),
                "baseline_overlap": ov["baseline_overlap"],
                "baseline_overlap_pct": round(ov["baseline_overlap"] * 100.0, 2) if ov["baseline_overlap"] is not None else None,
                "jaccard_similarity": round(ov["jaccard_similarity"], 4) if ov["jaccard_similarity"] is not None else None,
                "intersection_count": ov["intersection_count"],
                "union_count": ov["union_count"],
            }
        )

    # S1: Standard Baseline
    _record(
        "S1_baseline",
        "S1: Baseline Policy",
        "baseline",
        "Standard dedup, gross positive spend, uncapped monetary, default weights (40/25/20/15), Limited+ evidence, ratio >= 2.0",
        "evaluated",
        base_ids,
        base_elig_n,
    )

    # S2: Alternative duplicate handling
    if raw_tx is not None and not raw_tx.empty:
        log.info("Stress test S2: recalculating features without exact duplicate removal")
        s2_risk = _build_s2_alt_duplicates_risk(raw_tx, risk_df, ref_date)
        _, s2_ids, s2_elig_n = _select_from_risk(s2_risk, budget_gbp=budget_gbp, contact_cost_gbp=contact_cost_gbp)
        _record(
            "S2_alt_duplicates",
            "S2: Keep Exact Duplicates",
            "data_cleaning",
            "Retains exact duplicate rows in raw transactions before RFM and risk recalculation",
            "evaluated",
            s2_ids,
            s2_elig_n,
        )
    elif cloud_stress_df is not None and "S2_alt_duplicates" in set(cloud_stress_df["ScenarioID"]):
        log.info("Stress test S2: using compact cloud customer features")
        s2_risk = cloud_stress_df.loc[cloud_stress_df["ScenarioID"] == "S2_alt_duplicates"].copy()
        _, s2_ids, s2_elig_n = _select_from_risk(s2_risk, budget_gbp=budget_gbp, contact_cost_gbp=contact_cost_gbp)
        _record(
            "S2_alt_duplicates",
            "S2: Keep Exact Duplicates",
            "data_cleaning",
            "Retains exact duplicate rows in raw transactions before RFM and risk recalculation",
            "evaluated",
            s2_ids,
            s2_elig_n,
        )
    else:
        _record(
            "S2_alt_duplicates",
            "S2: Keep Exact Duplicates",
            "data_cleaning",
            "Retains exact duplicate rows in raw transactions before RFM and risk recalculation",
            "unavailable",
            reason="Raw pre-deduplication transaction cache unavailable",
        )

    # S3: Gross vs Net spending
    if valid_tx is not None and not valid_tx.empty:
        log.info("Stress test S3: recalculating net customer spending")
        s3_risk = _build_s3_net_spending_risk(valid_tx, risk_df)
        _, s3_ids, s3_elig_n = _select_from_risk(s3_risk, budget_gbp=budget_gbp, contact_cost_gbp=contact_cost_gbp)
        _record(
            "S3_net_spending",
            "S3: Net Signed Spending",
            "data_cleaning",
            "Uses signed net customer spending (gross minus cancellations/adjustments) for Monetary & AOV",
            "evaluated",
            s3_ids,
            s3_elig_n,
        )
    elif cloud_stress_df is not None and "S3_net_spending" in set(cloud_stress_df["ScenarioID"]):
        log.info("Stress test S3: using compact cloud customer features")
        s3_risk = cloud_stress_df.loc[cloud_stress_df["ScenarioID"] == "S3_net_spending"].copy()
        _, s3_ids, s3_elig_n = _select_from_risk(s3_risk, budget_gbp=budget_gbp, contact_cost_gbp=contact_cost_gbp)
        _record(
            "S3_net_spending",
            "S3: Net Signed Spending",
            "data_cleaning",
            "Uses signed net customer spending (gross minus cancellations/adjustments) for Monetary & AOV",
            "evaluated",
            s3_ids,
            s3_elig_n,
        )
    else:
        _record(
            "S3_net_spending",
            "S3: Net Signed Spending",
            "data_cleaning",
            "Uses signed net customer spending (gross minus cancellations/adjustments) for Monetary & AOV",
            "unavailable",
            reason="Valid transaction cache unavailable",
        )

    # S4: Outlier capping
    if valid_tx is not None and not valid_tx.empty:
        log.info("Stress test S4: capping extreme positive line revenue at 99.9th percentile")
        s4_risk, cap_val = _build_s4_outlier_cap_risk(valid_tx, risk_df, cap_quantile=0.999)
        _, s4_ids, s4_elig_n = _select_from_risk(s4_risk, budget_gbp=budget_gbp, contact_cost_gbp=contact_cost_gbp)
        _record(
            "S4_outlier_cap",
            "S4: Line Outlier Cap (99.9%)",
            "data_cleaning",
            f"Winsorizes positive line revenue at 99.9th percentile (£{cap_val:,.2f}) without deleting wholesale customers",
            "evaluated",
            s4_ids,
            s4_elig_n,
        )
    elif cloud_stress_df is not None and "S4_outlier_cap" in set(cloud_stress_df["ScenarioID"]):
        log.info("Stress test S4: using compact cloud customer features")
        s4_risk = cloud_stress_df.loc[cloud_stress_df["ScenarioID"] == "S4_outlier_cap"].copy()
        _, s4_ids, s4_elig_n = _select_from_risk(s4_risk, budget_gbp=budget_gbp, contact_cost_gbp=contact_cost_gbp)
        cap_txt = f" (£{cloud_cap_val:,.2f})" if cloud_cap_val is not None else ""
        _record(
            "S4_outlier_cap",
            "S4: Line Outlier Cap (99.9%)",
            "data_cleaning",
            f"Winsorizes positive line revenue at 99.9th percentile{cap_txt} without deleting wholesale customers",
            "evaluated",
            s4_ids,
            s4_elig_n,
        )
    else:
        _record(
            "S4_outlier_cap",
            "S4: Line Outlier Cap (99.9%)",
            "data_cleaning",
            "Winsorizes positive line revenue at 99.9th percentile without deleting wholesale customers",
            "unavailable",
            reason="Valid transaction cache unavailable",
        )

    # S5: Value-heavy weights
    w_value = {"inactivity": 0.20, "aov": 0.30, "monetary": 0.35, "frequency": 0.15}
    _, s5_ids, s5_elig_n = _select_from_risk(
        risk_df, budget_gbp=budget_gbp, contact_cost_gbp=contact_cost_gbp, weights=w_value
    )
    _record(
        "S5_weights_value",
        "S5: Value-Heavy Weights",
        "priority_weights",
        "Emphasizes Monetary (35%) and AOV (30%) over Inactivity (20%) and Frequency (15%)",
        "evaluated",
        s5_ids,
        s5_elig_n,
    )

    # S6: Inactivity-heavy weights
    w_inact = {"inactivity": 0.65, "aov": 0.15, "monetary": 0.10, "frequency": 0.10}
    _, s6_ids, s6_elig_n = _select_from_risk(
        risk_df, budget_gbp=budget_gbp, contact_cost_gbp=contact_cost_gbp, weights=w_inact
    )
    _record(
        "S6_weights_inactivity",
        "S6: Inactivity-Heavy Weights",
        "priority_weights",
        "Emphasizes Inactivity (65%) over AOV (15%), Monetary (10%), and Frequency (10%)",
        "evaluated",
        s6_ids,
        s6_elig_n,
    )

    # S7: Stricter evidence & inactivity thresholds
    _, s7_ids, s7_elig_n = _select_from_risk(
        risk_df,
        budget_gbp=budget_gbp,
        contact_cost_gbp=contact_cost_gbp,
        min_inactivity_ratio=2.5,
        min_evidence_level="Moderate",
        weights=DEFAULT_WEIGHTS,
    )
    _record(
        "S7_stricter_thresholds",
        "S7: Stricter Eligibility",
        "eligibility",
        "Requires Moderate/Strong evidence and InactivityRatio >= 2.5",
        "evaluated",
        s7_ids,
        s7_elig_n,
    )

    scenario_df = pd.DataFrame(scenario_records)
    evaluated_sids = [r["scenario_id"] for r in scenario_records if r["status"] == "evaluated"]
    n_eval = len(evaluated_sids)

    # Customer-level stability across all customers selected in at least one evaluated scenario
    all_selected_ids = sorted(set().union(*scenario_selections.values())) if scenario_selections else []
    data_sids = [s for s in ("S2_alt_duplicates", "S3_net_spending", "S4_outlier_cap") if s in scenario_selections]
    weight_sids = [s for s in ("S5_weights_value", "S6_weights_inactivity") if s in scenario_selections]

    risk_idx = risk_df.set_index("CustomerID")
    base_rank_map = base_ranked.set_index("CustomerID")["PriorityRank"].to_dict() if not base_ranked.empty else {}
    base_score_map = base_ranked.set_index("CustomerID")["PriorityScore"].to_dict() if not base_ranked.empty else {}

    stab_rows = []
    for cid in all_selected_ids:
        sel_flags = {sid: (cid in scenario_selections[sid]) for sid in evaluated_sids}
        sel_count = sum(sel_flags.values())
        rate = sel_count / n_eval if n_eval > 0 else 0.0
        cat = stability_category(rate)
        in_base = cid in base_ids
        sens_data = any(sel_flags[s] != in_base for s in data_sids)
        sens_weight = any(sel_flags[s] != in_base for s in weight_sids)

        r_row = risk_idx.loc[cid] if cid in risk_idx.index else None
        stab_rows.append(
            {
                "CustomerID": int(cid),
                "RFMSegment": str(r_row["RFMSegment"]) if r_row is not None else "Unknown",
                "Monetary": money(r_row["Monetary"]) if r_row is not None else 0.0,
                "InactivityRatio": round(float(r_row["InactivityRatio"]), 3) if r_row is not None and pd.notna(r_row["InactivityRatio"]) else None,
                "RiskCategory": str(r_row["RiskCategory"]) if r_row is not None else "Unknown",
                "EvidenceLevel": str(r_row["EvidenceLevel"]) if r_row is not None else "Unknown",
                "BaselinePriorityScore": round(float(base_score_map[cid]), 2) if cid in base_score_map else None,
                "BaselinePriorityRank": int(base_rank_map[cid]) if cid in base_rank_map else None,
                "SelectedInBaseline": in_base,
                "ScenariosSelected": sel_count,
                "ScenariosEvaluated": n_eval,
                "SelectionStability": round(rate, 4),
                "selection_stability_pct": round(rate * 100.0, 2),
                "StabilityCategory": cat,
                "SensitiveToDataCleaning": sens_data,
                "SensitiveToPriorityWeights": sens_weight,
            }
        )

    stability_df = pd.DataFrame(stab_rows)
    if not stability_df.empty:
        stability_df = stability_df.sort_values(
            ["SelectionStability", "SelectedInBaseline", "Monetary", "CustomerID"],
            ascending=[False, False, False, True],
        ).reset_index(drop=True)
        stable_targets_df = stability_df.loc[stability_df["StabilityCategory"] == "Stable"].copy()
    else:
        stable_targets_df = stability_df.copy()

    non_base = scenario_df.loc[(scenario_df["status"] == "evaluated") & (scenario_df["scenario_id"] != "S1_baseline")]
    largest_change_row = None
    if not non_base.empty and non_base["jaccard_similarity"].notna().any():
        idx_min = non_base["jaccard_similarity"].idxmin()
        r_min = non_base.loc[idx_min]
        largest_change_row = {
            "scenario_id": r_min["scenario_id"],
            "scenario_label": r_min["scenario_label"],
            "baseline_overlap_pct": float(r_min["baseline_overlap_pct"]),
            "jaccard_similarity": float(r_min["jaccard_similarity"]),
        }

    manual_review_count = int((risk_df["RiskCategory"] == "Insufficient Evidence").sum())
    charts: list[str] = []
    if write_outputs:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        scenario_df.to_csv(OUT_DIR / "stress_scenario_comparison.csv", index=False)
        stability_df.to_csv(OUT_DIR / "customer_selection_stability.csv", index=False)
        stable_targets_df.to_csv(OUT_DIR / "stable_campaign_targets.csv", index=False)
        charts = make_stress_charts(scenario_df, stability_df)

    stab_counts = (
        stability_df["StabilityCategory"].value_counts().to_dict()
        if not stability_df.empty
        else {"Stable": 0, "Moderate Stability": 0, "Unstable": 0}
    )

    summary = {
        "status": "completed",
        "parameters": {
            "analysis_reference_date": str(ref_date.date()),
            "budget_gbp": money(budget_gbp),
            "contact_cost_gbp": money(contact_cost_gbp),
            "stable_threshold": STABLE_THRESHOLD,
            "moderate_threshold": MODERATE_THRESHOLD,
        },
        "scenarios_evaluated": n_eval,
        "scenarios_unavailable": [r["scenario_id"] for r in scenario_records if r["status"] != "evaluated"],
        "baseline_selected_count": len(base_ids),
        "ever_selected_customers": len(stability_df),
        "stability_counts": {
            "Stable": int(stab_counts.get("Stable", 0)),
            "Moderate Stability": int(stab_counts.get("Moderate Stability", 0)),
            "Unstable": int(stab_counts.get("Unstable", 0)),
        },
        "sensitivity_counts": {
            "sensitive_to_data_cleaning": int(stability_df["SensitiveToDataCleaning"].sum()) if not stability_df.empty else 0,
            "sensitive_to_priority_weights": int(stability_df["SensitiveToPriorityWeights"].sum()) if not stability_df.empty else 0,
            "manual_review_insufficient_evidence": manual_review_count,
        },
        "largest_change_scenario": largest_change_row,
        "scenario_comparison": scenario_records,
        "methodology_caveat": (
            "Selection stability measures robustness to tested data-cleaning and weighting "
            "assumptions, not statistical confidence or campaign success probability."
        ),
        "charts": charts,
    }

    if write_outputs:
        _json_dump_strict(OUT_DIR / "stress_test_summary.json", summary)

    return {
        "summary": summary,
        "scenario_comparison": scenario_df,
        "stability": stability_df,
        "stable_targets": stable_targets_df,
    }
