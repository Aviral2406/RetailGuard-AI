"""Phase 2, Feature 4: Next Best Action Engine.

Converts analytics, customer risk, historical validation, decision stress
testing, campaign economics, and optional Phase 3 intelligence into transparent,
rule-based business recommendations.

Uses deterministic Python rules only (no external LLMs or generative AI APIs).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from budget_optimizer import _json_dump_strict
from retail_analysis import OUT_DIR, money


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def generate_recommended_actions(
    risk_df: pd.DataFrame | None = None,
    validation_summary: dict[str, Any] | None = None,
    budget_candidates: pd.DataFrame | None = None,
    stability_df: pd.DataFrame | None = None,
    simulation_summary: dict[str, Any] | None = None,
    leakage_summary: dict[str, Any] | None = None,
    product_cancellations: pd.DataFrame | None = None,
    deteriorating_customers: pd.DataFrame | None = None,
    product_bundles: pd.DataFrame | None = None,
    forecast_summary: dict[str, Any] | None = None,
    max_per_customer_rule: int = 25,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Generate traceable, rule-based business actions from available modules."""
    if risk_df is None:
        risk_df = _read_csv_if_exists(OUT_DIR / "customer_risk.csv")
    if validation_summary is None:
        validation_summary = _read_json_if_exists(OUT_DIR / "validation_metrics.json")
    if budget_candidates is None:
        budget_candidates = _read_csv_if_exists(OUT_DIR / "budget_candidates.csv")
    if stability_df is None:
        stability_df = _read_csv_if_exists(OUT_DIR / "customer_selection_stability.csv")
    if simulation_summary is None:
        simulation_summary = _read_json_if_exists(OUT_DIR / "campaign_simulation.json")
    if leakage_summary is None:
        leakage_summary = _read_json_if_exists(OUT_DIR / "revenue_leakage_summary.json")
    if product_cancellations is None:
        product_cancellations = _read_csv_if_exists(OUT_DIR / "product_cancellation_analysis.csv")
    if deteriorating_customers is None:
        deteriorating_customers = _read_csv_if_exists(OUT_DIR / "deteriorating_customers.csv")
    if product_bundles is None:
        product_bundles = _read_csv_if_exists(OUT_DIR / "product_bundles.csv")
    if forecast_summary is None:
        forecast_summary = _read_json_if_exists(OUT_DIR / "forecast_summary.json") or _read_json_if_exists(
            OUT_DIR / "forecast_optional.json"
        )

    ref_date = "unknown"
    if risk_df is not None and not risk_df.empty and "AnalysisReferenceDate" in risk_df.columns:
        ref_date = str(pd.Timestamp(risk_df["AnalysisReferenceDate"].iloc[0]).date())

    actions: list[dict[str, Any]] = []
    counter = 1

    def _add(
        action_type: str,
        status: str,
        priority: str,
        trigger: str,
        evidence: str,
        recommendation: str,
        reliability: str,
        source_module: str,
        customer_id: int | None = None,
        stock_code: str | None = None,
        financial_impact: str = "Not estimated (descriptive only)",
        assumptions: str = "None",
        limitations: str = "Descriptive evidence only; does not establish causality.",
    ) -> None:
        nonlocal counter
        actions.append(
            {
                "ActionID": f"ACT-{counter:04d}",
                "ActionType": action_type,
                "ActionStatus": status,
                "CustomerID": int(customer_id) if customer_id is not None and pd.notna(customer_id) else None,
                "StockCode": str(stock_code) if stock_code is not None and pd.notna(stock_code) else None,
                "Priority": priority,
                "TriggeringCondition": trigger,
                "SupportingEvidence": evidence,
                "RecommendedAction": recommendation,
                "ReliabilityStatus": reliability,
                "EstimatedFinancialImpact": financial_impact,
                "Assumptions": assumptions,
                "Limitations": limitations,
                "DataReferenceDate": ref_date,
                "SourceModule": source_module,
            }
        )
        counter += 1

    # Rule 10: Historical replay reliability check (systemic guidance)
    if validation_summary:
        delta_pp = validation_summary.get("personalized_minus_recency_precision_pp_at_kmax")
        headline = validation_summary.get("headline", "")
        if delta_pp is not None and float(delta_pp) < 0:
            _add(
                action_type="Model Reliability Advisory",
                status="Monitor",
                priority="High",
                trigger=f"Personalized inactivity Precision@K underperformed recency by {abs(float(delta_pp)):.2f} pp",
                evidence=headline,
                recommendation=(
                    "Display this validation limitation to decision-makers and consider using "
                    "traditional recency (`ranking_strategy='recency'`) as the primary inactivity ranker."
                ),
                reliability="Validated on historical replay (Recency stronger)",
                source_module="historical_replay",
                limitations="Offline non-return in a finite 3-month window is not permanent churn.",
            )

    # Rule 5: Campaign financial safety check
    if simulation_summary and "expected_scenario" in simulation_summary:
        exp = simulation_summary["expected_scenario"]
        f_status = exp.get("financial_safety_status", "")
        contrib = exp.get("estimated_contribution_gbp", 0.0)
        be_conv = exp.get("break_even_conversion_rate")
        if f_status in ("Negative contribution under assumptions", "Break-even infeasible"):
            action_status = "Reject proposed scenario" if f_status == "Break-even infeasible" else "Revise proposed campaign"
            be_str = f"{be_conv*100:.2f}%" if be_conv is not None else "infeasible (>100% or <=0 margin)"
            _add(
                action_type="Campaign Financial Gate",
                status=action_status,
                priority="High",
                trigger=f"Discount simulator status: {f_status} (Estimated contribution: £{contrib:,.2f})",
                evidence=(
                    f"Targeted={exp.get('targeted_customers')}, AOV=£{exp.get('avg_order_value_gbp'):,.2f}, "
                    f"Margin={exp.get('gross_margin_rate', 0)*100:.1f}%, Discount={exp.get('discount_rate', 0)*100:.1f}%, "
                    f"Assumed Conv={exp.get('incremental_conversion_rate', 0)*100:.1f}%, Break-even Conv={be_str}"
                ),
                recommendation=(
                    "Reduce proposed discount, target higher-AOV customers, lower contact cost, "
                    "or reject this campaign scenario before spending marketing budget."
                ),
                reliability="Hypothetical simulation under user assumptions",
                source_module="discount_simulator",
                financial_impact=f"Estimated contribution: £{contrib:,.2f} (hypothetical)",
                assumptions="User-supplied gross margin, discount rate, and incremental conversion rate.",
                limitations="Dataset lacks true product costs and campaign-response history.",
            )

    # Rule 3 & 4: High priority + Stable vs Unstable selection
    if stability_df is not None and not stability_df.empty:
        stable_top = stability_df.loc[
            (stability_df["StabilityCategory"] == "Stable") & (stability_df["SelectedInBaseline"])
        ].head(max_per_customer_rule)
        for _, row in stable_top.iterrows():
            _add(
                action_type="High-Priority Stable Target",
                status="Recommend for review",
                priority="High",
                trigger=(
                    f"Selected in baseline & {row['selection_stability_pct']:.1f}% of stress scenarios "
                    f"({int(row['ScenariosSelected'])}/{int(row['ScenariosEvaluated'])})"
                ),
                evidence=(
                    f"Monetary=£{row['Monetary']:,.2f}, InactivityRatio={row['InactivityRatio']}, "
                    f"Risk={row['RiskCategory']}, Evidence={row['EvidenceLevel']}"
                ),
                recommendation="Prioritize for retention outreach review; selection is robust across tested assumptions.",
                reliability=f"Stable ({row['selection_stability_pct']:.0f}% scenario agreement)",
                source_module="decision_stress",
                customer_id=int(row["CustomerID"]),
                limitations="Robustness to assumptions is not a guarantee of campaign response.",
            )

        unstable_top = stability_df.loc[
            (stability_df["StabilityCategory"] == "Unstable") & (stability_df["SelectedInBaseline"])
        ].head(max_per_customer_rule)
        for _, row in unstable_top.iterrows():
            sens_reasons = []
            if row.get("SensitiveToDataCleaning"):
                sens_reasons.append("data-cleaning policy")
            if row.get("SensitiveToPriorityWeights"):
                sens_reasons.append("priority weights")
            sens_txt = " & ".join(sens_reasons) if sens_reasons else "threshold assumptions"
            _add(
                action_type="Assumption-Sensitive Target",
                status="Manual review required",
                priority="Medium",
                trigger=f"Selected in baseline but Unstable ({row['selection_stability_pct']:.1f}% across scenarios)",
                evidence=(
                    f"Sensitive to {sens_txt}; Monetary=£{row['Monetary']:,.2f}, "
                    f"InactivityRatio={row['InactivityRatio']}, Risk={row['RiskCategory']}"
                ),
                recommendation="Require manual analyst review before allocating retention spend.",
                reliability=f"Unstable ({row['selection_stability_pct']:.0f}% scenario agreement)",
                source_module="decision_stress",
                customer_id=int(row["CustomerID"]),
                limitations="Selection flips when reasonable cleaning or weighting assumptions change.",
            )

    # Rule 1 & 2: Risk-based rules (High-value Critical & Insufficient Evidence)
    if risk_df is not None and not risk_df.empty:
        hv_crit = risk_df.loc[
            (risk_df["RiskCategory"] == "Critical")
            & (risk_df["EvidenceLevel"].isin(["Strong", "Moderate"]))
            & (risk_df["Monetary"] > 0)
        ].sort_values(["Monetary", "InactivityRatio"], ascending=False).head(max_per_customer_rule)
        already_cid = {a["CustomerID"] for a in actions if a["CustomerID"] is not None}
        for _, row in hv_crit.iterrows():
            cid = int(row["CustomerID"])
            if cid in already_cid:
                continue
            _add(
                action_type="High-Value Critical Retention Review",
                status="Recommend for review",
                priority="High",
                trigger=f"Critical risk (ratio={row['InactivityRatio']:.2f}) with {row['EvidenceLevel']} evidence",
                evidence=f"Historical Monetary=£{row['Monetary']:,.2f}, Frequency={int(row['Frequency'])}, Recency={int(row['Recency'])}d",
                recommendation="Review customer account for personalized retention outreach.",
                reliability=f"{row['EvidenceLevel']} purchase-cycle evidence",
                source_module="customer_risk",
                customer_id=cid,
                limitations="Heuristic inactivity ratio, not a calibrated churn probability.",
            )

        insuff = risk_df.loc[risk_df["RiskCategory"] == "Insufficient Evidence"].sort_values(
            ["Monetary", "CustomerID"], ascending=[False, True]
        ).head(max_per_customer_rule)
        for _, row in insuff.iterrows():
            _add(
                action_type="Early-Lifecycle / Insufficient History",
                status="Monitor",
                priority="Low",
                trigger=f"Insufficient Evidence ({int(row['DistinctPurchaseDates'])} distinct purchase dates < 3)",
                evidence=f"Historical Monetary=£{row['Monetary']:,.2f}, Frequency={int(row['Frequency'])}, Recency={int(row['Recency'])}d",
                recommendation="Monitor or include in low-cost second-purchase onboarding rather than retention discount spend.",
                reliability="Insufficient personalized cycle evidence",
                source_module="customer_risk",
                customer_id=int(row["CustomerID"]),
                limitations="Cannot distinguish genuine churn from naturally infrequent or one-time buying.",
            )

    # Rule 6: Customer migration deterioration (Phase 3 optional)
    if deteriorating_customers is not None and not deteriorating_customers.empty:
        for _, row in deteriorating_customers.head(max_per_customer_rule).iterrows():
            _add(
                action_type="Segment Deterioration Alert",
                status="Recommend for review",
                priority="High",
                trigger=f"Migrated from {row.get('EarlierSegment')} to {row.get('LaterSegment')}",
                evidence=(
                    f"Earlier Monetary=£{row.get('EarlierMonetary', 0):,.2f} -> Later Monetary=£{row.get('LaterMonetary', 0):,.2f}; "
                    f"Risk changed from {row.get('EarlierRiskCategory')} to {row.get('LaterRiskCategory')}"
                ),
                recommendation="Review for early engagement intervention before full inactivity.",
                reliability="Comparable snapshot migration (no future leakage)",
                source_module="customer_migration",
                customer_id=int(row["CustomerID"]),
            )

    # Rule 7: High cancellation / negative adjustment products (Phase 3 optional)
    if product_cancellations is not None and not product_cancellations.empty:
        high_canc = product_cancellations.head(10)
        for _, row in high_canc.iterrows():
            _add(
                action_type="Product Cancellation / Adjustment Investigation",
                status="Manual review required",
                priority="Medium",
                trigger=f"High recorded negative adjustment value (£{abs(float(row.get('negative_adjustment_value', 0))):,.2f})",
                evidence=(
                    f"StockCode={row.get('StockCode')} ({str(row.get('Description', ''))[:40]}), "
                    f"Gross=£{row.get('gross_positive_sales', 0):,.2f}, "
                    f"CancellationRate={row.get('cancellation_rate_pct', 0):.2f}%"
                ),
                recommendation="Investigate fulfilment, stock quality, or invoice-adjustment processes for this SKU.",
                reliability="Observed transaction records",
                source_module="revenue_leakage",
                stock_code=str(row.get("StockCode")),
                limitations="Recorded negative adjustments do not prove product defect or return cause.",
            )

    # Rule 8: Strong product associations (Phase 3 optional)
    if product_bundles is not None and not product_bundles.empty:
        for _, row in product_bundles.head(10).iterrows():
            _add(
                action_type="Product Bundle Test Candidate",
                status="Recommend for review",
                priority="Low",
                trigger=f"Lift={float(row.get('Lift', 0)):.2f}, Confidence={float(row.get('Confidence', 0))*100:.1f}%",
                evidence=(
                    f"{row.get('AntecedentStockCode')} -> {row.get('ConsequentStockCode')} "
                    f"(co-occurred in {int(row.get('CooccurrenceCount', 0))} invoices)"
                ),
                recommendation="Test cross-sell or product bundle promotion; do not assume bundling guarantees incremental sales.",
                reliability="Invoice-level co-occurrence association",
                source_module="market_basket",
                stock_code=str(row.get("AntecedentStockCode")),
                limitations="Association does not prove causal bundle uplift.",
            )

    # Rule 9: Forecast trend check (Phase 3 optional)
    if forecast_summary:
        trend_dir = forecast_summary.get("forecast_direction") or forecast_summary.get("trend_note")
        winner = forecast_summary.get("winner_on_mae")
        if trend_dir == "declining" or (winner is not None):
            _add(
                action_type="Revenue Forecast Trend Review",
                status="Monitor",
                priority="Medium",
                trigger=f"Validated weekly forecast available (MAE winner: {winner})",
                evidence=str(forecast_summary.get("summary_note") or forecast_summary.get("model", "")),
                recommendation="Review weekly revenue trajectory alongside seasonal baseline before committing quarterly budgets.",
                reliability="Chronological holdout evaluation",
                source_module="revenue_forecast",
                limitations="Historical weekly net value forecast only; excludes external macro factors.",
            )

    actions_df = pd.DataFrame(actions)
    status_counts = actions_df["ActionStatus"].value_counts().to_dict() if not actions_df.empty else {}
    module_counts = actions_df["SourceModule"].value_counts().to_dict() if not actions_df.empty else {}

    summary = {
        "status": "completed",
        "data_reference_date": ref_date,
        "total_recommendations": int(len(actions_df)),
        "counts_by_status": {str(k): int(v) for k, v in status_counts.items()},
        "counts_by_source_module": {str(k): int(v) for k, v in module_counts.items()},
        "available_inputs": {
            "customer_risk": risk_df is not None,
            "historical_replay": validation_summary is not None,
            "budget_optimizer": budget_candidates is not None,
            "decision_stress": stability_df is not None,
            "discount_simulator": simulation_summary is not None,
            "revenue_leakage": leakage_summary is not None,
            "customer_migration": deteriorating_customers is not None,
            "market_basket": product_bundles is not None,
            "revenue_forecast": forecast_summary is not None,
        },
    }

    if write_outputs:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        actions_df.to_csv(OUT_DIR / "recommended_actions.csv", index=False)
        _json_dump_strict(OUT_DIR / "action_summary.json", summary)
        _write_business_insights_md(
            OUT_DIR / "business_insights.md",
            summary,
            actions_df,
            validation_summary,
            simulation_summary,
        )

    return {"summary": summary, "actions": actions_df}


def _write_business_insights_md(
    path: Path,
    summary: dict[str, Any],
    actions_df: pd.DataFrame,
    validation_summary: dict[str, Any] | None,
    simulation_summary: dict[str, Any] | None,
) -> None:
    lines = [
        "# RetailGuard AI — Business Insights & Recommended Actions",
        "",
        f"**Data Reference Date:** {summary['data_reference_date']}  ",
        f"**Total Traceable Recommendations:** {summary['total_recommendations']}",
        "",
        "## Action Status Breakdown",
        "",
    ]
    for k, v in summary["counts_by_status"].items():
        lines.append(f"- **{k}**: {v}")
    lines.append("")
    if validation_summary:
        lines.extend(
            [
                "## Model & Risk Validation Context",
                "",
                f"- {validation_summary.get('headline', 'Validation available.')}",
                "",
            ]
        )
    if simulation_summary and "expected_scenario" in simulation_summary:
        exp = simulation_summary["expected_scenario"]
        lines.extend(
            [
                "## Hypothetical Campaign Financial Check",
                "",
                f"- **Status:** {exp.get('financial_safety_status')}",
                f"- **Explanation:** {exp.get('status_explanation')}",
                "- *Note: All financial figures depend on user-supplied margin, discount, and conversion assumptions.*",
                "",
            ]
        )
    lines.extend(["## Top Priority Actions (Sample)", ""])
    if not actions_df.empty:
        for _, row in actions_df.head(15).iterrows():
            target = f"Customer {int(row['CustomerID'])}" if pd.notna(row["CustomerID"]) else (
                f"StockCode {row['StockCode']}" if pd.notna(row["StockCode"]) else "Portfolio"
            )
            lines.append(
                f"- **[{row['ActionID']}] {row['ActionType']}** ({row['ActionStatus']} | {target}): "
                f"{row['TriggeringCondition']} — *{row['RecommendedAction']}*"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
