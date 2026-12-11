"""Centralized human-readable display labels and formatting utilities.

Converts internal Python/backend identifiers, column names, scenario IDs,
and ISO dates into clear business language for the UI without altering any
underlying backend calculations or schemas.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

METHOD_LABELS: dict[str, str] = {
    "traditional_recency": "Traditional Recency (Days Since Last Order)",
    "personalized_inactivity": "Personalized Purchase-Cycle Ratio",
    "random": "Random Selection (Baseline)",
    "baseline_year_ago": "Previous Year's Sales Pattern",
    "holt_winters": "Seasonal Trend Forecast",
    "priority_score": "Combined Priority Score (Balanced)",
    "recency": "Traditional Recency (Days Since Last Order)",
    "inactivity": "Personalized Inactivity Ratio",
    "monetary": "Historical Spend (£)",
}

SCENARIO_LABELS: dict[str, str] = {
    "S1_baseline": "Standard Baseline Plan",
    "S2_alt_duplicates": "Retain Duplicate Rows",
    "S3_net_spending": "Net Spending After Cancellations",
    "S4_outlier_cap": "Cap Extreme Order Values",
    "S5_weights_value": "Emphasize High-Spending Customers",
    "S6_weights_inactivity": "Emphasize Overdue Customers",
    "S7_stricter_thresholds": "Stricter Customer Eligibility",
    "S1: Baseline Policy": "Standard Baseline Plan",
    "S2: Keep Exact Duplicates": "Retain Duplicate Rows",
    "S3: Net Signed Spending": "Net Spending After Cancellations",
    "S4: Line Outlier Cap (99.9%)": "Cap Extreme Order Values (99.9%)",
    "S5: Value-Heavy Weights": "Emphasize High-Spending Customers",
    "S6: Inactivity-Heavy Weights": "Emphasize Overdue Customers",
    "S7: Stricter Eligibility": "Stricter Customer Eligibility",
}

DISPLAY_COLUMN_MAP: dict[str, str] = {
    "CustomerID": "Customer ID",
    "RFMSegment": "Customer Segment",
    "Monetary": "Historical Spend (£)",
    "Frequency": "Total Orders",
    "AverageOrderValue": "Average Order Value (£)",
    "Recency": "Days Since Last Purchase",
    "MedianPurchaseInterval": "Typical Purchase Gap (Days)",
    "InactivityRatio": "Inactivity Ratio",
    "RiskScore": "Inactivity Risk Score (0–100)",
    "RiskCategory": "Risk Status",
    "EvidenceLevel": "History Confidence",
    "PriorityScore": "Priority Score (0–100)",
    "PriorityRank": "Priority Rank",
    "SelectionReason": "Selection Reason",
    "method": "Ranking Method",
    "precision_at_k": "Precision@K",
    "recall_at_k": "Recall@K",
    "lift_at_k": "Lift vs Random",
    "true_non_return": "Correctly Flagged Non-Returning",
    "false_alarm_returned": "Returned Anyway (False Alarm)",
    "scenario_label": "Stress Scenario",
    "status": "Evaluation Status",
    "eligible_customers": "Eligible Customers",
    "selected_customers": "Selected Customers",
    "baseline_overlap_pct": "Overlap with Standard Plan (%)",
    "jaccard_similarity": "Selection Similarity (0–1)",
    "scenario_name": "Scenario",
    "incremental_conversion_rate": "Assumed Conversion Rate",
    "expected_incremental_buyers": "Expected Incremental Buyers",
    "incremental_sales_gbp": "Estimated Incremental Sales (£)",
    "estimated_contribution_gbp": "Estimated Contribution (£)",
    "financial_safety_status": "Financial Safety Status",
    "ActionID": "Action ID",
    "ActionType": "Recommendation Type",
    "ActionStatus": "Recommended Status",
    "Priority": "Priority",
    "TriggeringCondition": "Why It Triggered",
    "RecommendedAction": "Suggested Next Step",
    "EarlierSegment": "Earlier Segment",
    "LaterSegment": "Later Segment",
    "MigrationDirection": "Movement",
    "EarlierMonetary": "Earlier Spend (£)",
    "LaterMonetary": "Later Spend (£)",
    "MonetaryDelta": "Spend Change (£)",
    "EarlierInactivityRatio": "Earlier Inactivity Ratio",
    "LaterInactivityRatio": "Later Inactivity Ratio",
    "StockCode": "Product Code",
    "Description": "Product Name",
    "AntecedentStockCode": "Primary Product Code",
    "AntecedentDescription": "Primary Product",
    "ConsequentStockCode": "Paired Product Code",
    "ConsequentDescription": "Paired Product",
    "CooccurrenceCount": "Orders Together",
    "Support": "Support (Share of Orders)",
    "Confidence": "Confidence (Co-Purchase Rate)",
    "Lift": "Lift (Association Strength)",
    "gross_positive_sales": "Gross Positive Sales (£)",
    "net_transaction_value": "Net Transaction Value (£)",
    "quantity": "Units Sold",
    "unique_invoices": "Unique Orders",
    "GrossA": "Year 1 Sales (£)",
    "GrossB": "Year 2 Sales (£)",
    "DeltaGross": "YoY Sales Change (£)",
    "DeltaGrossPct": "YoY Sales Change (%)",
    "OrdersA": "Year 1 Orders",
    "OrdersB": "Year 2 Orders",
    "DeltaOrders": "YoY Order Change",
    "Cluster": "Cluster Group",
    "customers": "Customers",
    "recency_mean": "Avg Days Since Purchase",
    "frequency_mean": "Avg Orders",
    "monetary_mean": "Avg Spend (£)",
    "monetary_sum": "Total Segment Spend (£)",
    "revenue_share_pct": "Share of Total Spend (%)",
    "segment": "Customer Segment",
}

REPORT_FILE_LABELS: dict[str, str] = {
    "business_metrics.json": "Executive Business Summary (JSON)",
    "data_quality.json": "Data Quality & Audit Report (JSON)",
    "run_status.json": "Pipeline Execution Status (JSON)",
    "customer_rfm.csv": "Customer RFM Segments (CSV)",
    "cluster_profiles.csv": "Customer Segment Profiles (CSV)",
    "customer_risk.csv": "Customer Inactivity Risk Table (CSV)",
    "risk_summary.json": "Customer Risk Summary (JSON)",
    "overdue_high_value_customers.csv": "Overdue High-Value Customers (CSV)",
    "validation_metrics.json": "Historical Validation Summary (JSON)",
    "baseline_comparison.csv": "Ranking Method Comparison (CSV)",
    "historical_replay.csv": "Historical Replay Customer Outcomes (CSV)",
    "budget_candidates.csv": "Eligible Campaign Candidates (CSV)",
    "campaign_targets.csv": "Campaign Target List (CSV)",
    "budget_summary.json": "Budget Optimization Summary (JSON)",
    "stress_scenario_comparison.csv": "Stress-Test Scenario Comparison (CSV)",
    "customer_selection_stability.csv": "Customer Selection Stability (CSV)",
    "stress_test_summary.json": "Stress-Test Summary (JSON)",
    "campaign_simulation.json": "Financial Simulation Summary (JSON)",
    "campaign_scenarios.csv": "Conservative / Expected / Optimistic Scenarios (CSV)",
    "discount_sensitivity.csv": "Discount & Conversion Sensitivity Grid (CSV)",
    "recommended_actions.csv": "Recommended Business Actions (CSV)",
    "action_summary.json": "Action Engine Summary (JSON)",
    "customer_migration.csv": "Customer Segment Migration (CSV)",
    "migration_summary.json": "Customer Migration Summary (JSON)",
    "product_analysis.csv": "Product Performance Summary (CSV)",
    "declining_products.csv": "Declining Products Year-over-Year (CSV)",
    "association_rules.csv": "Product Bundle Association Rules (CSV)",
    "revenue_leakage_summary.json": "Revenue Reconciliation & Leakage Summary (JSON)",
    "forecast_summary.json": "Weekly Forecast Summary (JSON)",
    "forecast_results.csv": "Weekly Forecast vs Actuals (CSV)",
}


def label_method(key: str | None) -> str:
    if not key:
        return "Unavailable"
    return METHOD_LABELS.get(str(key), str(key).replace("_", " ").title())


def label_scenario(key: str | None) -> str:
    if not key:
        return "Unavailable"
    return SCENARIO_LABELS.get(str(key), str(key))


def human_date(val: Any) -> str:
    """Format a date-like value as '16 August 2011'."""
    if val is None or str(val).strip() in ("", "Unavailable", "None", "nan"):
        return "Unavailable"
    try:
        ts = pd.Timestamp(str(val))
        return f"{ts.day} {ts.strftime('%B %Y')}"
    except Exception:
        return str(val)


def human_date_range(start_val: Any, end_val: Any) -> str:
    """Format a date range as '16 August – 29 November 2011' or cross-year."""
    try:
        s = pd.Timestamp(str(start_val))
        e = pd.Timestamp(str(end_val))
        if s.year == e.year:
            if s.month == e.month:
                return f"{s.day}–{e.day} {e.strftime('%B %Y')}"
            return f"{s.day} {s.strftime('%B')} – {e.day} {e.strftime('%B %Y')}"
        return f"{s.day} {s.strftime('%B %Y')} – {e.day} {e.strftime('%B %Y')}"
    except Exception:
        return f"{start_val} – {end_val}"


def humanize_text(text: str) -> str:
    """Replace common internal identifiers in backend summary strings with business labels."""
    if not text:
        return ""
    replacements = {
        "baseline_year_ago": "Previous Year's Sales Pattern",
        "holt_winters": "Seasonal Trend Forecast",
        "(`ranking_strategy='recency'`)": "(Traditional Recency)",
        "ranking_strategy='recency'": "Traditional Recency",
        "S7_stricter_thresholds": "Stricter Customer Eligibility",
        "S7: Stricter Eligibility": "Stricter Customer Eligibility",
        "DidNotReturn": "Non-Returning",
        "PositivePurchaseFlag": "valid positive purchase",
        "NegativeAdjustmentFlag": "negative adjustment",
        "CustomerID": "Customer ID",
        "StockCode": "Product Code",
    }
    out = str(text)
    for k, v in replacements.items():
        out = out.replace(k, v)
    return out


def format_display_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with human-readable column names and mapped method/scenario values."""
    out = df.copy()
    if "method" in out.columns:
        out["method"] = out["method"].map(label_method)
    if "scenario_label" in out.columns:
        out["scenario_label"] = out["scenario_label"].map(label_scenario)
    if "status" in out.columns:
        out["status"] = out["status"].replace({"evaluated": "Evaluated", "unavailable": "Unavailable"})
    if "incremental_conversion_rate" in out.columns:
        out["incremental_conversion_rate"] = out["incremental_conversion_rate"].map(
            lambda x: f"{float(x)*100:.1f}%" if pd.notna(x) else "—"
        )
    if "Support" in out.columns:
        out["Support"] = out["Support"].map(lambda x: f"{float(x)*100:.2f}%" if pd.notna(x) else "—")
    if "Confidence" in out.columns:
        out["Confidence"] = out["Confidence"].map(lambda x: f"{float(x)*100:.1f}%" if pd.notna(x) else "—")
    return out.rename(columns={c: DISPLAY_COLUMN_MAP[c] for c in out.columns if c in DISPLAY_COLUMN_MAP})
