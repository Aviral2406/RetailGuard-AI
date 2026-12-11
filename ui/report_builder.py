"""Dynamic business decision report builder (Markdown and HTML)."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd

from ui.data_loader import get_reference_date, load_json_output
from ui.labels import human_date, humanize_text, label_method, label_scenario


def build_decision_report_markdown(
    applied_cfg: dict[str, Any],
    budget_res: dict[str, Any] | None,
    stress_res: dict[str, Any] | None,
    sim_res: dict[str, Any] | None,
    action_res: dict[str, Any] | None,
) -> str:
    ref_date = human_date(get_reference_date())
    val_sum = load_json_output("validation_metrics.json")

    lines = [
        "# RetailGuard AI — Business Decision Report",
        "",
        f"**Dataset Reference Date:** {ref_date}  ",
        f"**Currency:** GBP (£)",
        "",
        "## 1. Applied Campaign Configuration",
        "",
        f"- **Marketing Budget:** £{applied_cfg['budget_gbp']:,.2f}",
        f"- **Contact Cost per Customer:** £{applied_cfg['contact_cost_gbp']:,.2f}",
        f"- **Fixed Campaign Cost:** £{applied_cfg['fixed_cost_gbp']:,.2f}",
        f"- **Minimum History Confidence:** {applied_cfg['min_evidence_level']}",
        f"- **Minimum Inactivity Ratio:** {applied_cfg['min_inactivity_ratio']:.2f}",
        f"- **Ranking Strategy:** {label_method(applied_cfg['ranking_strategy'])}",
        f"- **Assumed Gross Margin (Hypothetical):** {applied_cfg['gross_margin_rate']*100:.1f}%",
        f"- **Proposed Discount (Hypothetical):** {applied_cfg['discount_rate']*100:.1f}%",
        f"- **Assumed Incremental Conversion (Hypothetical):** {applied_cfg['expected_conversion_rate']*100:.1f}%",
        "",
    ]

    if budget_res:
        pop = budget_res["summary"]["population"]
        port = budget_res["summary"]["selected_portfolio_historical_stats"]
        lines.extend(
            [
                "## 2. Budget-Constrained Customer Targeting",
                "",
                f"- **Eligible At Risk / Critical Candidates:** {pop['eligible_candidates']:,}",
                f"- **Manual Review (Insufficient / Low Evidence):** {pop['manual_review_insufficient_or_low_evidence']:,}",
                f"- **Selected Campaign Targets:** {pop['selected_customers']:,}",
                f"- **Total Contact Expenditure:** £{pop['total_contact_cost_gbp']:,.2f}",
                f"- **Remaining Budget:** £{pop['remaining_budget_gbp']:,.2f}",
                f"- **Historical Spend of Selected Portfolio:** £{port['total_historical_monetary_gbp']:,.2f} (past spend, not guaranteed uplift)",
                "",
            ]
        )

    if stress_res:
        ss = stress_res["summary"]
        sc = ss["stability_counts"]
        lc = ss.get("largest_change_scenario")
        lines.extend(
            [
                "## 3. Decision Stress Testing",
                "",
                f"- **Scenarios Evaluated:** {ss['scenarios_evaluated']} (Unavailable: {len(ss['scenarios_unavailable'])})",
                f"- **Stable Targets (>=80%):** {sc.get('Stable', 0):,}",
                f"- **Moderate Stability (50–79%):** {sc.get('Moderate Stability', 0):,}",
                f"- **Unstable Targets (<50%):** {sc.get('Unstable', 0):,}",
            ]
        )
        if lc:
            lines.append(
                f"- **Largest Shift Scenario:** {label_scenario(lc['scenario_label'])} "
                f"(Overlap with standard plan: {lc['baseline_overlap_pct']:.2f}%, Selection similarity: {lc['jaccard_similarity']:.4f})"
            )
        lines.append("")

    if val_sum:
        lines.extend(
            [
                "## 4. Historical Validation Evidence",
                "",
                f"- {val_sum.get('headline', 'Historical replay available.')}",
                "- *Note: Non-return in a finite validation window is not permanent churn.*",
                "",
            ]
        )

    if sim_res:
        exp = sim_res["summary"]["expected_scenario"]
        be = exp.get("break_even_conversion_rate")
        be_str = f"{be*100:.2f}%" if be is not None else "Infeasible"
        lines.extend(
            [
                "## 5. Hypothetical Financial Feasibility",
                "",
                f"- **Financial Safety Status:** {exp['financial_safety_status']}",
                f"- **Expected Incremental Buyers:** {exp['expected_incremental_buyers']:.2f}",
                f"- **Estimated Incremental Sales:** £{exp['incremental_sales_gbp']:,.2f}",
                f"- **Estimated Product Cost:** £{exp['estimated_product_cost_gbp']:,.2f}",
                f"- **Contact Spend:** £{exp['contact_spend_gbp']:,.2f}",
                f"- **Estimated Campaign Contribution (Hypothetical):** £{exp['estimated_contribution_gbp']:,.2f}",
                f"- **Break-Even Conversion Rate:** {be_str}",
                f"- **Explanation:** {exp['status_explanation']}",
                "",
            ]
        )

    if action_res and not action_res["actions"].empty:
        lines.extend(["## 6. Recommended Next Steps (Action Engine)", ""])
        for _, row in action_res["actions"].head(12).iterrows():
            target = (
                f"Customer {int(row['CustomerID'])}"
                if pd.notna(row["CustomerID"])
                else (f"SKU {row['StockCode']}" if pd.notna(row["StockCode"]) else "Portfolio")
            )
            lines.append(
                f"- **[{row['ActionID']}] {row['ActionStatus']}** ({target}): "
                f"{humanize_text(str(row['TriggeringCondition']))} — {humanize_text(str(row['RecommendedAction']))}"
            )
        lines.append("")

    lines.extend(
        [
            "## 7. Limitations & Disclaimers",
            "",
            "- Risk scores and priority scores are configurable heuristics, not calibrated churn probabilities.",
            "- Online Retail II lacks product costs, gross margins, and marketing campaign-response history.",
            "- All financial simulation figures are hypothetical estimates, not verified profit.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_decision_report_html(md_text: str) -> str:
    """Wrap decision report in clean editorial HTML for browser print/export."""
    escaped = html.escape(md_text).replace("\n", "<br>\n")
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>RetailGuard AI — Business Decision Report</title>"
        "<style>body{font-family:'IBM Plex Sans',Segoe UI,sans-serif;background:#F5F4EF;color:#181818;"
        "max-width:900px;margin:40px auto;padding:32px;background:#FFFFFF;border-top:3px solid #2447D5;line-height:1.55;}"
        "pre{white-space:pre-wrap;font-family:inherit;}</style></head>"
        f"<body><pre>{escaped}</pre></body></html>"
    )
