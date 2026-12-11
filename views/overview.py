"""01 / Executive Overview — Editorial Analytical Report."""

from __future__ import annotations

import streamlit as st

from ui.charts import chart_monthly_revenue, chart_risk_distribution
from ui.components import (
    metric_block,
    missing_output_notice,
    page_header,
    section_header,
    semantic_class_for_status,
)
from ui.data_loader import get_reference_date, load_csv_output, load_json_output
from ui.labels import human_date, human_date_range, humanize_text, label_scenario


def render() -> None:
    theme_mode = st.session_state.get("theme", "light")
    ref_date = human_date(get_reference_date())
    page_header(
        "01 / EXECUTIVE OVERVIEW",
        "The retail picture.",
        f"Data as of {ref_date}. All figures in GBP (£); transaction value reflects sales volume, not profit.",
    )

    bm = load_json_output("business_metrics.json")
    risk_sum = load_json_output("risk_summary.json")
    monthly = load_csv_output("monthly_revenue.csv")
    val_sum = load_json_output("validation_metrics.json")

    if bm is None:
        missing_output_notice("business_metrics.json")
        return

    # Key Metrics Strip
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_block("Gross Positive Sales", f"£{bm['gross_positive_sales_value']:,.0f}", "Positive qty & price, non-C", hero=True)
    with c2:
        metric_block("Net Transaction Value", f"£{bm['net_transaction_value']:,.0f}", "Signed valid records", hero=True)
    with c3:
        metric_block("Identified Customers", f"{bm['total_identified_customers']:,}", f"{bm.get('repeat_customer_rate_pct', 0):.1f}% repeat (2+ invoices)", hero=True)
    with c4:
        metric_block("Unique Purchase Orders", f"{bm['total_valid_orders']:,}", f"Mean AOV £{bm['average_order_value']:,.2f}", hero=True)

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    # Revenue Story (8 / 4 asymmetric)
    section_header("02 / REVENUE STORY", "Monthly trajectory and comparable year-over-year performance")
    col_chart, col_note = st.columns([8, 4], gap="large")
    with col_chart:
        if monthly is not None and not monthly.empty:
            st.plotly_chart(chart_monthly_revenue(monthly, theme_mode), use_container_width=True, key="ov_monthly")
        else:
            missing_output_notice("monthly_revenue.csv")
    with col_note:
        yoy = bm.get("year_over_year", {})
        if yoy:
            p_a = human_date_range("2009-12-01", "2010-11-30")
            p_b = human_date_range("2010-12-01", "2011-11-30")
            metric_block(
                "Comparable 12-Month Net Sales Growth",
                f"+{yoy['net_change_pct']:.2f}%" if yoy["net_change_pct"] >= 0 else f"{yoy['net_change_pct']:.2f}%",
                f"{p_a} (£{yoy['net_a']/1e6:.2f}M) → {p_b} (£{yoy['net_b']/1e6:.2f}M)",
            )
            st.markdown(f'<p class="rg-body">{humanize_text(yoy.get("note", ""))}</p>', unsafe_allow_html=True)
        for obs in bm.get("observations", [])[:3]:
            st.markdown(f'<div class="rg-note-row rg-body">{humanize_text(obs)}</div>', unsafe_allow_html=True)

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    # Customer Health
    section_header("03 / CUSTOMER HEALTH", "Personalized purchase-cycle risk distribution")
    if risk_sum:
        counts = risk_sum.get("counts", {})
        h_l, h_r = st.columns([8, 4], gap="large")
        with h_l:
            st.plotly_chart(chart_risk_distribution(counts, theme_mode), use_container_width=True, key="ov_risk")
        with h_r:
            metric_block(
                "Personalized Scoring Coverage",
                f"{risk_sum.get('personalized_scoring_coverage_pct', 0):.1f}%",
                f"{risk_sum.get('customers_personalized', 0):,} of {risk_sum.get('customers_total', 0):,} customers (>=3 dates)",
            )
            st.markdown(
                '<p class="rg-body">Inactivity risk scores highlight customers who are overdue relative to their own '
                "past buying rhythm. Customers with fewer than 3 separate purchase days are marked "
                "<strong>Insufficient Evidence</strong> and excluded from automated retention spending.</p>",
                unsafe_allow_html=True,
            )
            with st.expander("View Technical Details"):
                st.caption("Formula: Inactivity Ratio = Days Since Purchase / Median Purchase Gap. Risk Score = min(100, 25 × Inactivity Ratio). These are directional heuristics, not calibrated churn probabilities.")
    else:
        missing_output_notice("risk_summary.json")

    # Featured Decision Engine
    section_header("04 / FEATURED DECISION ENGINE", "Current campaign readiness & financial safety", cobalt_rule=True)
    b_res = st.session_state.get("budget_result")
    s_res = st.session_state.get("stress_result")
    d_res = st.session_state.get("sim_result")
    cfg = st.session_state.get("applied_config", {})

    st.markdown('<div class="rg-editorial-panel">', unsafe_allow_html=True)
    d1, d2, d3, d4, d5 = st.columns(5)
    with d1:
        elig = b_res["summary"]["population"]["eligible_candidates"] if b_res else 0
        metric_block("Eligible Candidates", f"{elig:,}", "At Risk / Critical")
    with d2:
        sel = b_res["summary"]["population"]["selected_customers"] if b_res else 0
        metric_block("Selected Targets", f"{sel:,}", f"Budget £{cfg.get('budget_gbp', 0):,.0f}")
    with d3:
        cost = b_res["summary"]["population"]["total_contact_cost_gbp"] if b_res else 0.0
        metric_block("Contact Spend", f"£{cost:,.0f}", f"£{cfg.get('contact_cost_gbp', 0):,.2f} / customer")
    with d4:
        stab_n = s_res["summary"]["stability_counts"].get("Stable", 0) if s_res else 0
        metric_block("Stable Targets", f"{stab_n:,}", "Selected in >=80% scenarios")
    with d5:
        if d_res:
            exp = d_res["summary"]["expected_scenario"]
            contrib = exp["estimated_contribution_gbp"]
            st_txt = exp["financial_safety_status"]
            metric_block(
                "Est. Contribution (Hyp.)",
                f"£{contrib:,.2f}",
                st_txt,
                status_cls=semantic_class_for_status(st_txt),
            )
        else:
            metric_block("Est. Contribution", "Pending", "Run Decision Lab")

    st.markdown(
        f'<div class="rg-caption" style="margin-top:8px;">'
        f"HYPOTHETICAL ASSUMPTIONS: Margin {cfg.get('gross_margin_rate', 0)*100:.0f}% | "
        f"Discount {cfg.get('discount_rate', 0)*100:.0f}% | "
        f"Expected Conversion {cfg.get('expected_conversion_rate', 0)*100:.0f}%. "
        f"Not verified profit.</div>",
        unsafe_allow_html=True,
    )
    if st.button("Open Decision Lab", type="primary", key="ov_open_lab"):
        st.session_state["page"] = "Decision Lab"
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    # Evidence & Findings
    section_header("05 / EVIDENCE & FINDINGS", "Numbered analytical notes")
    notes = []
    if val_sum:
        notes.append(("Historical Accuracy Check", humanize_text(val_sum.get("headline", "Available."))))
    if d_res:
        exp = d_res["summary"]["expected_scenario"]
        notes.append(("Campaign Financial Check (Hypothetical)", exp.get("status_explanation", "")))
    if s_res and s_res["summary"].get("largest_change_scenario"):
        lc = s_res["summary"]["largest_change_scenario"]
        notes.append(
            (
                "Target List Sensitivity",
                f"The largest shift in recommended customers occurred under {label_scenario(lc['scenario_label'])} "
                f"({lc['baseline_overlap_pct']:.1f}% overlap with standard plan; similarity {lc['jaccard_similarity']:.2f}).",
            )
        )
    for i, (label, txt) in enumerate(notes, start=1):
        st.markdown(
            f'<div class="rg-note-row"><span class="rg-workflow-num">0{i}</span> '
            f'<strong>{label}:</strong> <span class="rg-body">{txt}</span></div>',
            unsafe_allow_html=True,
        )
