"""08 / Decision Lab — Signature Interactive 5-Stage Analytical Workbench."""

from __future__ import annotations

import streamlit as st

from ui.campaign_state import (
    apply_campaign_settings,
    config_fingerprint,
    default_campaign_config,
    is_result_current,
    run_stress_test_for_applied,
)
from ui.charts import chart_discount_sensitivity_heatmap, chart_stress_overlap
from ui.components import (
    metric_block,
    missing_output_notice,
    page_header,
    section_header,
    semantic_class_for_status,
)
from ui.data_loader import load_csv_output
from ui.labels import format_display_df, humanize_text, label_method, label_scenario
from ui.report_builder import build_decision_report_html, build_decision_report_markdown


def render() -> None:
    theme_mode = st.session_state.get("theme", "light")
    page_header(
        "08 / DECISION LAB — SIGNATURE WORKBENCH",
        "Configure, Prioritize, Stress-Test & Simulate",
        "Continuous 5-stage decision workflow. Financial and response assumptions are explicitly hypothetical.",
    )

    if load_csv_output("customer_risk.csv") is None:
        missing_output_notice("customer_risk.csv")
        return

    draft = dict(st.session_state["draft_config"])
    applied = dict(st.session_state["applied_config"])

    # STAGE 01 — Campaign Configuration
    section_header("STAGE 01 / DEFINE CAMPAIGN", "Campaign constraints, weights & hypothetical financial assumptions", cobalt_rule=True)
    with st.container():
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            draft["budget_gbp"] = st.number_input("Marketing Budget (GBP)", min_value=0.0, max_value=500000.0, value=float(draft["budget_gbp"]), step=250.0, key="dl_budget")
            draft["contact_cost_gbp"] = st.number_input("Contact Cost / Customer (GBP)", min_value=0.5, max_value=500.0, value=float(draft["contact_cost_gbp"]), step=1.0, key="dl_cost")
        with c2:
            draft["fixed_cost_gbp"] = st.number_input("Fixed Campaign Cost (GBP)", min_value=0.0, max_value=100000.0, value=float(draft["fixed_cost_gbp"]), step=100.0, key="dl_fixed")
            draft["min_inactivity_ratio"] = st.slider("Min Inactivity Ratio", min_value=1.0, max_value=5.0, value=float(draft["min_inactivity_ratio"]), step=0.25, key="dl_ratio")
        with c3:
            ev_opts = ["Limited", "Moderate", "Strong"]
            draft["min_evidence_level"] = st.selectbox("Minimum History Confidence", ev_opts, index=ev_opts.index(draft["min_evidence_level"]), key="dl_ev")
            strat_opts = ["priority_score", "recency", "inactivity", "monetary"]
            draft["ranking_strategy"] = st.selectbox(
                "Customer Ranking Method",
                strat_opts,
                index=strat_opts.index(draft["ranking_strategy"]),
                format_func=label_method,
                key="dl_strat",
            )
        with c4:
            draft["gross_margin_rate"] = st.slider("Assumed Gross Margin (%) [Hypothetical]", min_value=5, max_value=80, value=int(round(draft["gross_margin_rate"] * 100)), step=1, key="dl_margin") / 100.0
            draft["discount_rate"] = st.slider("Proposed Discount (%) [Hypothetical]", min_value=0, max_value=60, value=int(round(draft["discount_rate"] * 100)), step=1, key="dl_disc") / 100.0
            draft["expected_conversion_rate"] = st.slider("Assumed Incremental Conversion (%) [Hypothetical]", min_value=0, max_value=50, value=int(round(draft["expected_conversion_rate"] * 100)), step=1, key="dl_conv") / 100.0

        with st.expander("Priority Score Weights (normalized automatically to 100%)"):
            w1, w2, w3, w4 = st.columns(4)
            w = dict(draft["weights"])
            w["inactivity"] = w1.number_input("Inactivity Weight", min_value=0.0, value=float(w["inactivity"]), step=0.05, key="dl_w_in")
            w["aov"] = w2.number_input("AOV Weight", min_value=0.0, value=float(w["aov"]), step=0.05, key="dl_w_aov")
            w["monetary"] = w3.number_input("Monetary Weight", min_value=0.0, value=float(w["monetary"]), step=0.05, key="dl_w_mon")
            w["frequency"] = w4.number_input("Frequency Weight", min_value=0.0, value=float(w["frequency"]), step=0.05, key="dl_w_freq")
            draft["weights"] = w

        st.session_state["draft_config"] = draft
        draft_fp = config_fingerprint(draft)
        applied_fp = st.session_state["applied_fingerprint"]

        if draft_fp != applied_fp:
            st.warning("Campaign settings have changed. Click **Apply Campaign Settings** to recalculate targeting, financial simulation, and recommendations.")

        b_apply, b_reset, _ = st.columns([2.5, 2, 5])
        with b_apply:
            if st.button("Apply Campaign Settings", type="primary", key="dl_apply", use_container_width=True):
                with st.spinner("Recalculating targeting, financial simulation, and actions..."):
                    apply_campaign_settings(draft)
                st.rerun()
        with b_reset:
            if st.button("Reset Defaults", key="dl_reset", use_container_width=True):
                st.session_state["draft_config"] = default_campaign_config()
                apply_campaign_settings(st.session_state["draft_config"])
                st.rerun()

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    # STAGE 02 — Marketing Budget Optimizer
    section_header("STAGE 02 / PRIORITIZE CUSTOMERS", "Marketing Budget Optimizer")
    b_res = st.session_state.get("budget_result")
    if b_res:
        pop = b_res["summary"]["population"]
        port = b_res["summary"]["selected_portfolio_historical_stats"]
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            metric_block("Eligible Candidates", f"{pop['eligible_candidates']:,}", f"Manual review: {pop['manual_review_insufficient_or_low_evidence']:,}")
        with m2:
            metric_block("Selected Targets", f"{pop['selected_customers']:,}", f"Max affordable: {pop['max_affordable_customers']:,}")
        with m3:
            metric_block("Contact Expenditure", f"£{pop['total_contact_cost_gbp']:,.2f}", f"Remaining: £{pop['remaining_budget_gbp']:,.2f}")
        with m4:
            metric_block("Selected Hist. Spend", f"£{port['total_historical_monetary_gbp']:,.0f}", "Past spend, not guaranteed uplift")

        if b_res["summary"].get("recency_outperformed_personalized_in_replay"):
            st.caption(humanize_text(b_res["summary"].get("validation_caveat", "")))

        targets_df = b_res["targets"]
        if not targets_df.empty:
            show_cols = [
                "PriorityRank", "CustomerID", "RFMSegment", "Monetary", "AverageOrderValue",
                "InactivityRatio", "RiskCategory", "EvidenceLevel", "PriorityScore", "SelectionReason",
            ]
            st.dataframe(format_display_df(targets_df[[c for c in show_cols if c in targets_df.columns]].head(100)), use_container_width=True, hide_index=True)
        else:
            st.warning("Zero customers selected under current budget/eligibility settings.")

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    # STAGE 03 — Decision Stress Testing
    section_header("STAGE 03 / CHALLENGE ASSUMPTIONS", "Decision Stress Testing across 7 cleaning, outlier & weighting scenarios")
    stress_current = is_result_current("stress_result")
    s_res = st.session_state.get("stress_result")

    if not stress_current:
        st.warning("Stress test results are outdated for the currently applied campaign settings. Click **Run Stress Test** to recalculate under the active budget and contact cost.")

    if st.button("Run Stress Test for Applied Settings", key="dl_run_stress"):
        with st.spinner("Running 7 stress-test scenarios (including raw transaction recalculation)..."):
            run_stress_test_for_applied()
        st.rerun()

    if s_res and stress_current:
        ss = s_res["summary"]
        sc = ss["stability_counts"]
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            metric_block("Evaluated Scenarios", f"{ss['scenarios_evaluated']}", f"Unavailable: {len(ss['scenarios_unavailable'])}")
        with s2:
            metric_block("Stable Targets (>=80%)", f"{sc.get('Stable', 0):,}", "Robust across assumptions", status_cls="rg-status-pos")
        with s3:
            metric_block("Moderate Stability", f"{sc.get('Moderate Stability', 0):,}", "50%–79% scenario agreement")
        with s4:
            metric_block("Unstable Targets (<50%)", f"{sc.get('Unstable', 0):,}", "Manual review advised", status_cls="rg-status-warn")

        st.plotly_chart(chart_stress_overlap(s_res["scenario_comparison"], theme_mode), use_container_width=True, key="dl_stress_chart")
        st.dataframe(
            format_display_df(s_res["scenario_comparison"][["scenario_label", "status", "eligible_customers", "selected_customers", "baseline_overlap_pct", "jaccard_similarity"]]),
            use_container_width=True,
            hide_index=True,
        )
        if ss.get("scenarios_unavailable"):
            unavail_names = [label_scenario(u) for u in ss["scenarios_unavailable"]]
            st.info(
                f"Note: {', '.join(unavail_names)} could not be evaluated because the full "
                "transaction cache is not present in this environment. Priority weight and threshold scenarios ran normally."
            )

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    # STAGE 04 — Discount Safety Simulator
    section_header("STAGE 04 / EVALUATE FINANCIAL FEASIBILITY", "Discount Safety Simulator (Hypothetical Estimates Only)")
    d_res = st.session_state.get("sim_result")
    if d_res:
        exp = d_res["summary"]["expected_scenario"]
        st_cls = semantic_class_for_status(exp["financial_safety_status"])
        f_l, f_r = st.columns([5, 7], gap="large")
        with f_l:
            metric_block(
                "Estimated Campaign Contribution (Hypothetical)",
                f"£{exp['estimated_contribution_gbp']:,.2f}",
                exp["financial_safety_status"],
                hero=True,
                status_cls=st_cls,
            )
            st.markdown(f'<p class="rg-body">{exp["status_explanation"]}</p>', unsafe_allow_html=True)
            be_c = exp.get("break_even_conversion_rate")
            max_d = exp.get("max_break_even_discount_rate")
            st.markdown(
                f"- **Expected Incremental Buyers:** {exp['expected_incremental_buyers']:.2f}\n"
                f"- **Incremental Sales:** £{exp['incremental_sales_gbp']:,.2f}\n"
                f"- **Estimated Product Cost:** £{exp['estimated_product_cost_gbp']:,.2f}\n"
                f"- **Contact + Fixed Spend:** £{exp['total_campaign_cost_gbp']:,.2f}\n"
                f"- **Break-Even Conversion:** {f'{be_c*100:.2f}%' if be_c is not None else 'Infeasible'}\n"
                f"- **Max Break-Even Discount (at assumed conv):** {f'{max_d*100:.2f}%' if max_d is not None else 'N/A'}"
            )
        with f_r:
            st.plotly_chart(chart_discount_sensitivity_heatmap(d_res["sensitivity"], theme_mode), use_container_width=True, key="dl_sens_heat")

        st.markdown("**Conservative / Expected / Optimistic Scenarios (Hypothetical — no probabilities assigned)**")
        st.dataframe(
            format_display_df(d_res["scenarios"][["scenario_name", "incremental_conversion_rate", "expected_incremental_buyers", "incremental_sales_gbp", "estimated_contribution_gbp", "financial_safety_status"]]),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("Disclaimer: Results are hypothetical user-supplied assumptions, not verified profit or predicted campaign lift.")

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    # STAGE 05 — Decision Review & Exports
    section_header("STAGE 05 / DECISION REVIEW", "Synthesized recommendation & exports", cobalt_rule=True)
    a_res = st.session_state.get("action_result")
    if a_res and not a_res["actions"].empty:
        st.dataframe(
            format_display_df(a_res["actions"][["ActionID", "ActionType", "ActionStatus", "Priority", "TriggeringCondition", "RecommendedAction"]].head(12)),
            use_container_width=True,
            hide_index=True,
        )

    md_report = build_decision_report_markdown(
        applied, b_res, s_res if stress_current else None, d_res, a_res
    )
    html_report = build_decision_report_html(md_report)

    e1, e2, e3, e4 = st.columns(4)
    with e1:
        if b_res and not b_res["targets"].empty:
            st.download_button(
                "Download Campaign Targets (CSV)",
                data=b_res["targets"].to_csv(index=False).encode("utf-8"),
                file_name="campaign_targets.csv",
                mime="text/csv",
                key="dl_export_targets",
                use_container_width=True,
            )
    with e2:
        st.download_button(
            "Download Decision Report (MD)",
            data=md_report.encode("utf-8"),
            file_name="retailguard_decision_report.md",
            mime="text/markdown",
            key="dl_export_md",
            use_container_width=True,
        )
    with e3:
        st.download_button(
            "Download Decision Report (HTML)",
            data=html_report.encode("utf-8"),
            file_name="retailguard_decision_report.html",
            mime="text/html",
            key="dl_export_html",
            use_container_width=True,
        )
    with e4:
        if st.button("Open Action Centre", type="primary", key="dl_open_actions", use_container_width=True):
            st.session_state["page"] = "Action Centre"
            st.rerun()
