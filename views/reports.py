"""10 / Reports Centre — Document Library & Live Decision Report Exports."""

from __future__ import annotations

import json
import streamlit as st

from ui.campaign_state import is_result_current
from ui.components import page_header, section_header
from ui.data_loader import OUT_DIR
from ui.labels import REPORT_FILE_LABELS
from ui.report_builder import build_decision_report_html, build_decision_report_markdown


def render() -> None:
    page_header(
        "10 / REPORTS CENTRE",
        "Document Library & Exports",
        "Download live decision reports reflecting current applied campaign settings alongside verified CSV and JSON analytical tables.",
    )

    section_header("01 / LIVE BUSINESS DECISION REPORT", "Reflects currently applied Decision Lab configuration", cobalt_rule=True)
    applied = st.session_state["applied_config"]
    b_res = st.session_state.get("budget_result")
    s_res = st.session_state.get("stress_result") if is_result_current("stress_result") else None
    d_res = st.session_state.get("sim_result")
    a_res = st.session_state.get("action_result")

    md_text = build_decision_report_markdown(applied, b_res, s_res, d_res, a_res)
    html_text = build_decision_report_html(md_text)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            "Download Decision Report (Markdown)",
            data=md_text.encode("utf-8"),
            file_name="retailguard_decision_report.md",
            mime="text/markdown",
            key="rep_dl_md",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "Download Decision Report (HTML)",
            data=html_text.encode("utf-8"),
            file_name="retailguard_decision_report.html",
            mime="text/html",
            key="rep_dl_html",
            use_container_width=True,
        )
    with c3:
        if b_res and not b_res["targets"].empty:
            st.download_button(
                "Download Current Campaign Targets (CSV)",
                data=b_res["targets"].to_csv(index=False).encode("utf-8"),
                file_name="current_campaign_targets.csv",
                mime="text/csv",
                key="rep_dl_targs",
                use_container_width=True,
            )

    with st.expander("Preview Current Decision Report"):
        st.markdown(md_text)

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    section_header("02 / VERIFIED PIPELINE OUTPUT LIBRARY", "Grouped by business purpose")
    groups = [
        ("Executive & Data Quality", ["business_metrics.json", "data_quality.json", "run_status.json"]),
        ("Customer Intelligence", ["customer_rfm.csv", "cluster_profiles.csv", "customer_risk.csv", "risk_summary.json", "overdue_high_value_customers.csv"]),
        ("Historical Validation", ["validation_metrics.json", "baseline_comparison.csv", "historical_replay.csv"]),
        ("Campaign Targeting & Stress Testing", ["budget_candidates.csv", "campaign_targets.csv", "budget_summary.json", "stress_scenario_comparison.csv", "customer_selection_stability.csv", "stress_test_summary.json"]),
        ("Financial Simulation & Actions", ["campaign_simulation.json", "campaign_scenarios.csv", "discount_sensitivity.csv", "recommended_actions.csv", "action_summary.json"]),
        ("Product, Migration & Revenue BI", ["customer_migration.csv", "migration_summary.json", "product_analysis.csv", "declining_products.csv", "association_rules.csv", "revenue_leakage_summary.json", "forecast_summary.json", "forecast_results.csv"]),
    ]

    for grp_name, files in groups:
        st.markdown(f"**{grp_name}**")
        cols = st.columns(3)
        for i, fname in enumerate(files):
            fpath = OUT_DIR / fname
            with cols[i % 3]:
                if fpath.exists():
                    mime = "application/json" if fname.endswith(".json") else "text/csv"
                    label = REPORT_FILE_LABELS.get(fname, fname)
                    st.download_button(
                        f"Download {label}",
                        data=fpath.read_bytes(),
                        file_name=fname,
                        mime=mime,
                        key=f"lib_{fname}",
                        use_container_width=True,
                    )
                else:
                    st.caption(f"{REPORT_FILE_LABELS.get(fname, fname)} (not generated)")
