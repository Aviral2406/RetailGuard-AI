"""02 / Data Trust Centre — Transparent Data Audit & Reconciliation."""

from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from ui.charts import chart_waterfall_reconciliation
from ui.components import metric_block, missing_output_notice, page_header, section_header
from ui.data_loader import load_json_output
from ui.labels import human_date_range, humanize_text


def render() -> None:
    theme_mode = st.session_state.get("theme", "light")
    page_header(
        "02 / DATA TRUST CENTRE",
        "Data Audit & Revenue Reconciliation",
        "Complete accounting from raw Excel worksheets to valid transactions, distinguishing anonymous lines from invalid sales.",
    )

    dq = load_json_output("data_quality.json")
    leak = load_json_output("revenue_leakage_summary.json")

    if dq is None:
        missing_output_notice("data_quality.json")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_block("Original Raw Rows", f"{dq['original_rows']:,}", "Two Excel worksheets")
    with c2:
        metric_block("Exact Duplicates Removed", f"{dq['removed_duplicate_records']:,}", "Dropped once after coercion")
    with c3:
        cov_str = human_date_range(dq["dataset_date_range"]["min"], dq["dataset_date_range"]["max"])
        metric_block("Valid Records", f"{dq['valid_records']:,}", f"Coverage: {cov_str}")
    with c4:
        metric_block("Missing Customer IDs", f"{dq['missing_customer_ids']:,}", f"{dq['pct_lines_missing_customer_id']:.2f}% (kept in sales totals)")

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    section_header("01 / GROSS-TO-NET RECONCILIATION", "No double-counting of cancellations; anonymous valid sales retained")
    if leak and "reconciliation" in leak:
        rec = leak["reconciliation"]
        r_l, r_r = st.columns([8, 4], gap="large")
        with r_l:
            st.plotly_chart(chart_waterfall_reconciliation(rec, theme_mode), use_container_width=True, key="dt_waterfall")
        with r_r:
            metric_block("Gross Positive Sales", f"£{rec['gross_positive_sales_gbp']:,.2f}", "Positive qty & price, non-C")
            metric_block("Recorded Cancellations", f"£{rec['recorded_cancellations_gbp']:,.2f}", f"{rec['cancellation_share_of_gross_pct']:.2f}% of gross")
            metric_block("Net Transaction Value", f"£{rec['net_transaction_value_gbp']:,.2f}", f"Check diff: £{rec['reconciliation_check_diff_gbp']:.2f}")
    else:
        metric_block("Gross Positive Sales", f"£{dq['gross_positive_sales_value']:,.2f}")
        metric_block("Net Transaction Value", f"£{dq['net_transaction_value']:,.2f}")

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    section_header("02 / PREPROCESSING IMPACT AUDIT", "How naive cleaning errors distort owner-facing metrics")
    impacts = dq.get("preprocessing_metric_impacts", [])
    if impacts:
        st.dataframe(pd.DataFrame(impacts), use_container_width=True, hide_index=True)

    with st.expander("View Technical Metric Definitions & Cleaning Rules"):
        for k, v in dq.get("definitions", {}).items():
            st.markdown(f"- **{k.replace('_', ' ').title()}:** {humanize_text(str(v))}")

    st.download_button(
        "Download Data Quality Audit (JSON)",
        data=json.dumps(dq, indent=2).encode("utf-8"),
        file_name="data_quality.json",
        mime="application/json",
        key="dt_dl_json",
    )
