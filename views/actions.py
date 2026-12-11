"""09 / Action Centre — Operational Recommendations from Rule Engine."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.components import metric_block, missing_output_notice, page_header, semantic_class_for_status
from ui.labels import humanize_text


def render() -> None:
    page_header(
        "09 / ACTION CENTRE",
        "Recommended Business Actions",
        "Deterministic, traceable rules combining customer risk, historical validation, stress stability, and campaign simulation. Recommendations are for analyst review, not automated execution.",
    )

    a_res = st.session_state.get("action_result")
    if a_res is None or a_res["actions"].empty:
        missing_output_notice("recommended_actions.csv", "python src/run_advanced.py --phase all")
        return

    df = a_res["actions"].copy()
    s1, s2, s3, s4 = st.columns(4)
    counts = df["ActionStatus"].value_counts().to_dict()
    with s1:
        metric_block("Total Actions", f"{len(df):,}", "Traceable rules fired")
    with s2:
        metric_block("Recommend for Review", f"{counts.get('Recommend for review', 0):,}", "Actionable candidates", status_cls="rg-status-pos")
    with s3:
        metric_block("Manual Review Required", f"{counts.get('Manual review required', 0):,}", "Assumption-sensitive / SKU alerts", status_cls="rg-status-warn")
    with s4:
        rev_rej = counts.get("Revise proposed campaign", 0) + counts.get("Reject proposed scenario", 0)
        metric_block("Campaign Gates", f"{rev_rej:,}", "Revise or reject alerts", status_cls="rg-status-neg" if rev_rej else "")

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    # Filters
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        statuses = ["All"] + sorted(df["ActionStatus"].dropna().unique().tolist())
        sel_status = st.selectbox("Status", statuses, key="ac_status")
    with f2:
        prios = ["All", "High", "Medium", "Low"]
        sel_prio = st.selectbox("Priority", prios, key="ac_prio")
    with f3:
        srcs = ["All"] + sorted(df["SourceModule"].dropna().unique().tolist())
        sel_src = st.selectbox(
            "Source Area",
            srcs,
            format_func=lambda x: x if x == "All" else x.replace("_", " ").title(),
            key="ac_src",
        )
    with f4:
        q = st.text_input("Search Customer ID / Product Code / Text", "", key="ac_search")

    filt = df.copy()
    if sel_status != "All":
        filt = filt.loc[filt["ActionStatus"] == sel_status]
    if sel_prio != "All":
        filt = filt.loc[filt["Priority"] == sel_prio]
    if sel_src != "All":
        filt = filt.loc[filt["SourceModule"] == sel_src]
    if q.strip():
        ql = q.strip().lower()
        mask = (
            filt["CustomerID"].astype(str).str.lower().str.contains(ql, na=False)
            | filt["StockCode"].astype(str).str.lower().str.contains(ql, na=False)
            | filt["ActionType"].astype(str).str.lower().str.contains(ql, na=False)
            | filt["TriggeringCondition"].astype(str).str.lower().str.contains(ql, na=False)
        )
        filt = filt.loc[mask]

    st.markdown(f"**Showing {len(filt):,} recommendations**")
    st.download_button(
        "Download Filtered Actions (CSV)",
        data=filt.to_csv(index=False).encode("utf-8"),
        file_name="filtered_recommended_actions.csv",
        mime="text/csv",
        key="ac_dl",
    )

    for _, row in filt.head(60).iterrows():
        target = (
            f"Customer {int(row['CustomerID'])}"
            if pd.notna(row["CustomerID"])
            else (f"Product {row['StockCode']}" if pd.notna(row["StockCode"]) else "Portfolio")
        )
        src_label = str(row["SourceModule"]).replace("_", " ").title()
        st_cls = semantic_class_for_status(str(row["ActionStatus"]))
        st.markdown(
            f'<div class="rg-note-row">'
            f'<div style="display:flex;justify-content:space-between;align-items:baseline;">'
            f'<div><span class="rg-workflow-num">{row["ActionID"]}</span> '
            f'<strong>{row["ActionType"]}</strong> &nbsp;|&nbsp; <span class="rg-caption">{target} ({src_label})</span></div>'
            f'<div class="{st_cls}" style="font-size:12px;">{row["ActionStatus"]} ({row["Priority"]})</div>'
            f"</div>"
            f'<div class="rg-body" style="margin-top:6px;"><strong>Why it triggered:</strong> {humanize_text(str(row["TriggeringCondition"]))}</div>'
            f'<div class="rg-body"><strong>Evidence:</strong> {humanize_text(str(row["SupportingEvidence"]))}</div>'
            f'<div class="rg-body"><strong>Suggested next step:</strong> {humanize_text(str(row["RecommendedAction"]))}</div>'
            f'<div class="rg-caption" style="margin-top:4px;">Confidence: {humanize_text(str(row["ReliabilityStatus"]))} | Note: {humanize_text(str(row["Limitations"]))}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
