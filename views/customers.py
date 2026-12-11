"""03 / Customer Intelligence — RFM Segmentation, Personalized Risk & Customer Lookup."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.charts import (
    chart_cluster_eval,
    chart_customer_timeline,
    chart_pca_segments,
    chart_risk_distribution,
)
from ui.components import metric_block, missing_output_notice, page_header, section_header, semantic_class_for_status
from ui.data_loader import (
    get_reference_date,
    load_csv_output,
    load_customer_purchase_dates,
    load_json_output,
    processed_cache_mtime,
)
from ui.labels import format_display_df, human_date


def render() -> None:
    theme_mode = st.session_state.get("theme", "light")
    raw_ref_date = get_reference_date()
    ref_date = human_date(raw_ref_date)
    page_header(
        "03 / CUSTOMER INTELLIGENCE",
        "Customer Segments & Inactivity Risk",
        f"Behavior-based customer grouping and individual purchase-cycle tracking as of {ref_date}.",
    )

    bm = load_json_output("business_metrics.json")
    rfm_df = load_csv_output("customer_rfm.csv")
    profiles_df = load_csv_output("cluster_profiles.csv")
    eval_df = load_csv_output("cluster_evaluation.csv")
    risk_df = load_csv_output("customer_risk.csv")
    risk_sum = load_json_output("risk_summary.json")

    if risk_df is None or rfm_df is None:
        missing_output_notice("customer_risk.csv / customer_rfm.csv")
        return

    # RFM Section
    section_header("01 / CUSTOMER SEGMENTATION", "Grouping customers by how recently, how often, and how much they buy")
    rfm_meta = (bm or {}).get("rfm", {})
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_block("Identified Customers", f"{rfm_meta.get('eligible_customers', len(rfm_df)):,}", "Customers with account IDs")
    with c2:
        metric_block("Customer Segments", f"{rfm_meta.get('chosen_k', '—')}", "Distinct behavioral groups")
    with c3:
        top_share = profiles_df["revenue_share_pct"].max() if profiles_df is not None and not profiles_df.empty else 0.0
        metric_block("Champions Spend Share", f"{top_share:.1f}%", "Share of identified sales")
    with c4:
        rep_pct = (bm or {}).get("repeat_customer_rate_pct", 0.0)
        metric_block("Repeat Buyers", f"{rep_pct:.1f}%", "2 or more separate orders")

    with st.expander("View Technical Clustering Details"):
        sil = rfm_meta.get("silhouette")
        inertia = rfm_meta.get("inertia")
        st.markdown(
            f"- **Algorithm:** Local K-Means on Recency, log(Orders), and log(Spend)\n"
            f"- **Silhouette Score (cluster separation, not accuracy):** {f'{sil:.4f}' if sil is not None else '—'}\n"
            f"- **Within-Cluster Inertia:** {f'{inertia:,.1f}' if inertia is not None else '—'}"
        )

    p1, p2 = st.columns(2, gap="large")
    with p1:
        if eval_df is not None and not eval_df.empty:
            st.plotly_chart(chart_cluster_eval(eval_df, theme_mode), use_container_width=True, key="ci_eval")
    with p2:
        st.plotly_chart(chart_pca_segments(rfm_df, theme_mode), use_container_width=True, key="ci_pca")

    if profiles_df is not None and not profiles_df.empty:
        st.markdown("**Customer Segment Profiles**")
        st.dataframe(format_display_df(profiles_df), use_container_width=True, hide_index=True)

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    # Personalized Risk Section
    section_header("02 / PERSONALIZED PURCHASE-CYCLE RISK", "Inactivity Ratio = Recency / Median Purchase Interval (heuristic)")
    if risk_sum:
        r_l, r_r = st.columns([7, 5], gap="large")
        with r_l:
            st.plotly_chart(chart_risk_distribution(risk_sum.get("counts", {}), theme_mode), use_container_width=True, key="ci_risk_dist")
        with r_r:
            ev_counts = risk_df["EvidenceLevel"].value_counts().to_dict()
            metric_block("Personalized Coverage", f"{risk_sum.get('personalized_scoring_coverage_pct', 0):.1f}%", ">= 3 distinct purchase dates")
            st.markdown("**Evidence Level Distribution**")
            for lvl in ("Strong", "Moderate", "Limited", "Insufficient"):
                st.markdown(f"- **{lvl}:** {ev_counts.get(lvl, 0):,} customers")

    # Interactive Filtering & Download
    f1, f2, f3 = st.columns(3)
    with f1:
        segs = ["All"] + sorted(risk_df["RFMSegment"].dropna().unique().tolist())
        sel_seg = st.selectbox("RFM Segment", segs, key="ci_seg_filter")
    with f2:
        cats = ["All", "Critical", "At Risk", "Needs Attention", "Healthy", "Insufficient Evidence"]
        sel_cat = st.selectbox("Risk Category", cats, key="ci_cat_filter")
    with f3:
        evs = ["All", "Strong", "Moderate", "Limited", "Insufficient"]
        sel_ev = st.selectbox("Evidence Level", evs, key="ci_ev_filter")

    filt = risk_df.copy()
    if sel_seg != "All":
        filt = filt.loc[filt["RFMSegment"] == sel_seg]
    if sel_cat != "All":
        filt = filt.loc[filt["RiskCategory"] == sel_cat]
    if sel_ev != "All":
        filt = filt.loc[filt["EvidenceLevel"] == sel_ev]

    st.markdown(f"**Matching Customers:** {len(filt):,} accounts (showing top 200 by historical spend)")
    disp_cols = [
        "CustomerID", "RFMSegment", "Monetary", "Frequency", "Recency",
        "MedianPurchaseInterval", "InactivityRatio", "RiskScore", "RiskCategory", "EvidenceLevel",
    ]
    st.dataframe(
        format_display_df(filt.sort_values("Monetary", ascending=False)[[c for c in disp_cols if c in filt.columns]].head(200)),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download Filtered Customers (CSV)",
        data=filt.to_csv(index=False).encode("utf-8"),
        file_name="filtered_customer_risk.csv",
        mime="text/csv",
        key="ci_dl_csv",
    )

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    # Individual Customer Profile Lookup
    section_header("03 / INDIVIDUAL CUSTOMER PROFILE", "Search by CustomerID", cobalt_rule=True)
    all_ids = sorted(risk_df["CustomerID"].dropna().astype(int).unique().tolist())
    default_idx = 0
    if st.session_state.get("selected_customer_id") in all_ids:
        default_idx = all_ids.index(st.session_state["selected_customer_id"])

    chosen_id = st.selectbox("Select or type Customer ID", all_ids, index=default_idx, key="ci_lookup_id")
    st.session_state["selected_customer_id"] = int(chosen_id)

    row = risk_df.loc[risk_df["CustomerID"] == chosen_id].iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        metric_block("RFM Segment", str(row["RFMSegment"]), f"Evidence: {row['EvidenceLevel']}")
    with k2:
        metric_block("Historical Spend", f"£{row['Monetary']:,.2f}", f"{int(row['Frequency'])} invoices | AOV £{row['AverageOrderValue']:,.2f}")
    with k3:
        ratio_str = f"{row['InactivityRatio']:.2f}x" if pd.notna(row["InactivityRatio"]) else "N/A"
        med_str = f"Median interval {row['MedianPurchaseInterval']:.1f}d" if pd.notna(row["MedianPurchaseInterval"]) else "Insufficient dates"
        metric_block("Inactivity Ratio", ratio_str, med_str)
    with k4:
        cat_str = str(row["RiskCategory"])
        metric_block("Risk Category", cat_str, f"Last purchase {int(row['Recency'])}d ago", status_cls=semantic_class_for_status(cat_str))

    st.info(str(row.get("RiskExplanation", "No explanation available.")))

    cust_tx = load_customer_purchase_dates(int(chosen_id), processed_cache_mtime())
    if cust_tx is not None and not cust_tx.empty:
        st.plotly_chart(chart_customer_timeline(cust_tx, raw_ref_date, theme_mode), use_container_width=True, key="ci_cust_timeline")
    else:
        st.caption("Individual transaction timeline unavailable (processed transaction cache not found).")
