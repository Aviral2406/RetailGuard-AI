"""05 / Customer Migration — Comparable Snapshot Movement Report."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.charts import _apply_editorial_layout, chart_migration_sankey
from ui.components import metric_block, missing_output_notice, page_header, section_header
from ui.data_loader import load_csv_output, load_json_output
from ui.labels import format_display_df, human_date
from ui.theme import get_tokens


def render() -> None:
    theme_mode = st.session_state.get("theme", "light")
    page_header(
        "05 / CUSTOMER MIGRATION",
        "Customer Relationship Movement",
        "Comparable 365-day observation windows with a single reference K-Means pipeline fit strictly on the earlier snapshot.",
    )

    mig_sum = load_json_output("migration_summary.json")
    mig_df = load_csv_output("customer_migration.csv")
    mat_df = load_csv_output("migration_matrix.csv")
    det_df = load_csv_output("deteriorating_customers.csv")

    if mig_sum is None or mig_df is None:
        missing_output_notice("migration_summary.json / customer_migration.csv", "python src/run_advanced.py --phase 3")
        return

    dirs = mig_sum.get("migration_direction_counts", {})
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        e_str = human_date(mig_sum["earlier_snapshot"])
        l_str = human_date(mig_sum["later_snapshot"])
        metric_block("Comparable Customers", f"{mig_sum['comparable_cohort_customers']:,}", f"{e_str} → {l_str}")
    with c2:
        metric_block("Maintained Favourable", f"{dirs.get('Maintained Favourable', 0):,}", "Remained Champions", status_cls="rg-status-pos")
    with c3:
        metric_block("Improved", f"{dirs.get('Improved', 0):,}", "Moved to higher-value segment", status_cls="rg-status-pos")
    with c4:
        metric_block("Deteriorated", f"{dirs.get('Deteriorated', 0):,}", f"Risk increased: {mig_sum.get('personalized_risk_increased_count', 0):,}", status_cls="rg-status-neg")

    st.caption(mig_sum.get("methodology_note", ""))
    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    section_header("01 / MIGRATION FLOW & MATRIX", "Segment transitions across comparable windows")
    s_l, s_r = st.columns([7, 5], gap="large")
    with s_l:
        st.plotly_chart(chart_migration_sankey(mig_sum.get("sankey", {}), theme_mode), use_container_width=True, key="mig_sankey")
    with s_r:
        if mat_df is not None and not mat_df.empty:
            t = get_tokens(theme_mode)
            idx_col = mat_df.columns[0]
            z_df = mat_df.set_index(idx_col)
            fig = go.Figure(
                go.Heatmap(
                    z=z_df.values,
                    x=list(z_df.columns),
                    y=list(z_df.index),
                    text=[[f"{int(v):,}" for v in row] for row in z_df.values],
                    texttemplate="%{text}",
                    colorscale=[[0.0, t["surface"]], [1.0, t["cobalt"]]],
                )
            )
            fig = _apply_editorial_layout(fig, theme_mode, "Migration count matrix", height=380)
            st.plotly_chart(fig, use_container_width=True, key="mig_heat")

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    section_header("02 / DETERIORATING & RISK-ESCALATED CUSTOMERS", "Search and inspect migrating accounts")
    q = st.text_input("Search Customer ID", "", key="mig_search")
    view_df = det_df if (det_df is not None and not det_df.empty) else mig_df
    if q.strip():
        view_df = mig_df.loc[mig_df["CustomerID"].astype(str).str.contains(q.strip(), na=False)]
    cols = [
        "CustomerID", "EarlierSegment", "LaterSegment", "MigrationDirection",
        "EarlierMonetary", "LaterMonetary", "MonetaryDelta", "EarlierInactivityRatio", "LaterInactivityRatio",
    ]
    st.dataframe(format_display_df(view_df[[c for c in cols if c in view_df.columns]].head(150)), use_container_width=True, hide_index=True)
