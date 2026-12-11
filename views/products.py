"""06 / Product Intelligence — Merchandising & Market Basket Analysis."""

from __future__ import annotations

import streamlit as st

from ui.charts import chart_market_basket_top
from ui.components import metric_block, missing_output_notice, page_header, section_header
from ui.data_loader import load_csv_output, load_json_output
from ui.labels import format_display_df


def render() -> None:
    theme_mode = st.session_state.get("theme", "light")
    page_header(
        "06 / PRODUCT INTELLIGENCE",
        "Merchandising Performance & Basket Associations",
        "Top and declining products across comparable 12-month windows, paired with invoice-level market basket rules.",
    )

    prod_df = load_csv_output("product_analysis.csv")
    dec_df = load_csv_output("declining_products.csv")
    rules_df = load_csv_output("association_rules.csv")
    mb_sum = load_json_output("market_basket_summary.json")

    if prod_df is None:
        missing_output_notice("product_analysis.csv")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_block("Valid Products", f"{len(prod_df):,}", "Non-product codes excluded")
    with c2:
        metric_block("Declining Products (YoY)", f"{len(dec_df):,}" if dec_df is not None else "—", "Declined in sales & orders")
    with c3:
        metric_block("Eligible Baskets", f"{mb_sum.get('total_eligible_baskets', 0):,}" if mb_sum else "—", "Valid positive invoices")
    with c4:
        metric_block("Association Rules", f"{mb_sum.get('rules_found', 0):,}" if mb_sum else "—", "Min Lift 2.0, Conf >= 25%")

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    section_header("01 / PRODUCT PERFORMANCE SEARCH", "Filter by Product Code or Name")
    q = st.text_input("Search Product Code or Name", "", key="prod_search")
    p_view = prod_df.copy()
    if q.strip():
        ql = q.strip().lower()
        p_view = p_view.loc[
            p_view["StockCode"].astype(str).str.lower().str.contains(ql, na=False)
            | p_view["Description"].astype(str).str.lower().str.contains(ql, na=False)
        ]

    t1, t2 = st.tabs(["Top Performing Products", "Declining Products (Comparable 12 Months)"])
    with t1:
        st.dataframe(format_display_df(p_view.head(100)), use_container_width=True, hide_index=True)
    with t2:
        if dec_df is not None and not dec_df.empty:
            d_view = dec_df
            if q.strip():
                ql = q.strip().lower()
                d_view = dec_df.loc[
                    dec_df["StockCode"].astype(str).str.lower().str.contains(ql, na=False)
                    | dec_df["Description"].astype(str).str.lower().str.contains(ql, na=False)
                ]
            st.dataframe(format_display_df(d_view.head(100)), use_container_width=True, hide_index=True)
        else:
            missing_output_notice("declining_products.csv", "python src/run_advanced.py --phase 3")

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    section_header("02 / MARKET BASKET ASSOCIATION RULES", "Co-occurrence shows products bought together, not guaranteed bundle lift")
    if rules_df is not None and not rules_df.empty:
        if mb_sum:
            st.caption(
                f"Basket policy: {mb_sum.get('total_eligible_baskets', 0):,} eligible orders; "
                f"{mb_sum.get('skipped_large_baskets_gt_max_items', 0):,} large wholesale orders with "
                f"more than {mb_sum.get('max_basket_items_cap', 50)} popular items were excluded to keep bundle rules focused."
            )
        b_l, b_r = st.columns([6, 6], gap="large")
        with b_l:
            st.plotly_chart(chart_market_basket_top(rules_df, theme_mode), use_container_width=True, key="mb_top")
        with b_r:
            st.dataframe(
                format_display_df(rules_df[["AntecedentStockCode", "AntecedentDescription", "ConsequentStockCode", "ConsequentDescription", "CooccurrenceCount", "Support", "Confidence", "Lift"]].head(50)),
                use_container_width=True,
                hide_index=True,
            )
    else:
        missing_output_notice("association_rules.csv", "python src/run_advanced.py --phase 3")
