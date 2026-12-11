"""07 / Revenue Intelligence — Leakage, Concentration & Weekly Forecast."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from ui.charts import (
    _apply_editorial_layout,
    chart_concentration_curve,
    chart_forecast_holdout,
    chart_waterfall_reconciliation,
)
from ui.components import metric_block, missing_output_notice, page_header, section_header
from ui.data_loader import load_csv_output, load_json_output
from ui.labels import human_date, human_date_range, humanize_text, label_method
from ui.theme import get_tokens


def render() -> None:
    theme_mode = st.session_state.get("theme", "light")
    page_header(
        "07 / REVENUE INTELLIGENCE",
        "Financial Structure, Leakage & Forecast Validation",
        "Transaction value reconciliation, customer revenue concentration, monthly cancellations, and chronological weekly holdout forecasting.",
    )

    leak_sum = load_json_output("revenue_leakage_summary.json")
    monthly_leak = load_csv_output("monthly_leakage.csv")
    conc_df = load_csv_output("customer_revenue_concentration.csv")
    fc_sum = load_json_output("forecast_summary.json")
    fc_df = load_csv_output("forecast_results.csv")

    if leak_sum is None:
        missing_output_notice("revenue_leakage_summary.json", "python src/run_advanced.py --phase 3")
        return

    rec = leak_sum["reconciliation"]
    conc_stats = leak_sum["customer_concentration"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_block("Gross Positive Sales", f"£{rec['gross_positive_sales_gbp']:,.0f}", "Transaction value, not profit")
    with c2:
        metric_block("Recorded Cancellations", f"£{rec['recorded_cancellations_gbp']:,.0f}", f"{rec['cancellation_share_of_gross_pct']:.2f}% of gross")
    with c3:
        metric_block("Net Transaction Value", f"£{rec['net_transaction_value_gbp']:,.0f}", f"Reconciliation diff: £{rec['reconciliation_check_diff_gbp']:.2f}")
    with c4:
        metric_block("Top 10% Customer Share", f"{conc_stats['top_10_pct_customers_share_pct']:.1f}%", f"Top 20%: {conc_stats['top_20_pct_customers_share_pct']:.1f}%")

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    section_header("01 / RECONCILIATION & CONCENTRATION", "Gross-to-net waterfall and customer spend concentration")
    w_l, w_r = st.columns([7, 5], gap="large")
    with w_l:
        st.plotly_chart(chart_waterfall_reconciliation(rec, theme_mode), use_container_width=True, key="rev_water")
    with w_r:
        if conc_df is not None and not conc_df.empty:
            st.plotly_chart(chart_concentration_curve(conc_df, theme_mode), use_container_width=True, key="rev_conc")

    if monthly_leak is not None and not monthly_leak.empty:
        section_header("02 / MONTHLY CANCELLATION TRENDS", "Recorded cancellations vs gross sales")
        t = get_tokens(theme_mode)
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=monthly_leak["YearMonth"],
                y=monthly_leak["recorded_cancellations"].abs(),
                name="Recorded Cancellations (abs GBP)",
                marker_color=t["sem_neg"],
            )
        )
        fig = _apply_editorial_layout(fig, theme_mode, "Monthly recorded cancellations (absolute GBP)", height=320)
        st.plotly_chart(fig, use_container_width=True, key="rev_canc_m")

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    section_header("03 / WEEKLY SALES FORECASTING (HISTORICAL TESTING)", "Evaluated on past weekly sales; not live retail activity", cobalt_rule=True)
    if fc_sum and fc_df is not None and not fc_df.empty:
        hw = fc_sum.get("holt_winters", {})
        bl = fc_sum.get("baseline_year_ago", {})
        test_period = human_date_range(fc_sum.get("test_start"), fc_sum.get("test_end"))
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            metric_block(
                "Best-Performing Forecasting Method",
                label_method(fc_sum.get("winner_on_mae")),
                f"Historical Testing Period: {test_period}",
            )
        with f2:
            metric_block(
                "Previous Year's Pattern Error",
                f"£{bl.get('mae_gbp', 0):,.0f}",
                f"Average weekly error | Weighted error: {bl.get('wape_pct', 0):.1f}%",
            )
        with f3:
            metric_block(
                "Seasonal Trend Forecast Error",
                f"£{hw.get('mae_gbp', 0):,.0f}",
                f"Average weekly error | Weighted error: {hw.get('wape_pct', 0):.1f}%",
            )
        with f4:
            excl = fc_sum.get("excluded_incomplete_boundary_weeks", [])
            excl_str = ", ".join(human_date(w) for w in excl) if excl else "None"
            metric_block("Incomplete Edge Weeks Excluded", f"{len(excl)}", excl_str)

        st.info(humanize_text(str(fc_sum.get("summary_note", ""))))
        st.plotly_chart(chart_forecast_holdout(fc_df, theme_mode), use_container_width=True, key="rev_fc")
        with st.expander("View Technical Forecast Metrics"):
            st.markdown(
                f"- **Previous Year's Sales Pattern:** MAE = £{bl.get('mae_gbp', 0):,.2f}, RMSE = £{bl.get('rmse_gbp', 0):,.2f}, WAPE = {bl.get('wape_pct', 0):.2f}%\n"
                f"- **Seasonal Trend Forecast (Holt-Winters):** MAE = £{hw.get('mae_gbp', 0):,.2f}, RMSE = £{hw.get('rmse_gbp', 0):,.2f}, WAPE = {hw.get('wape_pct', 0):.2f}%\n"
                f"- **Limitation:** {fc_sum.get('limitation', '')}"
            )
    else:
        missing_output_notice("forecast_summary.json", "python src/run_advanced.py --phase all --forecast")
