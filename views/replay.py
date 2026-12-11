"""04 / Historical Replay — Chronological Validation Evidence Report."""

from __future__ import annotations

import streamlit as st

from ui.charts import chart_replay_comparison
from ui.components import metric_block, missing_output_notice, page_header, section_header
from ui.data_loader import load_csv_output, load_json_output
from ui.labels import format_display_df, human_date, human_date_range, humanize_text


def render() -> None:
    theme_mode = st.session_state.get("theme", "light")
    page_header(
        "04 / HISTORICAL REPLAY",
        "Historical Accuracy Check",
        "Testing whether personalized inactivity or traditional recency better predicted which customers did not return in a past 3-month window.",
    )

    val_sum = load_json_output("validation_metrics.json")
    comp_df = load_csv_output("baseline_comparison.csv")
    replay_df = load_csv_output("historical_replay.csv")

    if val_sum is None or comp_df is None:
        missing_output_notice("validation_metrics.json / baseline_comparison.csv")
        return

    # Key Validation Metrics
    scores = val_sum.get("ranking_scores", {})
    cutoff_str = human_date(val_sum.get("historical_cutoff"))
    win_str = human_date_range(val_sum.get("historical_cutoff"), val_sum.get("validation_end"))
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_block("Historical Cutoff Date", cutoff_str, f"Testing window: {win_str}")
    with c2:
        metric_block("Eligible Customers Tested", f"{val_sum.get('eligible_for_ranking', 0):,}", f"Excluded (<3 dates): {val_sum.get('excluded_insufficient_evidence', 0):,}")
    with c3:
        rec_auc = scores.get("recency_roc_auc")
        metric_block("Traditional Recency Accuracy", f"{rec_auc:.3f}" if rec_auc is not None else "—", "ROC-AUC (higher = better ranking)")
    with c4:
        inact_auc = scores.get("inactivity_ratio_roc_auc")
        metric_block("Personalized Cycle Accuracy", f"{inact_auc:.3f}" if inact_auc is not None else "—", "ROC-AUC (higher = better ranking)")

    with st.expander("View Technical Validation Metrics"):
        st.markdown(
            f"- **Traditional Recency Average Precision:** {scores.get('recency_average_precision', 0):.4f}\n"
            f"- **Personalized Inactivity Average Precision:** {scores.get('inactivity_ratio_average_precision', 0):.4f}\n"
            f"- **Population Non-Return Rate in Testing Window:** {val_sum.get('population_non_return_rate', 0)*100:.1f}%"
        )

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    # Honest Headline
    section_header("01 / VALIDATION FINDING", "Which risk ranking method performed better?", cobalt_rule=True)
    st.info(humanize_text(str(val_sum.get("headline", "Historical replay completed."))))
    st.caption(
        "Note: Not returning within a 3-month window does not prove a customer is permanently lost. "
        "All rankings used only purchase history before the cutoff date."
    )

    # Interactive Top-K Selector
    available_ks = sorted(comp_df["actual_k"].dropna().astype(int).unique().tolist())
    sel_k = st.select_slider("Inspect Top-K Flagged Customers", options=available_ks, value=available_ks[-1], key="rep_k_slider")
    k_sub = comp_df.loc[comp_df["actual_k"] == sel_k, ["method", "precision_at_k", "recall_at_k", "lift_at_k", "true_non_return", "false_alarm_returned"]]
    st.dataframe(format_display_df(k_sub), use_container_width=True, hide_index=True)

    ch1, ch2 = st.columns(2, gap="large")
    with ch1:
        st.plotly_chart(chart_replay_comparison(comp_df, "precision_at_k", "Precision@K by ranking method", theme_mode), use_container_width=True, key="rep_prec")
    with ch2:
        st.plotly_chart(chart_replay_comparison(comp_df, "lift_at_k", "Lift@K vs population non-return rate", theme_mode), use_container_width=True, key="rep_lift")

    if replay_df is not None and not replay_df.empty:
        st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)
        section_header("02 / HISTORICAL CUSTOMER OUTCOMES", "Sample of validated customers")
        st.dataframe(format_display_df(replay_df.sort_values("PersonalizedRiskRank").head(100)), use_container_width=True, hide_index=True)
