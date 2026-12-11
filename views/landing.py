"""Editorial magazine-cover Landing Page for RetailGuard AI."""

from __future__ import annotations

import streamlit as st

from ui.charts import chart_monthly_revenue
from ui.components import metric_block, section_header
from ui.data_loader import load_csv_output, load_json_output
from ui.labels import humanize_text
from ui.theme import svg_mark, wordmark_html


def render() -> None:
    theme_mode = st.session_state.get("theme", "light")
    dq = load_json_output("data_quality.json") or {}
    bm = load_json_output("business_metrics.json") or {}
    monthly = load_csv_output("monthly_revenue.csv")
    stress_sum = load_json_output("stress_test_summary.json") or {}
    action_sum = load_json_output("action_summary.json") or {}
    val_sum = load_json_output("validation_metrics.json") or {}

    # Section A — Masthead
    m1, m2, m3, m4, m5 = st.columns([4, 1.5, 1.5, 1.5, 2])
    with m1:
        st.markdown(wordmark_html(theme_mode, compact=False), unsafe_allow_html=True)
    with m2:
        if st.button("Overview", key="mh_overview", use_container_width=True):
            st.session_state["page"] = "Executive Overview"
            st.rerun()
    with m3:
        if st.button("Decision Lab", key="mh_lab", use_container_width=True):
            st.session_state["page"] = "Decision Lab"
            st.rerun()
    with m4:
        if st.button("Methodology", key="mh_meth", use_container_width=True):
            st.session_state["page"] = "Methodology"
            st.rerun()
    with m5:
        if st.button("Enter Workspace", type="primary", key="mh_enter", use_container_width=True):
            st.session_state["page"] = "Executive Overview"
            st.rerun()
    st.markdown('<hr class="rg-rule" style="margin:12px 0 32px 0;">', unsafe_allow_html=True)

    # Section B — Asymmetric Hero
    hero_l, hero_r = st.columns([7, 5], gap="large")
    with hero_l:
        st.markdown('<div class="rg-kicker">01 / RETAIL DECISION INTELLIGENCE</div>', unsafe_allow_html=True)
        st.markdown(
            '<h1 class="rg-landing-headline">Better decisions<br>begin with<br>better evidence.</h1>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="rg-lead">RetailGuard AI transforms transaction histories into customer intelligence, '
            "validated targeting strategies, assumption stress tests, and financially grounded retention actions.</p>",
            unsafe_allow_html=True,
        )
        b1, b2, _ = st.columns([2.2, 2.2, 3])
        with b1:
            if st.button("Enter Workspace", type="primary", key="hero_enter", use_container_width=True):
                st.session_state["page"] = "Executive Overview"
                st.rerun()
        with b2:
            if st.button("Explore Methodology", key="hero_meth", use_container_width=True):
                st.session_state["page"] = "Methodology"
                st.rerun()

    with hero_r:
        st.markdown(
            f'<div class="rg-editorial-panel">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
            f'<span class="rg-kicker" style="margin:0;">EVIDENCE SNAPSHOT</span>'
            f'{svg_mark(theme_mode, size=22)}'
            f"</div>",
            unsafe_allow_html=True,
        )
        net_val = bm.get("net_transaction_value")
        metric_block(
            "Net Transaction Value (Validated)",
            f"£{net_val:,.0f}" if net_val is not None else "Run pipeline",
            humanize_text(val_sum.get("headline", "Chronological historical replay & RFM segmentation ready.")),
            hero=True,
        )
        if monthly is not None and not monthly.empty:
            st.plotly_chart(chart_monthly_revenue(monthly, theme_mode), use_container_width=True, key="hero_rev_chart")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    # Section C — Data in Numbers (Horizontal Editorial Strip)
    st.markdown('<div class="rg-kicker">02 / DATA IN NUMBERS</div>', unsafe_allow_html=True)
    n1, n2, n3, n4, n5 = st.columns(5)
    with n1:
        vr = dq.get("valid_records")
        metric_block("Valid Records", f"{vr:,}" if vr is not None else "Pending", "After exact dedup")
    with n2:
        nv = bm.get("net_transaction_value")
        metric_block("Net Transaction Value", f"£{nv/1e6:.2f}M" if nv is not None else "Pending", "Signed valid lines")
    with n3:
        nc = bm.get("total_identified_customers")
        metric_block("Identified Customers", f"{nc:,}" if nc is not None else "Pending", "RFM & risk cohort")
    with n4:
        se = stress_sum.get("scenarios_evaluated")
        metric_block("Stress Scenarios", f"{se}" if se is not None else "Pending", "Cleaning & weight checks")
    with n5:
        ra = action_sum.get("total_recommendations")
        metric_block("Action Rules Fired", f"{ra}" if ra is not None else "Pending", "Traceable decisions")

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    # Section D — The Business Problem
    prob_l, prob_r = st.columns([5, 7], gap="large")
    with prob_l:
        section_header("03 / THE BUSINESS PROBLEM", "Knowing which customers are inactive is not enough.")
    with prob_r:
        st.markdown(
            '<p class="rg-lead">A simple churn list hides four operational risks that determine whether a '
            "retention campaign creates value or wastes budget:</p>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "- **Who deserves limited budget** — balancing inactivity severity against historical order value and frequency.\n"
            "- **Whether the risk ranker holds up historically** — testing personalized purchase-cycle ratios against traditional recency.\n"
            "- **Whether targets flip under reasonable assumptions** — stress-testing duplicate rules, net vs gross spend, outlier caps, and weights.\n"
            "- **Whether the offer can break even** — simulating margin, discount, and conversion assumptions before spending."
        )

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    # Section E — The Decision Method
    section_header("04 / THE DECISION METHOD", "Understand → Validate → Prioritize → Stress-test → Simulate → Act", cobalt_rule=True)
    steps = [
        ("01", "Understand", "Clean 1M+ transaction lines, separate gross sales from cancellations, and cluster RFM behavior locally."),
        ("02", "Validate", "Replay historical cutoffs to test whether personalized inactivity beats traditional recency."),
        ("03", "Prioritize", "Rank At Risk and Critical customers with sufficient history under a strict GBP contact budget."),
        ("04", "Stress-test", "Challenge target lists across 7 data-cleaning, outlier, weight, and eligibility scenarios."),
        ("05", "Simulate", "Evaluate hypothetical contribution and break-even conversion before approving discounts."),
        ("06", "Act", "Convert evidence, stability, and economics into auditable review, revise, or reject actions."),
    ]
    cols = st.columns(6)
    for col, (num, title, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f'<div class="rg-workflow-step">'
                f'<div class="rg-workflow-num">{num}</div>'
                f'<div style="font-family:var(--rg-font-display);font-size:22px;font-weight:700;margin:4px 0;">{title}</div>'
                f'<div class="rg-body" style="font-size:13px;">{desc}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    # Section F — Platform Capabilities (Editorial Index)
    section_header("05 / PLATFORM CAPABILITIES", "One connected analytical publication")
    cap_rows = [
        ("Data Trust Centre", "Mutually exclusive gross-to-net reconciliation, duplicate audit, and missing CustomerID separation.", "Data Trust Centre"),
        ("Customer Intelligence", "Local K-Means RFM segmentation paired with personalized purchase-cycle risk and evidence tiers.", "Customer Intelligence"),
        ("Historical Replay", "Leakage-free chronological validation comparing personalized inactivity, recency, and random selection.", "Historical Replay"),
        ("Decision Lab", "Interactive 5-stage campaign workbench combining budget optimization, stress testing, and discount safety.", "Decision Lab"),
        ("Business Intelligence", "Revenue leakage detection, comparable-window customer migration, market basket rules, and weekly forecast.", "Revenue Intelligence"),
    ]
    for idx, (name, desc, target_page) in enumerate(cap_rows, start=1):
        c_l, c_m, c_r = st.columns([3, 7, 2])
        with c_l:
            st.markdown(f"**0{idx} / {name}**")
        with c_m:
            st.markdown(f'<span class="rg-body">{desc}</span>', unsafe_allow_html=True)
        with c_r:
            if st.button("Open", key=f"cap_{idx}", use_container_width=True):
                st.session_state["page"] = target_page
                st.rerun()

    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)

    # Section G & H — Trust & Final Entry
    t_l, t_r = st.columns([7, 5], gap="large")
    with t_l:
        section_header("06 / TRUST & METHODOLOGY", "Transparent heuristics, local ML, honest limitations")
        st.markdown(
            "- **Dataset:** UCI Online Retail II workbook (`2009-12-01` to `2011-12-09`).\n"
            "- **Local ML Only:** StandardScaler + K-Means and Holt-Winters run locally; zero external AI/ML APIs.\n"
            "- **No Fabricated Causality:** Risk scores are heuristics (not churn probabilities); financial simulations use explicitly labelled hypothetical user assumptions."
        )
    with t_r:
        st.markdown('<div class="rg-kicker">07 / READY TO ANALYZE</div>', unsafe_allow_html=True)
        st.markdown('<h2 class="rg-page-heading">Turn evidence into action.</h2>', unsafe_allow_html=True)
        if st.button("Open Workspace", type="primary", key="footer_open_ws", use_container_width=True):
            st.session_state["page"] = "Executive Overview"
            st.rerun()
