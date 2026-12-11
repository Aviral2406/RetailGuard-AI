"""Reusable Editorial Intelligence UI components."""

from __future__ import annotations

import html
import streamlit as st

from ui.data_loader import get_reference_date
from ui.labels import human_date


def page_header(kicker: str, title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="rg-kicker">{html.escape(kicker)}</div>', unsafe_allow_html=True)
    st.markdown(f'<h1 class="rg-page-heading">{html.escape(title)}</h1>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<p class="rg-lead">{html.escape(subtitle)}</p>', unsafe_allow_html=True)
    st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)


def section_header(kicker: str, title: str, cobalt_rule: bool = False) -> None:
    st.markdown(f'<div class="rg-kicker">{html.escape(kicker)}</div>', unsafe_allow_html=True)
    st.markdown(f'<h2 class="rg-section-heading">{html.escape(title)}</h2>', unsafe_allow_html=True)
    rule_cls = "rg-rule-cobalt" if cobalt_rule else "rg-rule"
    st.markdown(f'<hr class="{rule_cls}">', unsafe_allow_html=True)


def metric_block(label: str, value: str, sub: str = "", hero: bool = False, status_cls: str = "") -> None:
    val_cls = "rg-metric-hero" if hero else "rg-metric-std"
    extra_cls = f" {status_cls}" if status_cls else ""
    sub_html = f'<div class="rg-metric-sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(
        f'<div class="rg-metric-block">'
        f'<div class="rg-metric-label">{html.escape(label)}</div>'
        f'<div class="{val_cls}{extra_cls}">{html.escape(value)}</div>'
        f"{sub_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def missing_output_notice(missing_name: str, command: str = "python src/run_pipeline.py") -> None:
    st.warning(
        f"This analytical section is not yet available because `{missing_name}` has not been generated. "
        "Please run the data preparation pipeline to populate these results."
    )
    with st.expander("View Technical Recovery Details"):
        st.code(command, language="bash")


def top_utility_bar(page_label: str) -> None:
    """Top utility bar with breadcrumb, reference date, and return-to-home."""
    ref_date = human_date(get_reference_date())
    c1, c2, c3 = st.columns([6, 3, 2])
    with c1:
        st.markdown(
            f'<div class="rg-caption" style="padding-top:6px;">'
            f'RETAILGUARD AI &nbsp;/&nbsp; <span class="rg-accent">{html.escape(page_label.upper())}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="rg-caption" style="padding-top:6px;text-align:right;">'
            f"DATA AS OF {html.escape(ref_date.upper())}"
            f"</div>",
            unsafe_allow_html=True,
        )
    with c3:
        if st.session_state.get("page") != "Landing":
            if st.button("Editorial Home", key=f"top_home_{page_label}", use_container_width=True):
                st.session_state["page"] = "Landing"
                st.rerun()
    st.markdown('<hr class="rg-rule" style="margin:8px 0 20px 0;">', unsafe_allow_html=True)


def semantic_class_for_status(status: str) -> str:
    s = status.lower()
    if "positive" in s or "stable" in s or "healthy" in s:
        return "rg-status-pos"
    if "negative" in s or "infeasible" in s or "critical" in s or "reject" in s:
        return "rg-status-neg"
    if "risk" in s or "revise" in s or "manual" in s or "unstable" in s:
        return "rg-status-warn"
    return ""
