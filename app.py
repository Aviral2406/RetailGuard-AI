"""RetailGuard AI — Editorial Decision Intelligence Frontend.

Launch with:
    python -m streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.campaign_state import init_session_state  # noqa: E402
from ui.components import top_utility_bar  # noqa: E402
from ui.data_loader import get_reference_date  # noqa: E402
from ui.labels import human_date  # noqa: E402
from ui.theme import inject_theme_css, wordmark_html  # noqa: E402
from views import (  # noqa: E402
    actions,
    customers,
    data_trust,
    decision_lab,
    landing,
    methodology,
    migration,
    overview,
    products,
    replay,
    reports,
    revenue,
)

NAV_GROUPS = [
    (
        "WORKSPACE",
        [
            ("01", "Executive Overview"),
            ("02", "Data Trust Centre"),
        ],
    ),
    (
        "CUSTOMER INTELLIGENCE",
        [
            ("03", "Customer Intelligence"),
            ("04", "Historical Replay"),
            ("05", "Customer Migration"),
        ],
    ),
    (
        "BUSINESS INTELLIGENCE",
        [
            ("06", "Product Intelligence"),
            ("07", "Revenue Intelligence"),
        ],
    ),
    (
        "DECISIONS",
        [
            ("08", "Decision Lab"),
            ("09", "Action Centre"),
        ],
    ),
    (
        "RESOURCES",
        [
            ("10", "Reports Centre"),
            ("11", "Methodology"),
        ],
    ),
]

PAGE_MODULES = {
    "Landing": landing,
    "Executive Overview": overview,
    "Data Trust Centre": data_trust,
    "Customer Intelligence": customers,
    "Historical Replay": replay,
    "Customer Migration": migration,
    "Product Intelligence": products,
    "Revenue Intelligence": revenue,
    "Decision Lab": decision_lab,
    "Action Centre": actions,
    "Reports Centre": reports,
    "Methodology": methodology,
}


def _render_sidebar() -> None:
    theme_mode = st.session_state.get("theme", "light")
    active_page = st.session_state.get("page", "Landing")

    with st.sidebar:
        st.markdown(wordmark_html(theme_mode, compact=True), unsafe_allow_html=True)
        st.markdown(
            f'<div class="rg-caption" style="margin-top:6px;">DATA AS OF {human_date(get_reference_date()).upper()}</div>',
            unsafe_allow_html=True,
        )

        if st.button(
            "00  Editorial Home",
            key="nav_landing",
            type="primary" if active_page == "Landing" else "secondary",
            use_container_width=True,
        ):
            st.session_state["page"] = "Landing"
            st.rerun()

        for group_name, items in NAV_GROUPS:
            st.markdown(f'<div class="rg-toc-group">{group_name}</div>', unsafe_allow_html=True)
            for num, page_name in items:
                is_active = active_page == page_name
                is_lab = page_name == "Decision Lab"
                label = f"{num}  {page_name}" + ("  ★" if is_lab else "")
                if st.button(
                    label,
                    key=f"nav_{page_name}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["page"] = page_name
                    st.rerun()

        st.markdown('<div class="rg-toc-group">APPEARANCE</div>', unsafe_allow_html=True)
        dark_on = st.toggle("Dark Editorial Theme", value=(theme_mode == "dark"), key="theme_toggle")
        new_theme = "dark" if dark_on else "light"
        if new_theme != theme_mode:
            st.session_state["theme"] = new_theme
            st.rerun()


def main() -> None:
    favicon = ROOT / "assets" / "favicon.svg"
    st.set_page_config(
        page_title="RetailGuard AI — Retail Decision Intelligence",
        page_icon=str(favicon) if favicon.exists() else None,
        layout="wide",
        initial_sidebar_state="collapsed" if st.session_state.get("page", "Landing") == "Landing" else "expanded",
    )

    init_session_state()
    inject_theme_css(st.session_state.get("theme", "light"))
    _render_sidebar()

    active_page = st.session_state.get("page", "Landing")
    if active_page != "Landing":
        top_utility_bar(active_page)

    module = PAGE_MODULES.get(active_page, landing)
    module.render()


if __name__ == "__main__":
    main()
