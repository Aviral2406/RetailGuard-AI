"""Automated Streamlit AppTest verification for RetailGuard AI frontend."""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.report_builder import build_decision_report_markdown  # noqa: E402

ALL_PAGES = [
    "Executive Overview",
    "Data Trust Centre",
    "Customer Intelligence",
    "Historical Replay",
    "Customer Migration",
    "Product Intelligence",
    "Revenue Intelligence",
    "Decision Lab",
    "Action Centre",
    "Reports Centre",
    "Methodology",
]


def test_app_startup_and_all_pages():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Landing page exception: {at.exception}"
    assert at.session_state["page"] == "Landing"

    for page_name in ALL_PAGES:
        btn = next(b for b in at.button if b.key == f"nav_{page_name}")
        btn.click().run()
        assert not at.exception, f"Exception on {page_name}: {at.exception}"
        assert at.session_state["page"] == page_name


def test_decision_lab_dynamic_recalculation_and_stress():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    next(b for b in at.button if b.key == "nav_Decision Lab").click().run()
    assert not at.exception

    # Change budget=2000, cost=20, margin=45%, discount=5%, conversion=15%
    next(n for n in at.number_input if n.key == "dl_budget").set_value(2000.0)
    next(n for n in at.number_input if n.key == "dl_cost").set_value(20.0)
    next(s for s in at.selectbox if s.key == "dl_strat").set_value("recency")
    next(s for s in at.slider if s.key == "dl_margin").set_value(45)
    next(s for s in at.slider if s.key == "dl_disc").set_value(5)
    next(s for s in at.slider if s.key == "dl_conv").set_value(15)
    at.run()

    next(b for b in at.button if b.key == "dl_apply").click().run()
    assert not at.exception

    b_res = at.session_state["budget_result"]
    assert b_res["summary"]["population"]["max_affordable_customers"] == 100
    assert b_res["summary"]["population"]["selected_customers"] == 100
    assert b_res["summary"]["parameters"]["ranking_strategy"] == "recency"

    d_res = at.session_state["sim_result"]
    exp = d_res["summary"]["expected_scenario"]
    assert exp["targeted_customers"] == 100
    assert exp["estimated_contribution_gbp"] > 0
    assert exp["financial_safety_status"] == "Positive contribution under assumptions"

    # Run stress test for applied settings
    next(b for b in at.button if b.key == "dl_run_stress").click().run()
    assert not at.exception
    s_res = at.session_state["stress_result"]
    assert s_res["fingerprint"] == at.session_state["applied_fingerprint"]
    assert s_res["summary"]["baseline_selected_count"] == 100

    # Verify report reflects updated configuration
    md = build_decision_report_markdown(
        at.session_state["applied_config"],
        b_res,
        s_res,
        d_res,
        at.session_state["action_result"],
    )
    assert "£2,000.00" in md
    assert "Positive contribution under assumptions" in md


def test_theme_toggle():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    assert at.session_state["theme"] == "light"
    next(t for t in at.toggle if t.key == "theme_toggle").set_value(True).run()
    assert not at.exception
    assert at.session_state["theme"] == "dark"


def test_stale_stress_invalidation_and_session_isolation():
    # Session 1 applies budget=1500; Session 2 stays at default 5000
    at1 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at2 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at1.run()
    at2.run()

    next(b for b in at1.button if b.key == "nav_Decision Lab").click().run()
    next(n for n in at1.number_input if n.key == "dl_budget").set_value(1500.0)
    at1.run()
    next(b for b in at1.button if b.key == "dl_apply").click().run()

    # Session 1 stress result is now stale (fingerprint mismatch)
    assert at1.session_state["stress_result"]["fingerprint"] != at1.session_state["applied_fingerprint"]
    # Session 2 remains isolated at default 5000.0
    assert at2.session_state["applied_config"]["budget_gbp"] == 5000.0
    assert at1.session_state["applied_config"]["budget_gbp"] == 1500.0


def test_startup_without_excel_loading():
    import pandas as pd

    orig_read_excel = pd.read_excel

    def _forbid_excel(*args, **kwargs):
        raise AssertionError("pd.read_excel must not be called on UI startup")

    pd.read_excel = _forbid_excel
    try:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
        at.run()
        assert not at.exception
    finally:
        pd.read_excel = orig_read_excel


def test_human_readable_terminology():
    from ui.labels import human_date, human_date_range, label_method, label_scenario

    assert human_date("2011-08-16") == "16 August 2011"
    assert human_date_range("2011-08-16", "2011-11-29") == "16 August – 29 November 2011"
    assert label_method("baseline_year_ago") == "Previous Year's Sales Pattern"
    assert label_scenario("S7_stricter_thresholds") == "Stricter Customer Eligibility"

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    next(b for b in at.button if b.key == "nav_Revenue Intelligence").click().run()
    assert not at.exception
    rendered_md = " ".join(m.value for m in at.markdown)
    assert "baseline_year_ago" not in rendered_md
    assert "Previous Year's Sales Pattern" in rendered_md


def test_fixed_cost_consistency_and_no_deprecated_width():
    # Ensure no deprecated use_container_width remains in frontend
    for p in [ROOT / "app.py", *list((ROOT / "ui").glob("*.py")), *list((ROOT / "views").glob("*.py"))]:
        assert "use_container_width" not in p.read_text(encoding="utf-8"), f"Deprecated use_container_width in {p}"

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    next(b for b in at.button if b.key == "nav_Decision Lab").click().run()
    next(n for n in at.number_input if n.key == "dl_budget").set_value(1000.0)
    next(n for n in at.number_input if n.key == "dl_fixed").set_value(1200.0)
    at.run()
    next(b for b in at.button if b.key == "dl_apply").click().run()
    assert not at.exception
    assert at.session_state["budget_result"]["summary"]["population"]["selected_customers"] == 0
    assert at.session_state["sim_result"]["summary"]["expected_scenario"]["targeted_customers"] == 0
    assert at.session_state["sim_result"]["summary"]["expected_scenario"]["financial_safety_status"] == "Insufficient inputs"


if __name__ == "__main__":
    tests = [
        test_app_startup_and_all_pages,
        test_decision_lab_dynamic_recalculation_and_stress,
        test_theme_toggle,
        test_stale_stress_invalidation_and_session_isolation,
        test_startup_without_excel_loading,
        test_human_readable_terminology,
        test_fixed_cost_consistency_and_no_deprecated_width,
    ]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("All frontend AppTest checks passed")
