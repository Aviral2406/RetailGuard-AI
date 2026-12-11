"""Session state and dynamic Decision Lab recalculation manager.

Maintains a configuration fingerprint so users can adjust campaign settings
without triggering expensive recalculation on every keystroke, and clearly
tracks when dependent results (Budget Optimizer, Stress Test, Simulation,
Action Engine) are outdated vs current.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from ui.data_loader import (
    load_csv_output,
    load_json_output,
    load_valid_transactions_cached,
    processed_cache_mtime,
)

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from action_engine import generate_recommended_actions  # noqa: E402
from budget_optimizer import DEFAULT_ASSUMPTIONS, DEFAULT_WEIGHTS, run_budget_optimizer  # noqa: E402
from decision_stress import run_decision_stress_test  # noqa: E402
from discount_simulator import DEFAULT_SIMULATION_ASSUMPTIONS, run_discount_simulator  # noqa: E402


def default_campaign_config() -> dict[str, Any]:
    return {
        "budget_gbp": float(DEFAULT_ASSUMPTIONS["budget_gbp"]),
        "contact_cost_gbp": float(DEFAULT_ASSUMPTIONS["contact_cost_gbp"]),
        "fixed_cost_gbp": float(DEFAULT_SIMULATION_ASSUMPTIONS["fixed_cost_gbp"]),
        "min_inactivity_ratio": float(DEFAULT_ASSUMPTIONS["min_inactivity_ratio"]),
        "min_evidence_level": str(DEFAULT_ASSUMPTIONS["min_evidence_level"]),
        "ranking_strategy": "priority_score",
        "weights": dict(DEFAULT_WEIGHTS),
        "gross_margin_rate": float(DEFAULT_SIMULATION_ASSUMPTIONS["gross_margin_rate"]),
        "discount_rate": float(DEFAULT_SIMULATION_ASSUMPTIONS["discount_rate"]),
        "expected_conversion_rate": float(DEFAULT_SIMULATION_ASSUMPTIONS["expected_conversion_rate"]),
        "conservative_conversion_rate": float(DEFAULT_SIMULATION_ASSUMPTIONS["conservative_conversion_rate"]),
        "optimistic_conversion_rate": float(DEFAULT_SIMULATION_ASSUMPTIONS["optimistic_conversion_rate"]),
    }


def config_fingerprint(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def init_session_state() -> None:
    if "page" not in st.session_state:
        st.session_state["page"] = "Landing"
    if "theme" not in st.session_state:
        st.session_state["theme"] = "light"
    if "draft_config" not in st.session_state:
        st.session_state["draft_config"] = default_campaign_config()
    if "applied_config" not in st.session_state:
        st.session_state["applied_config"] = default_campaign_config()
    if "applied_fingerprint" not in st.session_state:
        st.session_state["applied_fingerprint"] = config_fingerprint(st.session_state["applied_config"])
    if "selected_customer_id" not in st.session_state:
        st.session_state["selected_customer_id"] = None

    # Pre-seed results from disk outputs on initial load (matches default config)
    if "budget_result" not in st.session_state:
        b_sum = load_json_output("budget_summary.json")
        b_cand = load_csv_output("budget_candidates.csv")
        b_targ = load_csv_output("campaign_targets.csv")
        b_comp = load_csv_output("targeting_strategy_comparison.csv")
        if b_sum is not None and b_cand is not None:
            st.session_state["budget_result"] = {
                "summary": b_sum,
                "candidates": b_cand,
                "targets": b_targ if b_targ is not None else pd.DataFrame(),
                "comparison": b_comp if b_comp is not None else pd.DataFrame(),
                "fingerprint": st.session_state["applied_fingerprint"],
            }
        else:
            st.session_state["budget_result"] = None

    if "stress_result" not in st.session_state:
        s_sum = load_json_output("stress_test_summary.json")
        s_comp = load_csv_output("stress_scenario_comparison.csv")
        s_stab = load_csv_output("customer_selection_stability.csv")
        s_targ = load_csv_output("stable_campaign_targets.csv")
        if s_sum is not None and s_comp is not None:
            st.session_state["stress_result"] = {
                "summary": s_sum,
                "scenario_comparison": s_comp,
                "stability": s_stab if s_stab is not None else pd.DataFrame(),
                "stable_targets": s_targ if s_targ is not None else pd.DataFrame(),
                "fingerprint": st.session_state["applied_fingerprint"],
            }
        else:
            st.session_state["stress_result"] = None

    if "sim_result" not in st.session_state:
        d_sum = load_json_output("campaign_simulation.json")
        d_scen = load_csv_output("campaign_scenarios.csv")
        d_sens = load_csv_output("discount_sensitivity.csv")
        if d_sum is not None and d_scen is not None:
            st.session_state["sim_result"] = {
                "summary": d_sum,
                "scenarios": d_scen,
                "sensitivity": d_sens if d_sens is not None else pd.DataFrame(),
                "fingerprint": st.session_state["applied_fingerprint"],
            }
        else:
            st.session_state["sim_result"] = None

    if "action_result" not in st.session_state:
        a_sum = load_json_output("action_summary.json")
        a_df = load_csv_output("recommended_actions.csv")
        if a_sum is not None and a_df is not None:
            st.session_state["action_result"] = {
                "summary": a_sum,
                "actions": a_df,
                "fingerprint": st.session_state["applied_fingerprint"],
            }
        else:
            st.session_state["action_result"] = None


def is_result_current(result_key: str) -> bool:
    res = st.session_state.get(result_key)
    if not res:
        return False
    return res.get("fingerprint") == st.session_state.get("applied_fingerprint")


def apply_campaign_settings(cfg: dict[str, Any]) -> None:
    """Apply new campaign settings and dynamically run Budget Optimizer, Discount Simulator, and Action Engine."""
    risk_df = load_csv_output("customer_risk.csv")
    val_sum = load_json_output("validation_metrics.json")
    if risk_df is None:
        raise FileNotFoundError("customer_risk.csv not found. Run `python src/run_pipeline.py` first.")

    fp = config_fingerprint(cfg)
    st.session_state["applied_config"] = dict(cfg)
    st.session_state["applied_fingerprint"] = fp

    effective_var_budget = max(0.0, float(cfg["budget_gbp"]) - float(cfg.get("fixed_cost_gbp", 0.0)))
    b_res = run_budget_optimizer(
        risk_df=risk_df,
        validation_summary=val_sum,
        budget_gbp=effective_var_budget,
        contact_cost_gbp=cfg["contact_cost_gbp"],
        min_inactivity_ratio=cfg["min_inactivity_ratio"],
        min_evidence_level=cfg["min_evidence_level"],
        weights=cfg["weights"],
        ranking_strategy=cfg["ranking_strategy"],
        write_outputs=False,
    )
    b_res["fingerprint"] = fp
    st.session_state["budget_result"] = b_res

    d_res = run_discount_simulator(
        budget_summary=b_res["summary"],
        selected_targets=b_res["targets"],
        budget_gbp=cfg["budget_gbp"],
        contact_cost_gbp=cfg["contact_cost_gbp"],
        eligible_customers=b_res["summary"]["population"]["eligible_candidates"],
        gross_margin_rate=cfg["gross_margin_rate"],
        discount_rate=cfg["discount_rate"],
        expected_conversion_rate=cfg["expected_conversion_rate"],
        conservative_conversion_rate=cfg["conservative_conversion_rate"],
        optimistic_conversion_rate=cfg["optimistic_conversion_rate"],
        fixed_cost_gbp=cfg["fixed_cost_gbp"],
        write_outputs=False,
    )
    d_res["fingerprint"] = fp
    st.session_state["sim_result"] = d_res

    refresh_actions_from_state()


def run_stress_test_for_applied() -> None:
    """Run Decision Stress Testing for the currently applied campaign budget & contact cost."""
    risk_df = load_csv_output("customer_risk.csv")
    if risk_df is None:
        raise FileNotFoundError("customer_risk.csv not found.")
    cfg = st.session_state["applied_config"]
    fp = st.session_state["applied_fingerprint"]
    valid_tx = load_valid_transactions_cached(processed_cache_mtime())
    effective_var_budget = max(0.0, float(cfg["budget_gbp"]) - float(cfg.get("fixed_cost_gbp", 0.0)))
    use_cloud = (ROOT / "data" / "cloud" / "stress_scenario_features.parquet").exists()
    if use_cloud:
        s_res = run_decision_stress_test(
            risk_df=risk_df,
            valid_tx=None,
            raw_tx=None,
            budget_gbp=effective_var_budget,
            contact_cost_gbp=cfg["contact_cost_gbp"],
            write_outputs=False,
        )
    else:
        valid_tx = load_valid_transactions_cached(processed_cache_mtime())
        s_res = run_decision_stress_test(
            risk_df=risk_df,
            valid_tx=valid_tx if valid_tx is not None else pd.DataFrame(),
            raw_tx=pd.DataFrame() if valid_tx is None else None,
            budget_gbp=effective_var_budget,
            contact_cost_gbp=cfg["contact_cost_gbp"],
            write_outputs=False,
        )
    s_res["fingerprint"] = fp
    st.session_state["stress_result"] = s_res
    refresh_actions_from_state()


def refresh_actions_from_state() -> None:
    """Regenerate Action Engine recommendations using current session-state results."""
    risk_df = load_csv_output("customer_risk.csv")
    if risk_df is None:
        return
    fp = st.session_state["applied_fingerprint"]
    b_res = st.session_state.get("budget_result")
    s_res = st.session_state.get("stress_result")
    d_res = st.session_state.get("sim_result")

    # Only pass stress stability if it matches the current applied fingerprint
    stab_df = (
        s_res["stability"]
        if (s_res is not None and s_res.get("fingerprint") == fp)
        else pd.DataFrame()
    )

    a_res = generate_recommended_actions(
        risk_df=risk_df,
        validation_summary=load_json_output("validation_metrics.json"),
        budget_candidates=b_res["candidates"] if b_res else None,
        stability_df=stab_df,
        simulation_summary=d_res["summary"] if d_res else None,
        leakage_summary=load_json_output("revenue_leakage_summary.json"),
        product_cancellations=load_csv_output("product_cancellation_analysis.csv"),
        deteriorating_customers=load_csv_output("deteriorating_customers.csv"),
        product_bundles=load_csv_output("product_bundles.csv"),
        forecast_summary=load_json_output("forecast_summary.json") or load_json_output("forecast_optional.json"),
        write_outputs=False,
    )
    a_res["fingerprint"] = fp
    st.session_state["action_result"] = a_res
