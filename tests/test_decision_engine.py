"""SYNTHETIC unit tests for Phase 2 Decision Engine modules.

Tests Budget Optimizer, Decision Stress Testing, Discount Safety Simulator,
and Next Best Action Engine using small synthetic fixtures only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from action_engine import generate_recommended_actions
from budget_optimizer import (
    normalize_weights,
    prepare_campaign_candidates,
    run_budget_optimizer,
    score_candidates,
    select_campaign_targets,
)
from decision_stress import compute_set_overlap, run_decision_stress_test, stability_category
from discount_simulator import simulate_campaign_economics


def _synth_risk_df() -> pd.DataFrame:
    """SYNTHETIC customer risk table for testing."""
    ref = pd.Timestamp("2011-12-10")
    return pd.DataFrame(
        [
            {
                "CustomerID": 101,
                "RFMSegment": "Champions",
                "Recency": 90,
                "Frequency": 10,
                "Monetary": 5000.0,
                "AverageOrderValue": 500.0,
                "DistinctPurchaseDates": 8,
                "MedianPurchaseInterval": 25.0,
                "InactivityRatio": 3.6,
                "RiskScore": 90.0,
                "RiskCategory": "Critical",
                "EvidenceLevel": "Strong",
                "AnalysisReferenceDate": ref,
            },
            {
                "CustomerID": 102,
                "RFMSegment": "At-Risk Customers",
                "Recency": 60,
                "Frequency": 4,
                "Monetary": 1200.0,
                "AverageOrderValue": 300.0,
                "DistinctPurchaseDates": 4,
                "MedianPurchaseInterval": 24.0,
                "InactivityRatio": 2.5,
                "RiskScore": 62.5,
                "RiskCategory": "At Risk",
                "EvidenceLevel": "Moderate",
                "AnalysisReferenceDate": ref,
            },
            {
                "CustomerID": 103,
                "RFMSegment": "Inactive Customers",
                "Recency": 45,
                "Frequency": 3,
                "Monetary": 900.0,
                "AverageOrderValue": 300.0,
                "DistinctPurchaseDates": 3,
                "MedianPurchaseInterval": 20.0,
                "InactivityRatio": 2.25,
                "RiskScore": 56.25,
                "RiskCategory": "At Risk",
                "EvidenceLevel": "Limited",
                "AnalysisReferenceDate": ref,
            },
            {
                "CustomerID": 104,
                "RFMSegment": "Inactive Customers",
                "Recency": 200,
                "Frequency": 1,
                "Monetary": 2000.0,
                "AverageOrderValue": 2000.0,
                "DistinctPurchaseDates": 1,
                "MedianPurchaseInterval": None,
                "InactivityRatio": None,
                "RiskScore": None,
                "RiskCategory": "Insufficient Evidence",
                "EvidenceLevel": "Insufficient",
                "AnalysisReferenceDate": ref,
            },
            {
                "CustomerID": 105,
                "RFMSegment": "Champions",
                "Recency": 5,
                "Frequency": 12,
                "Monetary": 6000.0,
                "AverageOrderValue": 500.0,
                "DistinctPurchaseDates": 10,
                "MedianPurchaseInterval": 15.0,
                "InactivityRatio": 0.33,
                "RiskScore": 8.25,
                "RiskCategory": "Healthy",
                "EvidenceLevel": "Strong",
                "AnalysisReferenceDate": ref,
            },
        ]
    )


def test_budget_constraints_and_edge_cases():
    df = _synth_risk_df()
    cands, manual = prepare_campaign_candidates(df)
    # 101, 102, 103 are At Risk/Critical with sufficient evidence; 104 is Insufficient; 105 is Healthy
    assert set(cands["CustomerID"]) == {101, 102, 103}
    assert set(manual["CustomerID"]) == {104}

    scored = score_candidates(cands)
    # Budget 35, cost 15 -> max affordable = 2, total cost = 30 <= 35
    ranked, meta = select_campaign_targets(scored, budget_gbp=35.0, contact_cost_gbp=15.0)
    assert meta["max_affordable_customers"] == 2
    assert meta["selected_customers"] == 2
    assert meta["total_contact_cost_gbp"] <= 35.0

    # Zero budget
    _, meta_zero = select_campaign_targets(scored, budget_gbp=0.0, contact_cost_gbp=15.0)
    assert meta_zero["selected_customers"] == 0
    assert meta_zero["total_contact_cost_gbp"] == 0.0

    # Budget larger than eligible population (3 eligible, budget 10000 -> cap at 3)
    _, meta_large = select_campaign_targets(scored, budget_gbp=10000.0, contact_cost_gbp=15.0)
    assert meta_large["selected_customers"] == 3
    assert meta_large["budget_exceeds_eligible"] is True
    assert meta_large["total_contact_cost_gbp"] == 45.0

    # Empty population
    _, meta_empty = select_campaign_targets(scored.iloc[0:0], budget_gbp=500.0, contact_cost_gbp=15.0)
    assert meta_empty["selected_customers"] == 0

    # Invalid contact cost
    try:
        select_campaign_targets(scored, budget_gbp=100.0, contact_cost_gbp=0.0)
        assert False, "Expected ValueError for zero contact cost"
    except ValueError:
        pass


def test_weight_normalization_and_deterministic_ranking():
    w = normalize_weights({"inactivity": 4, "aov": 2, "monetary": 2, "frequency": 2})
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert abs(w["inactivity"] - 0.4) < 1e-9

    try:
        normalize_weights({"inactivity": -1, "aov": 1, "monetary": 1, "frequency": 1})
        assert False, "Expected ValueError for negative weight"
    except ValueError:
        pass

    res1 = run_budget_optimizer(_synth_risk_df(), budget_gbp=35.0, contact_cost_gbp=15.0, write_outputs=False)
    res2 = run_budget_optimizer(_synth_risk_df(), budget_gbp=35.0, contact_cost_gbp=15.0, write_outputs=False)
    assert list(res1["targets"]["CustomerID"]) == list(res2["targets"]["CustomerID"])


def test_decision_stress_metrics_and_missing_scenarios():
    ov = compute_set_overlap({1, 2, 3, 4}, {3, 4, 5})
    assert abs(ov["baseline_overlap"] - 0.5) < 1e-9
    assert abs(ov["jaccard_similarity"] - (2.0 / 5.0)) < 1e-9
    assert stability_category(0.80) == "Stable"
    assert stability_category(0.60) == "Moderate Stability"
    assert stability_category(0.49) == "Unstable"

    res = run_decision_stress_test(
        risk_df=_synth_risk_df(),
        valid_tx=pd.DataFrame(),
        raw_tx=pd.DataFrame(),
        budget_gbp=30.0,
        contact_cost_gbp=15.0,
        write_outputs=False,
    )
    assert res["summary"]["scenarios_evaluated"] == 4
    assert set(res["summary"]["scenarios_unavailable"]) == {"S2_alt_duplicates", "S3_net_spending", "S4_outlier_cap"}


def test_discount_simulator_math_and_edge_cases():
    sim = simulate_campaign_economics(
        budget_gbp=1000.0,
        contact_cost_gbp=10.0,
        eligible_customers=200,
        avg_order_value_gbp=100.0,
        gross_margin_rate=0.40,
        discount_rate=0.10,
        incremental_conversion_rate=0.10,
        fixed_cost_gbp=0.0,
    )
    # N=100, Buyers=10, IncSales=10*100*0.9=900, ProdCost=10*100*0.6=600, Contact=1000 -> Contrib=-700
    assert sim["targeted_customers"] == 100
    assert abs(sim["incremental_sales_gbp"] - 900.0) < 1e-6
    assert abs(sim["estimated_product_cost_gbp"] - 600.0) < 1e-6
    assert abs(sim["estimated_contribution_gbp"] - (-700.0)) < 1e-6
    assert sim["financial_safety_status"] == "Negative contribution under assumptions"
    # Break-even conv = 1000 / (100 * 30) = 1/3
    assert abs(sim["break_even_conversion_rate"] - (1.0 / 3.0)) < 1e-4

    # Discount > gross margin -> Break-even infeasible
    sim_bad_disc = simulate_campaign_economics(
        budget_gbp=1000.0,
        contact_cost_gbp=10.0,
        eligible_customers=100,
        avg_order_value_gbp=100.0,
        gross_margin_rate=0.20,
        discount_rate=0.25,
        incremental_conversion_rate=0.10,
    )
    assert sim_bad_disc["financial_safety_status"] == "Break-even infeasible"

    # Zero eligible customers
    sim_zero = simulate_campaign_economics(1000.0, 10.0, 0, 100.0, 0.3, 0.1, 0.1)
    assert sim_zero["financial_safety_status"] == "Insufficient inputs"

    # Insufficient budget
    sim_insuff = simulate_campaign_economics(5.0, 10.0, 50, 100.0, 0.3, 0.1, 0.1)
    assert sim_insuff["targeted_customers"] == 0
    assert sim_insuff["financial_safety_status"] == "Insufficient inputs"

    # Fixed cost exceeding available budget
    sim_fixed_exceed = simulate_campaign_economics(500.0, 10.0, 50, 100.0, 0.3, 0.1, 0.1, fixed_cost_gbp=600.0)
    assert sim_fixed_exceed["targeted_customers"] == 0
    assert sim_fixed_exceed["financial_safety_status"] == "Insufficient inputs"


def test_cloud_stress_features_and_timeline_loading():
    cloud_stress = ROOT / "data" / "cloud" / "stress_scenario_features.parquet"
    cloud_daily = ROOT / "data" / "cloud" / "customer_daily_purchases.parquet"
    if cloud_stress.exists():
        res = run_decision_stress_test(budget_gbp=2000.0, contact_cost_gbp=15.0, write_outputs=False, allow_cloud_cache=True)
        assert res["summary"]["scenarios_evaluated"] == 7
        assert res["summary"]["scenarios_unavailable"] == []
    if cloud_daily.exists():
        daily = pd.read_parquet(cloud_daily)
        assert {"CustomerID", "PurchaseDate", "Revenue"}.issubset(set(daily.columns))
        assert len(daily) > 0


def test_action_engine_rules_and_optional_missing():
    df = _synth_risk_df()
    neg_sim = {
        "expected_scenario": {
            "targeted_customers": 2,
            "avg_order_value_gbp": 400.0,
            "gross_margin_rate": 0.35,
            "discount_rate": 0.10,
            "incremental_conversion_rate": 0.05,
            "estimated_contribution_gbp": -250.0,
            "break_even_conversion_rate": 0.12,
            "financial_safety_status": "Negative contribution under assumptions",
        }
    }
    res = generate_recommended_actions(
        risk_df=df,
        validation_summary=None,
        budget_candidates=pd.DataFrame(),
        stability_df=pd.DataFrame(),
        simulation_summary=neg_sim,
        leakage_summary=None,
        product_cancellations=pd.DataFrame(),
        deteriorating_customers=pd.DataFrame(),
        product_bundles=pd.DataFrame(),
        forecast_summary=None,
        write_outputs=False,
    )
    actions = res["actions"]
    assert not actions.empty
    assert actions["SupportingEvidence"].notna().all()
    assert "Revise proposed campaign" in set(actions["ActionStatus"])
    assert "Monitor" in set(actions["ActionStatus"])  # Insufficient Evidence customer 104


if __name__ == "__main__":
    tests = [
        test_budget_constraints_and_edge_cases,
        test_weight_normalization_and_deterministic_ranking,
        test_decision_stress_metrics_and_missing_scenarios,
        test_discount_simulator_math_and_edge_cases,
        test_cloud_stress_features_and_timeline_loading,
        test_action_engine_rules_and_optional_missing,
    ]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("All SYNTHETIC decision engine tests passed")
