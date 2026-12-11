"""Phase 2, Feature 3: Discount Safety Simulator.

Evaluates the hypothetical financial feasibility of a retention campaign under
user-supplied margin, discount, and incremental conversion assumptions.

The Online Retail II dataset does not contain product costs, gross margins, or
campaign-response outcomes. All simulation outputs are hypothetical estimates,
not verified business profit.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from budget_optimizer import DEFAULT_ASSUMPTIONS, _json_dump_strict
from retail_analysis import CHART_DIR, OUT_DIR, money

DEFAULT_SIMULATION_ASSUMPTIONS: dict[str, Any] = {
    "budget_gbp": DEFAULT_ASSUMPTIONS["budget_gbp"],
    "contact_cost_gbp": DEFAULT_ASSUMPTIONS["contact_cost_gbp"],
    "fixed_cost_gbp": 0.0,
    "gross_margin_rate": 0.35,
    "discount_rate": 0.10,
    "expected_conversion_rate": 0.08,
    "conservative_conversion_rate": 0.04,
    "optimistic_conversion_rate": 0.14,
    "assumptions_label": "HYPOTHETICAL_USER_ASSUMPTIONS",
}

MANDATORY_DISCLAIMERS = [
    "Results are hypothetical and depend entirely on user-supplied assumptions.",
    "Historical average order value is not guaranteed future order value.",
    "Gross margin rate is assumed, not measured (dataset has no product cost column).",
    "Incremental conversion rate is assumed, not predicted from campaign-response data.",
    "Discounts are assumed to apply only to incremental orders unless a separate organic-buyer discount-cost assumption is supplied.",
    "Fixed overheads and other omitted operational costs are not included.",
]


def _validate_non_negative(val: float, name: str) -> float:
    v = float(val)
    if math.isnan(v) or math.isinf(v) or v < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {val}")
    return v


def _validate_rate(val: float, name: str, allow_zero: bool = True) -> float:
    v = float(val)
    if math.isnan(v) or math.isinf(v):
        raise ValueError(f"{name} must be finite, got {val}")
    if allow_zero and (v < 0 or v > 1):
        raise ValueError(f"{name} must be between 0 and 1, got {val}")
    if not allow_zero and (v <= 0 or v > 1):
        raise ValueError(f"{name} must be in (0, 1], got {val}")
    return v


def simulate_campaign_economics(
    budget_gbp: float,
    contact_cost_gbp: float,
    eligible_customers: int,
    avg_order_value_gbp: float,
    gross_margin_rate: float,
    discount_rate: float,
    incremental_conversion_rate: float,
    fixed_cost_gbp: float = 0.0,
) -> dict[str, Any]:
    """Pure Python calculation of hypothetical retention campaign economics."""
    b = _validate_non_negative(budget_gbp, "budget_gbp")
    c = float(contact_cost_gbp)
    if math.isnan(c) or math.isinf(c) or c <= 0:
        raise ValueError(f"contact_cost_gbp must be finite and > 0, got {contact_cost_gbp}")
    fc = _validate_non_negative(fixed_cost_gbp, "fixed_cost_gbp")
    elig = int(eligible_customers)
    if elig < 0:
        raise ValueError(f"eligible_customers must be >= 0, got {eligible_customers}")
    aov = _validate_non_negative(avg_order_value_gbp, "avg_order_value_gbp")
    margin = _validate_rate(gross_margin_rate, "gross_margin_rate", allow_zero=False)
    disc = _validate_rate(discount_rate, "discount_rate", allow_zero=True)
    conv = _validate_rate(incremental_conversion_rate, "incremental_conversion_rate", allow_zero=True)

    available_var_budget = b - fc
    if available_var_budget < c or elig == 0 or b <= 0:
        n_targeted = 0
    else:
        n_targeted = min(int(math.floor(available_var_budget / c)), elig)

    buyers = n_targeted * conv
    inc_sales = buyers * aov * (1.0 - disc)
    prod_cost = buyers * aov * (1.0 - margin)
    contact_spend = n_targeted * c
    total_campaign_cost = contact_spend + (fc if n_targeted > 0 else 0.0)
    unit_contribution = aov * (margin - disc)
    contribution = inc_sales - prod_cost - contact_spend - (fc if n_targeted > 0 else 0.0)

    if n_targeted > 0 and unit_contribution > 0:
        be_conv = total_campaign_cost / (n_targeted * unit_contribution)
        be_feasible = be_conv <= 1.0
    else:
        be_conv = None
        be_feasible = False

    if buyers > 0 and aov > 0:
        max_be_disc = margin - (total_campaign_cost / (buyers * aov))
    else:
        max_be_disc = None

    # Financial Safety Status
    if elig == 0 or n_targeted == 0 or aov <= 0:
        status = "Insufficient inputs"
        if elig == 0:
            explanation = "No eligible customers available to target."
        elif available_var_budget < c:
            explanation = "Available budget after fixed cost is insufficient to contact even 1 customer."
        else:
            explanation = "Average order value must be positive to simulate campaign contribution."
    elif unit_contribution <= 0 or not be_feasible:
        status = "Break-even infeasible"
        if unit_contribution <= 0:
            explanation = (
                f"Proposed discount ({disc*100:.1f}%) meets or exceeds assumed gross margin "
                f"({margin*100:.1f}%), yielding non-positive unit contribution (£{unit_contribution:,.2f})."
            )
        else:
            explanation = (
                f"Break-even conversion rate ({be_conv*100:.1f}%) exceeds 100%, making break-even "
                "impossible under these assumptions."
            )
    elif contribution > 1e-6:
        status = "Positive contribution under assumptions"
        explanation = (
            f"Estimated contribution is £{contribution:,.2f} (hypothetical), exceeding break-even "
            f"conversion ({be_conv*100:.2f}% vs assumed {conv*100:.2f}%)."
        )
    elif abs(contribution) <= 1e-6:
        status = "Break-even under assumptions"
        explanation = "Estimated incremental contribution exactly offsets contact and fixed costs."
    else:
        status = "Negative contribution under assumptions"
        explanation = (
            f"Estimated contribution is -£{abs(contribution):,.2f}. Assumed conversion ({conv*100:.2f}%) "
            f"is below break-even ({be_conv*100:.2f}%)."
        )

    return {
        "targeted_customers": int(n_targeted),
        "eligible_customers": int(elig),
        "budget_gbp": money(b),
        "contact_cost_gbp": money(c),
        "fixed_cost_gbp": money(fc),
        "avg_order_value_gbp": money(aov),
        "gross_margin_rate": round(margin, 4),
        "discount_rate": round(disc, 4),
        "incremental_conversion_rate": round(conv, 4),
        "expected_incremental_buyers": round(buyers, 4),
        "incremental_sales_gbp": money(inc_sales),
        "estimated_product_cost_gbp": money(prod_cost),
        "contact_spend_gbp": money(contact_spend),
        "total_campaign_cost_gbp": money(total_campaign_cost),
        "unit_contribution_gbp": money(unit_contribution),
        "estimated_contribution_gbp": money(contribution),
        "break_even_conversion_rate": round(be_conv, 6) if be_conv is not None else None,
        "break_even_feasible": bool(be_feasible),
        "max_break_even_discount_rate": round(max_be_disc, 6) if max_be_disc is not None else None,
        "financial_safety_status": status,
        "status_explanation": explanation,
        "is_hypothetical": True,
    }


def build_sensitivity_grid(
    budget_gbp: float,
    contact_cost_gbp: float,
    eligible_customers: int,
    avg_order_value_gbp: float,
    gross_margin_rate: float,
    fixed_cost_gbp: float = 0.0,
    discount_rates: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35),
    conversion_rates: tuple[float, ...] = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15),
) -> pd.DataFrame:
    rows = []
    for d in discount_rates:
        for conv in conversion_rates:
            res = simulate_campaign_economics(
                budget_gbp=budget_gbp,
                contact_cost_gbp=contact_cost_gbp,
                eligible_customers=eligible_customers,
                avg_order_value_gbp=avg_order_value_gbp,
                gross_margin_rate=gross_margin_rate,
                discount_rate=d,
                incremental_conversion_rate=conv,
                fixed_cost_gbp=fixed_cost_gbp,
            )
            rows.append(res)
    return pd.DataFrame(rows)


def make_discount_chart(sensitivity_df: pd.DataFrame, gross_margin_rate: float) -> str:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for conv, part in sensitivity_df.groupby("incremental_conversion_rate"):
        part = part.sort_values("discount_rate")
        ax.plot(
            part["discount_rate"] * 100.0,
            part["estimated_contribution_gbp"],
            marker="o",
            label=f"Conv = {conv*100:.0f}%",
        )
    ax.axhline(0.0, color="black", lw=1.0, linestyle="--", label="Break-even (£0)")
    ax.axvline(gross_margin_rate * 100.0, color="red", lw=1.0, linestyle=":", label=f"Margin cap ({gross_margin_rate*100:.0f}%)")
    ax.set_title("Hypothetical campaign contribution sensitivity (not measured profit)")
    ax.set_xlabel("Proposed Discount (%)")
    ax.set_ylabel("Estimated Contribution (GBP)")
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    p = CHART_DIR / "discount_sensitivity.png"
    plt.savefig(p, dpi=120)
    plt.close()
    return str(p)


def run_discount_simulator(
    budget_summary: dict[str, Any] | None = None,
    selected_targets: pd.DataFrame | None = None,
    budget_gbp: float | None = None,
    contact_cost_gbp: float | None = None,
    eligible_customers: int | None = None,
    avg_order_value_gbp: float | None = None,
    gross_margin_rate: float = DEFAULT_SIMULATION_ASSUMPTIONS["gross_margin_rate"],
    discount_rate: float = DEFAULT_SIMULATION_ASSUMPTIONS["discount_rate"],
    expected_conversion_rate: float = DEFAULT_SIMULATION_ASSUMPTIONS["expected_conversion_rate"],
    conservative_conversion_rate: float = DEFAULT_SIMULATION_ASSUMPTIONS["conservative_conversion_rate"],
    optimistic_conversion_rate: float = DEFAULT_SIMULATION_ASSUMPTIONS["optimistic_conversion_rate"],
    fixed_cost_gbp: float = DEFAULT_SIMULATION_ASSUMPTIONS["fixed_cost_gbp"],
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Run Conservative, Expected, and Optimistic campaign simulations + sensitivity grid."""
    if budget_summary is None and (OUT_DIR / "budget_summary.json").exists():
        budget_summary = json.loads((OUT_DIR / "budget_summary.json").read_text(encoding="utf-8"))
    if selected_targets is None and (OUT_DIR / "campaign_targets.csv").exists():
        selected_targets = pd.read_csv(OUT_DIR / "campaign_targets.csv")

    if budget_gbp is None:
        budget_gbp = float(budget_summary["parameters"]["budget_gbp"]) if budget_summary else DEFAULT_SIMULATION_ASSUMPTIONS["budget_gbp"]
    if contact_cost_gbp is None:
        contact_cost_gbp = float(budget_summary["parameters"]["contact_cost_gbp"]) if budget_summary else DEFAULT_SIMULATION_ASSUMPTIONS["contact_cost_gbp"]
    if eligible_customers is None:
        eligible_customers = int(budget_summary["population"]["eligible_candidates"]) if budget_summary else (len(selected_targets) if selected_targets is not None else 0)
    if avg_order_value_gbp is None:
        if selected_targets is not None and not selected_targets.empty and "AverageOrderValue" in selected_targets.columns:
            avg_order_value_gbp = float(selected_targets["AverageOrderValue"].mean())
        elif budget_summary:
            avg_order_value_gbp = float(budget_summary["selected_portfolio_historical_stats"]["mean_aov_gbp"])
        else:
            avg_order_value_gbp = 0.0

    scenarios_cfg = [
        ("Conservative", conservative_conversion_rate),
        ("Expected", expected_conversion_rate),
        ("Optimistic", optimistic_conversion_rate),
    ]
    scenario_rows = []
    for label, conv in scenarios_cfg:
        sim = simulate_campaign_economics(
            budget_gbp=budget_gbp,
            contact_cost_gbp=contact_cost_gbp,
            eligible_customers=eligible_customers,
            avg_order_value_gbp=avg_order_value_gbp,
            gross_margin_rate=gross_margin_rate,
            discount_rate=discount_rate,
            incremental_conversion_rate=conv,
            fixed_cost_gbp=fixed_cost_gbp,
        )
        scenario_rows.append({"scenario_name": label, **sim})

    scenarios_df = pd.DataFrame(scenario_rows)
    sensitivity_df = build_sensitivity_grid(
        budget_gbp=budget_gbp,
        contact_cost_gbp=contact_cost_gbp,
        eligible_customers=eligible_customers,
        avg_order_value_gbp=avg_order_value_gbp,
        gross_margin_rate=gross_margin_rate,
        fixed_cost_gbp=fixed_cost_gbp,
    )

    chart_path = ""
    if write_outputs:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        scenarios_df.to_csv(OUT_DIR / "campaign_scenarios.csv", index=False)
        sensitivity_df.to_csv(OUT_DIR / "discount_sensitivity.csv", index=False)
        chart_path = make_discount_chart(sensitivity_df, gross_margin_rate)

    expected_sim = scenario_rows[1]
    summary = {
        "status": "completed",
        "assumptions_label": "HYPOTHETICAL_USER_ASSUMPTIONS",
        "expected_scenario": expected_sim,
        "scenarios": scenario_rows,
        "disclaimers": MANDATORY_DISCLAIMERS,
        "charts": [chart_path] if chart_path else [],
    }
    if write_outputs:
        _json_dump_strict(OUT_DIR / "campaign_simulation.json", summary)

    return {
        "summary": summary,
        "scenarios": scenarios_df,
        "sensitivity": sensitivity_df,
    }
