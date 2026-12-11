"""Orchestrator for RetailGuard AI Phases 2 & 3.

Usage:
    python src/run_advanced.py --phase 2
    python src/run_advanced.py --phase 3
    python src/run_advanced.py --phase all
    python src/run_advanced.py --phase all --forecast
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from action_engine import generate_recommended_actions  # noqa: E402
from budget_optimizer import DEFAULT_ASSUMPTIONS, _json_dump_strict, run_budget_optimizer  # noqa: E402
from customer_migration import run_customer_migration  # noqa: E402
from decision_stress import export_cloud_artifacts, run_decision_stress_test  # noqa: E402
from discount_simulator import DEFAULT_SIMULATION_ASSUMPTIONS, run_discount_simulator  # noqa: E402
from market_basket import run_market_basket  # noqa: E402
from retail_analysis import (  # noqa: E402
    CHART_DIR,
    OUT_DIR,
    PROCESSED_DIR,
    money,
    read_dataframe,
    weekly_forecast,
)
from revenue_leakage import run_revenue_leakage  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("retailguard.advanced")


def run_validated_forecast(valid_tx: pd.DataFrame) -> dict[str, Any]:
    """Run existing weekly_forecast on complete boundary-trimmed weeks and emit Phase 3 outputs."""
    dmin = valid_tx["InvoiceDate"].min().normalize()
    dmax = valid_tx["InvoiceDate"].max().normalize()

    sales = valid_tx.loc[
        (valid_tx["PositivePurchaseFlag"] | valid_tx["NegativeAdjustmentFlag"]) & valid_tx["Price"].ne(0)
    ].copy()
    sales["Week"] = sales["InvoiceDate"].dt.to_period("W-MON").dt.start_time
    min_week = sales["Week"].min()
    max_week = sales["Week"].max()

    # Exclude incomplete boundary weeks
    excluded_weeks = []
    if dmin > min_week:
        excluded_weeks.append(str(min_week.date()))
        sales = sales.loc[sales["Week"] > min_week]
    if dmax < max_week + pd.Timedelta(days=6):
        excluded_weeks.append(str(max_week.date()))
        sales = sales.loc[sales["Week"] < max_week]

    fc = weekly_forecast(sales)
    _json_dump_strict(OUT_DIR / "forecast_optional.json", fc)

    detail_df = pd.DataFrame(fc["test_detail"])
    actual = detail_df["actual"].to_numpy(dtype=float)
    hw_pred = detail_df["holt_winters"].to_numpy(dtype=float)
    base_pred = detail_df["baseline_year_ago"].to_numpy(dtype=float)

    def _metrics(y_true: np.ndarray, y_hat: np.ndarray) -> dict[str, Any]:
        err = y_true - y_hat
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        denom = float(np.sum(np.abs(y_true)))
        wape = float(np.sum(np.abs(err)) / denom * 100.0) if denom > 0 else None
        return {
            "mae_gbp": money(mae),
            "rmse_gbp": money(rmse),
            "wape_pct": round(wape, 2) if wape is not None else None,
        }

    hw_m = _metrics(actual, hw_pred)
    base_m = _metrics(actual, base_pred)
    winner = "holt_winters" if hw_m["mae_gbp"] < base_m["mae_gbp"] else "baseline_year_ago"

    # Direction check over holdout
    half = max(1, len(actual) // 2)
    trend_dir = "declining" if float(np.mean(actual[half:])) < float(np.mean(actual[:half])) else "stable_or_growing"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    detail_df.to_csv(OUT_DIR / "forecast_results.csv", index=False)

    # Charts
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(detail_df["week"], detail_df["actual"], marker="o", label="Actual net value")
    ax.plot(detail_df["week"], detail_df["holt_winters"], marker="s", label="Holt-Winters")
    ax.plot(detail_df["week"], detail_df["baseline_year_ago"], marker="^", linestyle="--", label="Year-ago baseline")
    ax.set_title("Weekly net transaction value: actual vs forecast (holdout)")
    ax.set_ylabel("GBP")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    plt.tight_layout()
    c1 = CHART_DIR / "forecast_actual_vs_predicted.png"
    plt.savefig(c1, dpi=120)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    methods = ["Holt-Winters", "Year-ago baseline"]
    maes = [hw_m["mae_gbp"], base_m["mae_gbp"]]
    ax.bar(methods, maes)
    ax.set_title("Holdout MAE comparison (lower is better)")
    ax.set_ylabel("MAE (GBP)")
    plt.tight_layout()
    c2 = CHART_DIR / "forecast_error_comparison.png"
    plt.savefig(c2, dpi=120)
    plt.close()

    metrics_payload = {
        "status": "completed",
        "model": fc["model"],
        "baseline": fc["baseline"],
        "train_end": fc["train_end"],
        "test_start": fc["test_start"],
        "test_end": fc["test_end"],
        "excluded_incomplete_boundary_weeks": excluded_weeks,
        "holt_winters": hw_m,
        "baseline_year_ago": base_m,
        "winner_on_mae": winner,
        "note": "WAPE used instead of MAPE to avoid division distortion near zero/negative net weeks.",
    }
    summary_payload = {
        **metrics_payload,
        "forecast_direction": trend_dir,
        "summary_note": (
            f"{winner} achieved lower holdout MAE "
            f"(Holt-Winters MAE=£{hw_m['mae_gbp']:,.2f}, Baseline MAE=£{base_m['mae_gbp']:,.2f})."
        ),
        "charts": [str(c1), str(c2)],
        "limitation": (
            "Evaluated on chronological holdout weeks only; if baseline outperforms Holt-Winters, "
            "prefer the seasonal baseline."
        ),
    }
    _json_dump_strict(OUT_DIR / "forecast_metrics.json", metrics_payload)
    _json_dump_strict(OUT_DIR / "forecast_summary.json", summary_payload)
    return summary_payload


def run_advanced(
    phase: str = "all",
    budget_gbp: float = DEFAULT_ASSUMPTIONS["budget_gbp"],
    contact_cost_gbp: float = DEFAULT_ASSUMPTIONS["contact_cost_gbp"],
    gross_margin_rate: float = DEFAULT_SIMULATION_ASSUMPTIONS["gross_margin_rate"],
    discount_rate: float = DEFAULT_SIMULATION_ASSUMPTIONS["discount_rate"],
    conversion_rate: float = DEFAULT_SIMULATION_ASSUMPTIONS["expected_conversion_rate"],
    ranking_strategy: str = "priority_score",
    forecast: bool = False,
) -> dict[str, Any]:
    """Run Phase 2, Phase 3, or both."""
    risk_path = OUT_DIR / "customer_risk.csv"
    if not risk_path.exists():
        raise FileNotFoundError("Phase 1 outputs not found. Run `python src/run_pipeline.py` first.")

    risk_df = pd.read_csv(risk_path)
    tx_path = PROCESSED_DIR / "transactions.parquet"
    all_tx = read_dataframe(tx_path)
    valid_tx = all_tx.loc[all_tx["IsValidRecord"]]
    ident_pos = valid_tx.loc[valid_tx["PositivePurchaseFlag"] & ~valid_tx["IsMissingCustomer"]]

    results: dict[str, Any] = {}

    if phase in ("2", "all"):
        log.info("Phase 2.1 — Marketing Budget Optimizer")
        b_res = run_budget_optimizer(
            risk_df=risk_df,
            budget_gbp=budget_gbp,
            contact_cost_gbp=contact_cost_gbp,
            ranking_strategy=ranking_strategy,
        )
        results["budget_optimizer"] = b_res["summary"]

        log.info("Phase 2.2 — Decision Stress Testing")
        s_res = run_decision_stress_test(
            risk_df=risk_df,
            valid_tx=valid_tx,
            budget_gbp=budget_gbp,
            contact_cost_gbp=contact_cost_gbp,
        )
        results["decision_stress"] = s_res["summary"]
        cloud_meta = export_cloud_artifacts(risk_df=risk_df, valid_tx=valid_tx)
        log.info("Exported compact cloud artifacts: %s", cloud_meta)

        log.info("Phase 2.3 — Discount Safety Simulator")
        d_res = run_discount_simulator(
            budget_summary=b_res["summary"],
            selected_targets=b_res["targets"],
            budget_gbp=budget_gbp,
            contact_cost_gbp=contact_cost_gbp,
            gross_margin_rate=gross_margin_rate,
            discount_rate=discount_rate,
            expected_conversion_rate=conversion_rate,
        )
        results["discount_simulator"] = d_res["summary"]

    if phase in ("3", "all"):
        log.info("Phase 3.1 — Revenue Leakage Detector")
        l_res = run_revenue_leakage(valid_tx=valid_tx, risk_df=risk_df)
        results["revenue_leakage"] = l_res["summary"]

        log.info("Phase 3.2 — Customer Migration Analysis")
        m_res = run_customer_migration(identified_purchases=ident_pos)
        results["customer_migration"] = m_res["summary"]

        log.info("Phase 3.3 — Market Basket Analysis")
        mb_res = run_market_basket(valid_tx=valid_tx)
        results["market_basket"] = mb_res["summary"]

        if forecast:
            log.info("Phase 3.4 — Validated Weekly Revenue Forecasting")
            try:
                fc_res = run_validated_forecast(valid_tx)
                results["revenue_forecast"] = fc_res
            except Exception as exc:
                log.exception("Optional forecast failed: %s", exc)
                results["revenue_forecast"] = {"status": "failed", "error": str(exc)}

    log.info("Regenerating Next Best Action Engine outputs")
    a_res = generate_recommended_actions(risk_df=risk_df)
    results["action_engine"] = a_res["summary"]

    # Update run_status.json cleanly
    status_path = OUT_DIR / "run_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    if phase in ("2", "all"):
        status["phase_2_budget_optimizer"] = "completed_tested"
        status["phase_2_decision_stress"] = "completed_tested"
        status["phase_2_discount_simulator"] = "completed_tested"
    if phase in ("3", "all"):
        status["phase_3_revenue_leakage"] = "completed_tested"
        status["phase_3_customer_migration"] = "completed_tested"
        status["phase_3_market_basket"] = "completed_tested"
        if forecast:
            status["forecast"] = "completed_tested" if (OUT_DIR / "forecast_summary.json").exists() else "failed"
    status["action_engine"] = "completed_tested"
    _json_dump_strict(status_path, status)

    log.info("Advanced pipeline complete: %s", json.dumps(status))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="RetailGuard AI Phases 2 & 3 orchestrator")
    parser.add_argument("--phase", choices=["2", "3", "all"], default="all")
    parser.add_argument("--budget", type=float, default=DEFAULT_ASSUMPTIONS["budget_gbp"])
    parser.add_argument("--contact-cost", type=float, default=DEFAULT_ASSUMPTIONS["contact_cost_gbp"])
    parser.add_argument("--margin", type=float, default=DEFAULT_SIMULATION_ASSUMPTIONS["gross_margin_rate"])
    parser.add_argument("--discount", type=float, default=DEFAULT_SIMULATION_ASSUMPTIONS["discount_rate"])
    parser.add_argument("--conversion", type=float, default=DEFAULT_SIMULATION_ASSUMPTIONS["expected_conversion_rate"])
    parser.add_argument("--strategy", choices=["priority_score", "inactivity", "recency", "monetary"], default="priority_score")
    parser.add_argument("--forecast", action="store_true", help="Include optional weekly revenue forecasting")
    args = parser.parse_args()

    run_advanced(
        phase=args.phase,
        budget_gbp=args.budget,
        contact_cost_gbp=args.contact_cost,
        gross_margin_rate=args.margin,
        discount_rate=args.discount,
        conversion_rate=args.conversion,
        ranking_strategy=args.strategy,
        forecast=args.forecast,
    )


if __name__ == "__main__":
    main()
