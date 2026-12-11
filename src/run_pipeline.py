"""Run RetailGuard AI Modules 1–4. Forecasting is opt-in via --forecast."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from customer_risk import build_customer_risk, write_risk_outputs  # noqa: E402
from historical_replay import run_historical_replay  # noqa: E402
from retail_analysis import (  # noqa: E402
    OUT_DIR,
    business_metrics,
    country_analysis,
    compute_rfm,
    data_quality_report,
    fit_rfm_kmeans,
    load_or_build_transactions,
    make_analytics_charts,
    monthly_revenue_table,
    product_analysis,
    product_sales_change,
    save_kmeans_bundle,
    weekly_forecast,
    _json_dump,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("retailguard")


def run(forecast: bool = False) -> dict[str, str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "charts").mkdir(parents=True, exist_ok=True)

    log.info("Module 1 — load and preprocess")
    views, load_meta = load_or_build_transactions()
    quality = data_quality_report(views, load_meta)
    qpath = OUT_DIR / "data_quality.json"
    _json_dump(qpath, quality)
    log.info(
        "Valid records=%s gross=%s net=%s missing_cid_pct=%s",
        quality["valid_records"],
        quality["gross_positive_sales_value"],
        quality["net_transaction_value"],
        quality["pct_lines_missing_customer_id"],
    )

    log.info("Module 2 — analytics and RFM K-Means")
    change = product_sales_change(views.valid)
    monthly = monthly_revenue_table(views.valid)
    countries = country_analysis(views.valid)
    products = product_analysis(views.valid, change)
    monthly.to_csv(OUT_DIR / "monthly_revenue.csv", index=False)
    products.to_csv(OUT_DIR / "product_analysis.csv", index=False)
    countries.to_csv(OUT_DIR / "country_analysis.csv", index=False)

    rfm, ref = compute_rfm(views.valid)
    fit = fit_rfm_kmeans(rfm)
    clustered = fit["rfm"]
    clustered.to_csv(OUT_DIR / "customer_rfm.csv", index=False)
    fit["profiles"].to_csv(OUT_DIR / "cluster_profiles.csv", index=False)
    fit["evaluation"].to_csv(OUT_DIR / "cluster_evaluation.csv", index=False)
    model_path = save_kmeans_bundle(fit, ref)

    metrics = business_metrics(views, clustered, change)
    metrics["rfm"] = {
        "reference_date": str(ref.date()),
        "eligible_customers": fit["n_customers"],
        "chosen_k": fit["chosen_k"],
        "inertia": fit["chosen_inertia"],
        "silhouette": fit["chosen_silhouette"],
        "silhouette_sampling": fit["silhouette_sampling"],
        "naming_rule": fit["naming_rule"],
        "model_path": str(model_path),
        "note": "K-Means is unsupervised; classification accuracy is not a valid metric.",
    }
    make_analytics_charts(
        monthly, products, countries, clustered, views, fit["evaluation"], clustered
    )
    _json_dump(OUT_DIR / "business_metrics.json", metrics)

    log.info("Module 3 — personalized risk")
    risk = build_customer_risk(clustered, views.identified_purchases, ref)
    write_risk_outputs(risk, views.identified_purchases)

    log.info("Module 4 — historical replay")
    window = pd.Timestamp("2011-12-01") - pd.Timestamp("2011-09-01")
    extra = [
        (pd.Timestamp("2011-06-01"), pd.Timestamp("2011-06-01") + window),
    ]
    replay = run_historical_replay(views.identified_purchases, extra_cutoffs=extra)
    log.info("Replay headline: %s", replay["headline"])

    if forecast:
        log.info("Optional forecast")
        try:
            fc = weekly_forecast(views.valid)
            _json_dump(OUT_DIR / "forecast_optional.json", fc)
        except Exception:
            log.exception("Optional forecast failed; core modules already written")
    else:
        log.info("Skipping optional forecast (pass --forecast to run)")

    written = {p.name: str(p) for p in OUT_DIR.glob("*") if p.is_file()}
    status = {
        "module_1": "completed_tested" if qpath.exists() else "pending",
        "module_2": "completed_tested" if (OUT_DIR / "cluster_evaluation.csv").exists() else "pending",
        "module_3": "completed_tested" if (OUT_DIR / "customer_risk.csv").exists() else "pending",
        "module_4": "completed_tested" if (OUT_DIR / "validation_metrics.json").exists() else "pending",
        "forecast": "optional_ran" if forecast and (OUT_DIR / "forecast_optional.json").exists() else "optional_skipped",
    }
    _json_dump(OUT_DIR / "run_status.json", status)
    log.info("Status %s", json.dumps(status))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="RetailGuard AI core pipeline")
    parser.add_argument(
        "--forecast",
        action="store_true",
        help="Also run the isolated weekly forecast (not required for Modules 1–4)",
    )
    args = parser.parse_args()
    run(forecast=args.forecast)


if __name__ == "__main__":
    main()
