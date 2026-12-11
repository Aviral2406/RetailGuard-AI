# RetailGuard AI — Development Log

## Phase 1 Verification & Fixes (Cursor -> Antigravity Handover)
- Inspected existing modules (`retail_analysis.py`, `customer_risk.py`, `historical_replay.py`, `run_pipeline.py`, `tests/test_core_logic.py`).
- Ran `tests/test_core_logic.py`: 5/5 synthetic tests passed.
- Ran `python src/run_pipeline.py`: encountered `pyarrow.lib.ArrowInvalid` when writing `transactions_raw.parquet` due to mixed int/str `Invoice` values in the raw Excel sheet. Fixed `write_dataframe` in `src/retail_analysis.py` to fall back cleanly to Pickle when Parquet serialization fails on untyped raw data while preserving Parquet for `transactions.parquet`.
- Re-ran `python src/run_pipeline.py`: completed in 2m19s; verified all Phase 1 CSV, JSON, Joblib, and PNG outputs.

## Phase 2 — Retail Decision Reliability Engine
- Implemented `src/budget_optimizer.py`: eligibility filtering (excluding `Insufficient Evidence` into a separate manual-review set), configurable percentile-based `PriorityScore`, strict budget enforcement, and 5-strategy comparison.
- Implemented `src/decision_stress.py`: 7-scenario stress test (`S1_baseline`, `S2_alt_duplicates` from raw cache, `S3_net_spending`, `S4_outlier_cap`, `S5_weights_value`, `S6_weights_inactivity`, `S7_stricter_thresholds`), baseline overlap, Jaccard similarity, stability classification, and 4 charts.
- Implemented `src/discount_simulator.py`: pure-Python hypothetical campaign economics, break-even conversion & max break-even discount, Conservative/Expected/Optimistic scenarios, sensitivity grid + chart, and mandatory disclaimers.
- Implemented `src/action_engine.py`: deterministic rule engine combining Phase 1, 2, and optional Phase 3 outputs into `recommended_actions.csv`, `action_summary.json`, and `business_insights.md`.

## Phase 3 — Advanced Business Intelligence & Forecasting
- Implemented `src/revenue_leakage.py`: exact mutually-exclusive gross-to-net reconciliation, monthly leakage trends, product/country cancellation rates, YoY declining products, and customer revenue concentration.
- Implemented `src/customer_migration.py`: comparable 365-day snapshots (`2011-06-01` -> `2011-09-01`) with K-Means fit strictly on the earlier snapshot and applied unchanged to the later snapshot, plus Sankey data and heatmap.
- Implemented `src/market_basket.py`: sparse invoice-level pair counting with non-product exclusions, basket-size cap documentation, and top association rules/bundles.
- Implemented `src/run_advanced.py`: orchestrator for `--phase 2`, `--phase 3`, `--phase all`, and `--forecast`. Fixed `weekly_forecast` seasonal period threshold in `src/retail_analysis.py` (`len(train) >= 104` for 52-week initialization, else `4`) after `statsmodels` raised `ValueError` on ~88 training weeks.

## Automated Testing
- Added `tests/test_decision_engine.py` (5 synthetic tests) and `tests/test_business_intelligence.py` (3 synthetic tests).
- Executed all 3 test suites (`test_core_logic.py`, `test_decision_engine.py`, `test_business_intelligence.py`).
