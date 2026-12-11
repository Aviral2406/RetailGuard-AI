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
- Added `tests/test_decision_engine.py` (6 synthetic + cloud tests), `tests/test_business_intelligence.py` (3 synthetic tests), and `tests/test_frontend.py` (7 Streamlit AppTest checks).
- Executed all 4 test suites: **21/21 passed, 0 failed**.

## Cloud Readiness, QA & Final Polish
- Created compact cloud Parquet artifacts in `data/cloud/` (`stress_scenario_features.parquet` 331 KB, `customer_daily_purchases.parquet` 281 KB) so all 7 Decision Stress Testing scenarios and individual customer timelines run dynamically in Streamlit Community Cloud without the 104 MB raw/processed caches. Verified 100% numerical equivalence against full-dataset stress testing (`0.674s` vs `4.61s`).
- Fixed `fixed_cost_gbp` deduction consistency between `budget_optimizer` and `discount_simulator` in `ui/campaign_state.py`.
- Replaced all deprecated `use_container_width=True` calls with `width='stretch'` across `app.py`, `ui/`, and `views/`.
- Created `ui/labels.py` for business-friendly terminology and human-readable date formatting.
- Added `documentation/qa_report.md` (22 feature areas) and `documentation/architecture.md` (5 Mermaid diagrams).
