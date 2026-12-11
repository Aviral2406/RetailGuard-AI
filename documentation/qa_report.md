# RetailGuard AI — Quality Assurance Report

**Verification Date:** 2026-12-11  
**Automated Test Suites:** `21 / 21` Passed (`0` Failed)  
**Browser Inspection:** Blocked (Chrome remote debugging `DevToolsActivePort` not enabled; verified in-process via Streamlit `AppTest`).

---

## Feature-by-Feature Verification Matrix

| Test ID | Feature Area | Test Objective | Test Inputs | Expected Result | Actual Result | Status | Verification Method |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| QA-01 | Landing Page | Verify masthead, hero, Data in Numbers, workflow, and navigation | App startup (`app.py`) | Zero exceptions; real computed stats displayed | Rendered cleanly; `1,055,238` valid records, `£19.23M` net value | **PASS** | Automated (`AppTest`) |
| QA-02 | Executive Overview | Verify revenue KPIs, monthly chart, risk distribution, Decision Engine panel | `business_metrics.json`, `risk_summary.json`, `monthly_revenue.csv` | Accurate GBP metrics, human-readable dates, no churn probability claims | Verified metrics & Plotly charts | **PASS** | Automated (`AppTest`) |
| QA-03 | Data Trust Centre | Verify gross-to-net reconciliation and preprocessing impacts | `data_quality.json`, `revenue_leakage_summary.json` | Exact £0.00 reconciliation check; missing CIDs kept in sales | Gross `£20,913,891.47`, Net `£19,231,800.52`, Diff `£0.00` | **PASS** | Automated (`AppTest` + Script) |
| QA-04 | RFM & K-Means | Verify local clustering (`k=2`), profiles, silhouette, PCA | `customer_rfm.csv`, `cluster_profiles.csv`, `cluster_evaluation.csv` | `5,878` customers, `k=2`, silhouette `0.4186`, Champions `90.57%` spend | Verified; silhouette labelled as separation, not accuracy | **PASS** | Automated (`AppTest`) |
| QA-05 | Personalized Customer Risk | Verify interval calculation, same-day collapse, >=3 date threshold | Synthetic purchases (`test_core_logic.py`) & full dataset | Same-day invoices don't create 0-day interval; `<3` dates = `Insufficient Evidence` | `5/5` core logic tests passed; `2,693` Insufficient Evidence excluded | **PASS** | Automated (`test_core_logic.py`, `AppTest`) |
| QA-06 | Confidence-Aware Intelligence | Verify `Strong`, `Moderate`, `Limited`, `Insufficient` tiers & filtering | `customer_risk.csv` + segment/risk/evidence filters | Filterable table + CSV export; individual Customer ID timeline | Verified via `data/cloud/customer_daily_purchases.parquet` (`33,107` rows) | **PASS** | Automated (`AppTest` + Script) |
| QA-07 | Historical Replay | Verify leakage-free cutoff `2011-09-01` → `2011-12-01` & baseline comparison | `validation_metrics.json`, `baseline_comparison.csv` | Recency (`0.682` P@500) vs Personalized (`0.638` P@500) shown honestly | Verified; Recency advantage reported clearly | **PASS** | Automated (`test_core_logic.py`, `AppTest`) |
| QA-08 | Customer Migration | Verify comparable 365d snapshots (`2011-06-01` → `2011-09-01`), no leakage | `migration_summary.json`, `customer_migration.csv`, synthetic test | Future purchases ignored; single reference K-Means fit | `3,984` comparable cohort; synthetic leakage test passed | **PASS** | Automated (`test_business_intelligence.py`, `AppTest`) |
| QA-09 | Product Intelligence | Verify top/declining products & search filtering | `product_analysis.csv`, `declining_products.csv` | `5,278` valid products, `1,507` declining YoY | Verified search & tabs | **PASS** | Automated (`AppTest`) |
| QA-10 | Market Basket Analysis | Verify per-invoice deduplication, non-product exclusion, Support/Conf/Lift | `association_rules.csv`, synthetic baskets | `POST` excluded; `39,516` baskets, `214` rules; co-occurrence != causality | Synthetic metrics exact; UI renders chart & table | **PASS** | Automated (`test_business_intelligence.py`, `AppTest`) |
| QA-11 | Revenue Leakage Detector | Verify mutually exclusive gross-to-net partition, concentration, cancellations | `revenue_leakage_summary.json`, `monthly_leakage.csv`, synthetic tx | No double-counting; top 10% customers = `64.01%` | Exact reconciliation verified | **PASS** | Automated (`test_business_intelligence.py`, `AppTest`) |
| QA-12 | Revenue Forecasting | Verify chronological holdout (`16` weeks), MAE/RMSE/WAPE, honest winner | `forecast_summary.json`, `forecast_results.csv` | Previous Year's Sales Pattern (`MAE £39,868`) beats Seasonal Trend (`£96,797`) | Verified; bug in `seasonal_periods` (`>=104` train weeks) fixed earlier | **PASS** | Automated (`AppTest`) |
| QA-13 | Marketing Budget Optimizer | Verify £5k, £2k, £0, <1 contact, >eligible, invalid cost, fixed cost | `budget_optimizer.py` + `test_decision_engine.py` | Expenditure <= budget; fixed cost deducted before selection | **Bug fixed:** `campaign_state.py` now deducts `fixed_cost_gbp` for optimizer & stress | **PASS** | Automated (`test_decision_engine.py`, `AppTest`) |
| QA-14 | Decision Stress Testing | Verify 7 scenarios, overlap, Jaccard, stability, cloud parity | `decision_stress.py` + `data/cloud/stress_scenario_features.parquet` | All 7 scenarios run in cloud (`0.674s`), exact match with full dataset | Exact match verified at £2,500 budget (`138` Stable, `29` Mod, `109` Unstable) | **PASS** | Automated (`test_decision_engine.py`, Script) |
| QA-15 | Discount Safety Simulator | Verify negative, zero, positive contribution, break-even, disc > margin | `discount_simulator.py` + `test_decision_engine.py` | Exact unit contribution & break-even math; hypothetical disclaimers | Verified negative (`-£1,433.95` default), positive (`£2k`, `5%` disc, `15%` conv), infeasible | **PASS** | Automated (`test_decision_engine.py`, `AppTest`) |
| QA-16 | Next Best Action Engine | Verify 10 deterministic rules update on campaign changes & missing modules | `action_engine.py` + `test_decision_engine.py` | Recommendations update with simulation & stress; missing optional inputs safe | Verified `103` default actions & dynamic updates | **PASS** | Automated (`test_decision_engine.py`, `AppTest`) |
| QA-17 | Orchestration Layer | Verify batch (`run_pipeline.py`, `run_advanced.py`) & interactive (`campaign_state.py`) | Config changes, stale fingerprint check, session isolation | Changing settings invalidates stale stress results; sessions isolated; no Excel on startup | Verified via `test_stale_stress_invalidation_and_session_isolation` & `test_startup_without_excel_loading` | **PASS** | Automated (`test_frontend.py`) |
| QA-18 | Reports Centre | Verify static CSV/JSON downloads & dynamic MD/HTML decision reports | `views/reports.py`, `ui/report_builder.py` | Reports reflect current applied settings, reference date, limitations | Verified MD report updates to `£2,000.00` & `Positive contribution under assumptions` | **PASS** | Automated (`AppTest`) |
| QA-19 | Methodology Page | Verify equations, definitions, and limitations for judges | `views/methodology.py` | Clear technical reference without exposing raw UI errors | Rendered cleanly | **PASS** | Automated (`AppTest`) |
| QA-20 | UI & Responsiveness | Verify Editorial Intelligence palette, Light/Dark toggle, no deprecated APIs | `assets/styles.css`, `ui/theme.py`, `theme_toggle` | Default Light `#F5F4EF`, Dark `#151515`, zero `use_container_width` warnings | **Fixed:** replaced all `use_container_width=True` with `width='stretch'`; zero warnings | **PASS** | Automated (`AppTest`) |
| QA-21 | Error Handling | Verify missing output files, invalid inputs, empty filters, cloud fallback | Missing `valid_tx` / `raw_tx`, zero/invalid contact cost, fixed cost > budget | Clear recovery guidance; zero crashes | Verified via `test_decision_engine.py` & `test_frontend.py` | **PASS** | Automated (`test_decision_engine.py`, `AppTest`) |
| QA-22 | End-to-End Business Workflow | Verify Landing → Overview → Replay → Decision Lab → Stress → Report | `test_decision_lab_dynamic_recalculation_and_stress` | Full workflow executes without error and updates downstream actions & reports | All assertions passed | **PASS** | Automated (`AppTest`) |

---

## Manual Browser Verification Checklist (To Run Locally)

Because Chrome remote debugging (`DevToolsActivePort`) was unavailable in the sandbox, run `python -m streamlit run app.py` locally and verify:
- [ ] Editorial Landing Page typography and hero chart proportions at `1440px` and mobile widths.
- [ ] Interactive Plotly hover tooltips, zoom, and Sankey drag in Chrome.
- [ ] File download dialogs in Decision Lab and Reports Centre.
- [ ] Visual contrast in both Light (`#F5F4EF`) and Dark (`#151515`) themes.
