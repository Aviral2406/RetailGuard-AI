# RetailGuard AI

**From Retail Data to Defensible Business Decisions.**

*PS-08 — Online Retail Intelligence (Machine Learning)*

RetailGuard AI is a local-first Retail Decision Intelligence Platform built on the **UCI Online Retail II** dataset (`2009-12-01` to `2011-12-09`). Instead of stopping at a static churn list, it combines RFM clustering, personalized purchase-cycle risk, leakage-free historical validation, budget-constrained targeting, 7-scenario decision stress testing, and hypothetical discount safety simulation into an editorial analytical workspace.

---

## Problem Statement & Business Challenge

Retailers with transaction histories face four connected decisions before launching a retention campaign:

1. **Who is actually overdue?** A 60-day absence means something very different for a weekly buyer versus a quarterly buyer.
2. **Does the risk signal hold up historically?** A heuristic ratio must be tested against traditional recency on past data before trusting it.
3. **Do target lists survive reasonable assumption changes?** Changing duplicate rules, net vs gross spend, outlier caps, or priority weights can flip who gets targeted.
4. **Can the offer break even?** Without measuring margin, discount, and conversion assumptions together, retention discounts can destroy contribution.

## Proposed Solution & Unique Selling Proposition

RetailGuard AI's primary differentiator is its **Decision Reliability Engine**:

- **Understand:** Clean 1.067M+ transaction lines, reconcile gross-to-net without double-counting cancellations, and train local K-Means RFM segments.
- **Validate:** Replay historical cutoffs (`2011-09-01` → `2011-12-01`) with zero future leakage.
- **Prioritize:** Allocate a finite GBP marketing budget across eligible `At Risk` and `Critical` customers (never auto-spending on `Insufficient Evidence` accounts).
- **Stress-Test:** Re-run targeting across 7 data-cleaning, outlier, weighting, and eligibility scenarios to measure **Baseline Overlap**, **Jaccard Similarity**, and per-customer **Selection Stability**.
- **Simulate:** Evaluate hypothetical campaign contribution, break-even conversion, and maximum feasible discount before spending.
- **Act:** Convert computed evidence into traceable `Recommend for review`, `Manual review required`, `Revise proposed campaign`, `Reject proposed scenario`, and `Monitor` actions.

---

## System Architecture

```mermaid
flowchart LR
    A["Online Retail II (.xlsx)"] --> B["Module 1: Preprocessing & Cache (Parquet / Pickle)"]
    B --> C["Module 2: Analytics & Local RFM K-Means"]
    B --> D["Module 3: Personalized Cycle Risk"]
    B --> E["Module 4: Historical Replay"]
    D --> F["Decision Lab: Budget Optimizer"]
    B --> G["Decision Lab: 7-Scenario Stress Test"]
    F --> G
    F --> H["Discount Safety Simulator"]
    B --> I["Phase 3 BI: Leakage, Migration, Basket, Forecast"]
    F --> J["Next Best Action Engine"]
    G --> J
    H --> J
    I --> J
    J --> K["Streamlit Editorial Intelligence UI (12 Views)"]
```

---

## Implemented Features

| Layer | Module | File |
| --- | --- | --- |
| Phase 1 | Dataset loading, dedup & Parquet/Pickle cache | `src/retail_analysis.py` |
| Phase 1 | Business analytics & local RFM K-Means | `src/retail_analysis.py` |
| Phase 1 | Personalized purchase-cycle risk & evidence tiers | `src/customer_risk.py` |
| Phase 1 | Leakage-free chronological Historical Replay | `src/historical_replay.py` |
| Phase 2 | Marketing Budget Optimizer | `src/budget_optimizer.py` |
| Phase 2 | 7-Scenario Decision Stress Testing | `src/decision_stress.py` |
| Phase 2 | Discount Safety Simulator (hypothetical) | `src/discount_simulator.py` |
| Phase 2 | Rule-based Next Best Action Engine | `src/action_engine.py` |
| Phase 3 | Revenue Leakage & Concentration Detector | `src/revenue_leakage.py` |
| Phase 3 | Customer Migration Analysis (365d snapshots) | `src/customer_migration.py` |
| Phase 3 | Sparse Invoice-Level Market Basket Analysis | `src/market_basket.py` |
| Phase 3 | Validated Weekly Revenue Forecasting (optional) | `src/run_advanced.py` |
| Frontend | Editorial Intelligence UI (Landing + 11 pages, Light/Dark) | `app.py`, `ui/`, `views/` |

---

## Actual Evaluation Results (Online Retail II)

- **Dataset Audit:** `1,067,371` raw rows → `1,055,238` valid records after exact duplicate removal (`12,133` duplicates). Gross positive sales: `£20,913,891.47`; Recorded cancellations: `-£1,523,414.81` (`7.28%` of gross); Other residual adjustments: `-£158,676.14`; Net transaction value: `£19,231,800.52` (reconciliation check diff `£0.00`).
- **RFM K-Means (`5,878` identified customers, ref `2011-12-10`):** `k=2` selected by silhouette (`0.4186`), segmenting **Champions** (`2,707` customers, `90.57%` of identified spend) and **Inactive Customers** (`3,171` customers, `9.43%`).
- **Personalized Risk:** `3,185` (`54.19%`) scored (`1,894` Healthy, `479` Needs Attention, `209` At Risk, `603` Critical); `2,693` (`45.81%`) flagged `Insufficient Evidence` (`< 3` distinct purchase dates).
- **Historical Replay (`2011-09-01` → `2011-12-01`, `2,680` eligible):** Traditional recency achieved `Precision@500 = 0.682` (`ROC-AUC = 0.7079`) and **outperformed** personalized inactivity (`Precision@500 = 0.638`, `ROC-AUC = 0.6239`) by `4.40 pp`. RetailGuard AI reports this honestly and supports `recency` as an alternative ranking strategy.
- **Decision Lab (Example Hypothetical Config: £5,000 budget, £15/contact, 35% margin, 10% discount, 8% conversion):**
  - `812` eligible candidates → `333` selected (`£4,995.00` spend).
  - Stress Testing (`7/7` evaluated): `271` Stable (`>=80%`), `64` Moderate Stability, `223` Unstable (`<50%`); largest shift under `S7_stricter_thresholds` (`57.36%` overlap, Jaccard `0.4021`).
  - Discount Simulator: Estimated contribution = `-£1,433.95` (**Negative contribution under assumptions**; break-even conversion = `11.22%`). *Hypothetical estimate, not verified profit.*
- **Customer Migration (`2011-06-01` → `2011-09-01`):** `3,984` comparable customers (`1,346` Maintained Favourable, `1,999` Maintained, `346` Deteriorated, `293` Improved).
- **Market Basket Analysis:** `39,516` eligible positive baskets → `214` association rules (`min_support=0.01`, `min_confidence=0.25`, `min_lift=2.0`, `min_cooccurrence=50`).
- **Weekly Revenue Forecast (16-week holdout):** Year-ago seasonal baseline (`MAE = £39,868.27`, `WAPE = 15.62%`) **outperformed** Holt-Winters (`MAE = £96,796.57`, `WAPE = 37.93%`), so the seasonal baseline is preferred.

---

## Installation & Execution

```text
pip install -r requirements.txt

# 1. Run Phase 1 (Dataset, Analytics, K-Means, Risk, Historical Replay)
python src/run_pipeline.py

# 2. Run Phases 2 & 3 (Decision Engine, BI Modules, Optional Forecast)
python src/run_advanced.py --phase all --forecast

# 3. Launch Streamlit Editorial Intelligence UI
python -m streamlit run app.py
```

## Automated Testing

```text
python tests/test_core_logic.py
python tests/test_decision_engine.py
python tests/test_business_intelligence.py
python tests/test_frontend.py
```

---

## Streamlit Community Cloud Deployment

1. Push the `RetailGuard-AI` project directory (including `app.py`, `src/`, `ui/`, `views/`, `assets/`, `.streamlit/config.toml`, `requirements.txt`, `models/rfm_kmeans.joblib`, and precomputed `outputs/` CSV/JSON files totaling ~7.8 MB) to your GitHub repository.
2. Exclude the raw Excel workbook (`online_retail_II (2)/`) and heavy local caches (`data/processed/*.pkl`, `data/processed/*.parquet`) via `.gitignore`.
3. Include the compact cloud artifacts in `data/cloud/` (`stress_scenario_features.parquet` ~331 KB, `customer_daily_purchases.parquet` ~281 KB, `cloud_meta.json`), `outputs/` (~7.8 MB), and `models/rfm_kmeans.joblib` (~26 KB).
4. In Streamlit Community Cloud, deploy `Aviral2406/RetailGuard-AI` (`branch: main`, `main file: app.py`).
5. **Cloud Behavior:** The app starts immediately from `outputs/` and `data/cloud/` without parsing the 1M-row Excel file or loading untrusted `.pkl` files. **All 7 Decision Stress Testing scenarios** and **all 5,878 individual customer purchase timelines** run dynamically in the cloud in `< 1` second.

See [Architecture Diagrams](documentation/architecture.md) and [QA Report](documentation/qa_report.md) for full details.

---

## Dataset Attribution, Limitations & Future Scope

- **Dataset:** UCI Machine Learning Repository — *Online Retail II* (Chen, D., 2019).
- **Limitations:** No product cost or gross margin columns; no marketing campaign-response history; risk scores are heuristics (not calibrated churn probabilities); finite-window non-return is not permanent churn; no external AI/ML APIs are used.
- **Future Scope:** Multi-period survival/hazard modeling, uplift modeling if campaign-response logs become available, and scheduled warehouse ingestion.
