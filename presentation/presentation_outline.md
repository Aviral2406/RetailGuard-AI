# RetailGuard AI — 10-Slide Presentation Outline

## Slide 1: Title
- **RetailGuard AI** — *From Retail Data to Defensible Business Decisions*
- PS-08: Online Retail Intelligence (Machine Learning)
- Local-first ML + Decision Reliability Engine + Editorial Intelligence UI

## Slide 2: Problem Statement
- Retailers hold rich transaction logs (1.067M+ rows in Online Retail II) but struggle to turn raw invoices into safe retention campaigns.
- Core goal: identify valuable customers becoming inactive, prioritize outreach under a finite budget, verify signal reliability, and test financial feasibility.

## Slide 3: Why Naive Churn Lists Fail (Business Challenges)
1. **Calendar-day blindness:** 60 days inactive is normal for a quarterly buyer, critical for a weekly buyer.
2. **Unverified signals:** Heuristic scores may underperform simple baselines.
3. **Assumption fragility:** Changing duplicate rules, net vs gross spend, or weights flips target lists.
4. **Margin blindness:** Blanket discounts can erase contribution if break-even conversion is unreachable.

## Slide 4: Proposed Solution & USP
- **Decision Reliability Engine:** Understand → Validate → Prioritize → Stress-Test → Simulate → Act.
- **USP:** We don't just score customers—we stress-test whether recommendations hold up and whether the campaign can break even under explicit assumptions.

## Slide 5: System Architecture
- **Phase 1:** Preprocessing + Parquet/Pickle cache, RFM K-Means, Personalized Risk, Historical Replay.
- **Phase 2 (Decision Engine):** Budget Optimizer, 7-Scenario Stress Test, Discount Safety Simulator, Next Best Action Engine.
- **Phase 3 (BI):** Revenue Leakage, Customer Migration, Market Basket, Weekly Forecasting.
- **Frontend:** Streamlit + Plotly Editorial Intelligence UI (Landing + 11 workspace pages).

## Slide 6: Machine Learning & Honest Validation
- **RFM K-Means (`5,878` customers):** `k=2` via silhouette (`0.4186`), separating Champions (`90.57%` spend) from Inactive Customers (`9.43%`).
- **Historical Replay (`2011-09-01` → `2011-12-01`):** Traditional Recency (`Precision@500 = 0.682`, `AUC = 0.7079`) beat Personalized Inactivity (`0.638`, `AUC = 0.6239`). We expose this honestly and support Recency as an alternative ranker.

## Slide 7: Decision Reliability Engine (Deep Dive)
- **Budget Optimizer:** Excludes `2,693` Insufficient Evidence accounts from auto-spend; selects `333` targets under £5,000 / £15 contact cost.
- **7-Scenario Stress Testing:** `271` Stable (`>=80%`), `64` Moderate, `223` Unstable; largest shift from `S7_stricter_thresholds` (`57.36%` overlap).
- **Discount Safety Simulator:** Transparent unit contribution & break-even conversion math.

## Slide 8: Actual Results & Business Intelligence
- **Reconciliation:** £20.91M gross → -£1.52M cancellations (`7.28%`) → £19.23M net (`£0.00` check diff).
- **Concentration:** Top `10%` of customers drive `64.01%` of identified spend.
- **Migration (`2011-06-01` → `2011-09-01`):** `346` deteriorated from Champions to Inactive; `1,079` escalated risk.
- **Forecasting:** Year-ago lag-52 baseline (`MAE £39,868`, `WAPE 15.62%`) outperformed Holt-Winters (`MAE £96,797`).

## Slide 9: Live Demonstration Walkthrough
- Landing → Executive Overview → Customer Intelligence → Historical Replay → Decision Lab (dynamic budget + stress test + discount simulation) → Action Centre & Report Export.

## Slide 10: Limitations & Future Scope
- **Honest Limitations:** No product cost or campaign-response labels in dataset; heuristics ≠ churn probabilities; simulations are hypothetical.
- **Future Scope:** Uplift modeling with real response logs, survival analysis, automated warehouse sync.

---

## Suggested 3-Member Team Presentation Split
- **Member 1 (Data & ML):** Slides 1–3, 5–6 (Problem, Dataset, Preprocessing, RFM K-Means, Honest Historical Replay).
- **Member 2 (Decision Reliability Engine):** Slides 4, 7, 9 (USP, Budget Optimizer, 7-Scenario Stress Test, Discount Simulator, Live Decision Lab Demo).
- **Member 3 (BI, Architecture & Impact):** Slides 8, 10 (Revenue Leakage, Migration, Market Basket, Forecasting, Cloud Architecture, Limitations & Future Scope).
