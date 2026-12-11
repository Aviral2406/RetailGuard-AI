# RetailGuard AI — Executive Project Summary

**RetailGuard AI** (*From Retail Data to Defensible Business Decisions*) is an end-to-end Retail Decision Intelligence Platform built for PS-08 on the UCI Online Retail II dataset (`1,067,371` raw rows, `1,055,238` valid records, `£19.23M` net transaction value across `5,878` identified customers).

### Core Capabilities
- **Phase 1 (Core Analytics & Validation):** Exact gross-to-net reconciliation (`£0.00` discrepancy), local `k=2` RFM K-Means (`silhouette = 0.4186`), personalized purchase-cycle risk (`54.19%` scored; `2,693` `Insufficient Evidence` protected from auto-spend), and leakage-free Historical Replay (`2011-09-01` → `2011-12-01`).
- **Phase 2 (Decision Reliability Engine):** Budget-constrained customer prioritization, 7-scenario Decision Stress Testing (`271` Stable, `64` Moderate, `223` Unstable under default config), Discount Safety Simulator with break-even analysis, and a 10-rule deterministic Next Best Action Engine.
- **Phase 3 (Business Intelligence):** Revenue leakage & concentration (`64.01%` spend from top `10%`), comparable 365-day customer migration (`3,984` cohort), sparse invoice-level market basket analysis (`214` rules), and validated weekly holdout forecasting.
- **Frontend:** Editorial Intelligence UI in Streamlit + Plotly (magazine-cover landing page + 11 workspace pages, Light/Dark themes, live Decision Lab, and dynamic Markdown/HTML/CSV exports).
