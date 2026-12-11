# RetailGuard AI — Judge Questions & Answers (26 Q&A)

1. **Why RFM?**
   RFM (Recency, Frequency, Monetary) captures customer value and engagement directly from transaction dates, invoice counts, and spend without requiring demographic or cost columns absent from Online Retail II.

2. **Why K-Means?**
   K-Means is fast, deterministic (`random_state=42`), interpretable via cluster centroids, and runs locally in seconds on `5,878` customers after `log1p(Frequency, Monetary)` and `StandardScaler`.

3. **What is silhouette score, and is it accuracy?**
   Silhouette (`0.4186` at `k=2`) measures cluster cohesion vs separation in `[-1, 1]`. It is an unsupervised geometry metric, not classification accuracy.

4. **Why are there two clusters?**
   Across `k=2..8`, `k=2` achieved the highest silhouette score (`0.4186` vs `0.4010` at `k=3`), cleanly separating active high-value **Champions** (`2,707` customers, `90.57%` of spend) from **Inactive Customers** (`3,171`).

5. **How is personalized customer risk calculated?**
   We collapse same-day invoices to distinct calendar dates, compute each customer's median inter-purchase interval, and calculate `InactivityRatio = Recency / MedianPurchaseInterval`, with `RiskScore = min(100, 25 × InactivityRatio)`.

6. **Why is risk score not a churn probability?**
   Online Retail II has no ground-truth churn labels. `RiskScore` is a heuristic ratio scaled to `[0, 100]`, not a calibrated probability from a supervised classifier.

7. **Why exclude customers with fewer than 3 distinct purchase dates?**
   Fewer than 3 dates yields at most 1 observed interval, which cannot establish a reliable buying cadence. Assigning them `Insufficient Evidence` prevents false `Critical` alarms on one-time buyers.

8. **How is historical data leakage prevented in Historical Replay?**
   All RFM features, intervals, and eligibility flags are computed strictly on `InvoiceDate < 2011-09-01`, while `DidNotReturn` outcomes are observed strictly in `[2011-09-01, 2011-12-01)`.

9. **Why did Traditional Recency outperform Personalized Inactivity in Historical Replay?**
   Traditional Recency achieved `Precision@500 = 0.682` (`AUC = 0.7079`) vs `0.638` (`AUC = 0.6239`) for Personalized Inactivity. Long-absent customers already dominate recency, whereas irregular buyers with short median intervals can inflate inactivity ratios. We report this honestly and support `recency` as an alternative ranker.

10. **How does the Marketing Budget Optimizer work?**
    It filters to identified `At Risk` / `Critical` customers with sufficient evidence and positive spend, ranks them via configurable percentile-normalized weights (`40%` inactivity, `25%` AOV, `20%` monetary, `15%` frequency) with `CustomerID` tie-breaking, and selects `min(floor(effective_budget / contact_cost), eligible)`.

11. **What does Decision Stress Testing measure?**
    It re-runs feature calculation, eligibility, scoring, and budget selection across 7 scenarios (baseline, keep exact duplicates, net signed spend, 99.9% line outlier cap, value-heavy weights, inactivity-heavy weights, stricter thresholds) and measures **Baseline Overlap**, **Jaccard Similarity**, and per-customer **Selection Stability**.

12. **Does 80% stability mean 80% probability of campaign success?**
    No. Selection stability measures robustness of the target list to tested data-cleaning and weighting assumptions, not statistical confidence or campaign response probability.

13. **How is campaign contribution calculated in the Discount Safety Simulator?**
    `Buyers = N × ConversionRate`; `IncrementalSales = Buyers × AOV × (1 - Discount)`; `ProductCost = Buyers × AOV × (1 - Margin)`; `Contribution = IncrementalSales - ProductCost - N × ContactCost - FixedCost`.

14. **What assumptions are required for the financial simulation?**
    Gross margin rate, proposed discount rate, incremental conversion rate, contact cost, and fixed cost are all user-supplied hypothetical assumptions because the dataset lacks cost and campaign-response columns.

15. **Why is the simulated contribution not actual profit?**
    It relies on hypothetical conversion and margin assumptions, assumes historical AOV holds, and omits fixed overheads and organic-buyer discount cannibalization.

16. **How does Customer Migration avoid comparing arbitrary cluster IDs?**
    We fit `StandardScaler` and `KMeans` strictly on the earlier snapshot (`2011-06-01`, 365-day window) and apply the exact same scaler, centroids, and segment labels to the later snapshot (`2011-09-01`, 365-day window).

17. **How are Market Basket rules generated efficiently on 1M+ rows?**
    We deduplicate `(Invoice, StockCode)`, exclude non-product codes (`POST`, `M`, `BANK CHARGES`, etc.), filter to candidate items meeting `min_support`, skip extreme wholesale baskets (`> 50` candidate items, documented in summary), and count pairs with `itertools.combinations` + `Counter` without building a dense matrix.

18. **Why did the year-ago seasonal baseline outperform Holt-Winters?**
    On the 16-week holdout (`2011-08-16` → `2011-11-29`), the year-ago lag-52 baseline achieved `MAE = £39,868.27` (`WAPE = 15.62%`) vs `MAE = £96,796.57` (`WAPE = 37.93%`) for Holt-Winters (`period=4` because `< 104` training weeks were available for 52-week initialization).

19. **Why use WAPE instead of MAPE for weekly net revenue?**
    Net revenue includes cancellations/adjustments and can approach zero or turn negative in a week, which destabilizes MAPE. WAPE divides total absolute error by total absolute actuals.

20. **How are cancellations handled without double-counting?**
    `Revenue = Quantity × Price` already carries sign on valid rows. We partition valid rows into mutually exclusive buckets (Gross Positive Sales, Recorded Cancellations, Other Negative Adjustments, Other Residuals) summing to exact Net Transaction Value (`£0.00` diff).

21. **How are missing Customer IDs handled?**
    `242,870` lines (`23.02%`) lack `CustomerID`. They are retained in gross/net revenue totals and invoice-level market basket analysis, and excluded from customer-level RFM and personalized risk.

22. **How does the Action Engine work without an LLM?**
    It uses 10 transparent, deterministic Python rules over computed metrics (risk, replay validation, stress stability, discount contribution, migration, leakage, basket rules, forecast) with explicit `SupportingEvidence` and `Limitations`.

23. **How does the app stay fast without parsing the Excel workbook?**
    `run_pipeline.py` caches cleaned transactions to Parquet/Pickle and precomputes `outputs/` CSV/JSON tables (~7.8 MB). The Streamlit app reads `outputs/` with mtime-based `@st.cache_data` and never calls `pd.read_excel`.

24. **What happens if `data/processed/` is missing in cloud deployment?**
    The app starts normally from `outputs/`. Individual transaction timelines are omitted with a notice, and Stress Testing runs scoring/threshold scenarios (`S1`, `S5`, `S6`, `S7`) while honestly marking raw-transaction scenarios (`S2`, `S3`, `S4`) as unavailable.

25. **What is RetailGuard AI's unique selling proposition?**
    Combining local retail ML with a **Decision Reliability Engine** that stress-tests target lists across data/weighting assumptions and checks financial break-even safety before a retailer spends marketing budget.

26. **How could this scale to 100M+ rows?**
    Move transaction aggregation and stress-test recalculations to DuckDB/Polars or BigQuery/Spark while keeping the same customer-level feature contract and Decision Lab API.
