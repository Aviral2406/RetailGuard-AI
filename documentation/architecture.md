# RetailGuard AI — System Architecture Diagrams

## 1. Complete System Architecture

```mermaid
flowchart TB
    Data["UCI Online Retail II (.xlsx)"] --> Batch1["Batch Phase 1: run_pipeline.py"]
    Batch1 --> Cache["data/processed/ (Parquet & Pickle Cache)"]
    Batch1 --> Out1["outputs/ (RFM, Risk, Replay, Metrics, Models)"]
    Cache --> Batch2["Batch Phase 2–3: run_advanced.py"]
    Out1 --> Batch2
    Batch2 --> Out2["outputs/ (Budget, Stress, Sim, Leakage, Migration, Basket, Forecast, Actions)"]
    Batch2 --> Cloud["data/cloud/ (< 650 KB Parquet: Stress Features & Daily Timelines)"]
    Out1 --> UI["Streamlit Editorial Intelligence UI (app.py)"]
    Out2 --> UI
    Cloud --> UI
    UI --> Reports["Live Business Decision Reports (MD / HTML / CSV)"]
```

## 2. Batch Pipeline Orchestration (`run_pipeline.py` → `run_advanced.py`)

```mermaid
flowchart LR
    M1["1. Load & Clean"] --> M2["2. Analytics & K-Means"]
    M2 --> M3["3. Personalized Risk"]
    M3 --> M4["4. Historical Replay"]
    M4 --> P2A["5. Budget Optimizer"]
    P2A --> P2B["6. 7-Scenario Stress Test"]
    P2B --> P2C["7. Discount Simulator"]
    M2 --> P3A["8. Revenue Leakage"]
    M3 --> P3B["9. Customer Migration"]
    M1 --> P3C["10. Market Basket"]
    M1 --> P3D["11. Weekly Forecast (Optional)"]
    P2C --> AE["12. Next Best Action Engine"]
    P3A --> AE
    P3B --> AE
    P3C --> AE
    P3D --> AE
```

## 3. Interactive Decision Lab Orchestration (`ui/campaign_state.py`)

```mermaid
flowchart LR
    U["User Campaign Inputs (Budget, Contact Cost, Fixed Cost, Margin, Discount, Conv)"] --> FP["Config Fingerprint Check"]
    FP -->|Apply Clicked| BO["run_budget_optimizer (Budget - Fixed Cost)"]
    BO --> DS["run_discount_simulator (N = Targeted Customers)"]
    FP -->|Stress Clicked| ST["run_decision_stress_test (Cloud Parquet / Local Cache)"]
    BO --> AE["generate_recommended_actions"]
    DS --> AE
    ST --> AE
    AE --> RPT["build_decision_report_markdown / html"]
```

## 4. Decision Reliability Engine Workflow

```mermaid
flowchart TD
    Risk["Identified Customers (5,878)"] --> Gate{"Distinct Dates >= 3 & At Risk / Critical?"}
    Gate -->|No| Manual["Manual Review / Monitor List (Excluded from Auto-Spend)"]
    Gate -->|Yes| Score["Percentile Priority Scoring (Inactivity, AOV, Monetary, Frequency)"]
    Score --> Cap["Budget Cap: N = floor((Budget - FixedCost) / ContactCost)"]
    Cap --> Stress["7-Scenario Stress Test (Overlap, Jaccard, Stability >=80% / 50–79% / <50%)"]
    Cap --> Sim["Discount Safety Simulator (Unit Contribution & Break-Even Conversion)"]
    Stress --> Action["Action Engine: Review / Manual Review / Revise / Reject"]
    Sim --> Action
```

## 5. Streamlit Community Cloud Deployment Architecture

```mermaid
flowchart LR
    GH["GitHub: Aviral2406/RetailGuard-AI (main)"] --> SCC["Streamlit Community Cloud (app.py)"]
    subgraph Included in GitHub (~8.4 MB)
        O["outputs/ (~7.8 MB CSV/JSON)"]
        C["data/cloud/ (~626 KB Parquet)"]
        M["models/rfm_kmeans.joblib (26 KB)"]
        S["app.py, src/, ui/, views/, assets/"]
    end
    subgraph Excluded via .gitignore (~150 MB)
        X["online_retail_II (2)/*.xlsx"]
        P["data/processed/*.pkl & *.parquet"]
    end
    SCC --> O
    SCC --> C
    SCC --> M
```
