# RetailGuard AI — 3–5 Minute Demonstration Script

**Launch command:** `python -m streamlit run app.py`

1. **0:00–0:30 | Editorial Landing Page**
   - Show the magazine-cover masthead, `"Better decisions begin with better evidence."`, and live Data in Numbers strip (`1,055,238` valid records, `£19.23M` net value, `7` stress scenarios).
   - Click **Enter Workspace**.

2. **0:30–1:00 | Executive Overview (`01`)**
   - Point out the `2011-12-10` historical reference date, gross vs net revenue (`£20.91M` vs `£19.23M`), and Customer Health bar chart (`45.8%` Insufficient Evidence excluded from auto-spend).

3. **1:00–1:40 | Customer Intelligence (`03`) & Historical Replay (`04`)**
   - Show `k=2` RFM K-Means (`silhouette = 0.4186`) and look up a `Critical` customer's purchase timeline.
   - Switch to **Historical Replay**: highlight honestly that Traditional Recency (`Precision@500 = 0.682`) outperformed Personalized Inactivity (`0.638`) on the `2011-09-01` cutoff.

4. **1:40–3:30 | Decision Lab (`08` — Signature Feature)**
   - Show default config (`£5,000` budget, `£15` contact cost, `35%` margin, `10%` discount, `8%` conversion) → `333` targets, `-£1,433.95` **Negative contribution under assumptions** (break-even `11.22%`).
   - Change **Marketing Budget** to `£2,000`, **Contact Cost** to `£20`, **Ranking Strategy** to `recency`, **Discount** to `5%`, **Conversion** to `15%`.
   - Click **Apply Campaign Settings** → targets update dynamically to `100`, contribution turns **Positive contribution under assumptions**.
   - Click **Run Stress Test for Applied Settings** → show `7/7` scenarios recalculated for the new budget.

5. **3:30–4:15 | Action Centre (`09`) & Reports Centre (`10`)**
   - Open **Action Centre** to show updated traceable recommendations.
   - Export **Decision Report (Markdown / HTML)** reflecting the live `£2,000` configuration.
