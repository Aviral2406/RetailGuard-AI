"""11 / Methodology — Concise Technical Reference & Equations."""

from __future__ import annotations

import streamlit as st

from ui.components import page_header, section_header


def render() -> None:
    page_header(
        "11 / METHODOLOGY",
        "Algorithms, Formulas & Honest Limitations",
        "Technical reference for business stakeholders and hackathon judges.",
    )

    sections = [
        (
            "01 / DATASET PREPARATION",
            "Deduplication, cancellations, and anonymous transactions",
            "Exact duplicate rows are dropped once after type coercion. Revenue is `Quantity × Price` (transaction value, not profit). "
            "Invoices starting with `C` are labelled cancellations; other negative quantities are recorded adjustments. "
            "Lines missing `CustomerID` remain in gross/net sales totals and market basket analysis, and are excluded from RFM and personalized risk.",
        ),
        (
            "02 / RFM & K-MEANS CLUSTERING",
            "Local unsupervised segmentation",
            "Recency is days from last valid purchase to the dataset reference date (`max_date + 1 day`). Frequency is distinct positive-purchase invoices. "
            "Monetary is gross positive purchase value. K-Means is fit locally on `StandardScaler([Recency, log1p(Frequency), log1p(Monetary)])` across `k=2..8`, "
            "selecting `k` by silhouette score. Segment labels are assigned from relative cluster means.",
        ),
        (
            "03 / PERSONALIZED INACTIVITY RATIO & EVIDENCE",
            "Purchase-cycle heuristic, not churn probability",
            "Same-day invoices are collapsed to distinct calendar purchase dates before computing inter-purchase intervals. "
            "`InactivityRatio = Recency / MedianPurchaseInterval`, and `RiskScore = min(100, 25 × InactivityRatio)`. "
            "Customers with `< 3` distinct purchase dates receive `Insufficient Evidence` and are excluded from automatic retention spend. "
            "Evidence tiers (`Strong`, `Moderate`, `Limited`) reflect history length and interval coefficient of variation (CV).",
        ),
        (
            "04 / HISTORICAL REPLAY VALIDATION",
            "Leakage-free chronological evaluation",
            "Features and intervals are reconstructed strictly on `InvoiceDate < 2011-09-01`, and outcomes (`DidNotReturn`) are measured on `[2011-09-01, 2011-12-01)`. "
            "All rankers (Traditional Recency, Personalized Inactivity, Random) share the exact same eligible population. "
            "Finite-window non-return is not permanent churn.",
        ),
        (
            "05 / BUDGET OPTIMIZATION & STRESS TESTING",
            "Constrained prioritization and 7-scenario robustness",
            "Eligible At Risk / Critical customers are scored using percentile-normalized `InactivityRatio` (40%), `AverageOrderValue` (25%), `Monetary` (20%), and `Frequency` (15%), "
            "selecting up to `floor(Budget / ContactCost)` customers. Decision Stress Testing recalculates features and selections across 7 scenarios "
            "(baseline, keep duplicates, net spending, 99.9% line outlier cap, value-heavy weights, inactivity-heavy weights, stricter thresholds) and measures "
            "`BaselineOverlap`, `JaccardSimilarity`, and per-customer `SelectionStability`.",
        ),
        (
            "06 / DISCOUNT SAFETY SIMULATOR",
            "Hypothetical campaign economics",
            "`N = min(floor((Budget - FixedCost) / ContactCost), Eligible)`. `Buyers = N × ConversionRate`. "
            "`IncrementalSales = Buyers × AOV × (1 - Discount)`. `ProductCost = Buyers × AOV × (1 - Margin)`. "
            "`Contribution = IncrementalSales - ProductCost - N × ContactCost - FixedCost`. "
            "`BreakEvenConversion = (ContactSpend + FixedCost) / (N × AOV × (Margin - Discount))`. "
            "All margin, discount, and conversion inputs are hypothetical user assumptions.",
        ),
        (
            "07 / MARKET BASKET & FORECASTING",
            "Sparse invoice co-occurrence and holdout forecasting",
            "Market basket analysis deduplicates `(Invoice, StockCode)`, excludes non-product codes (`POST`, `M`, `BANK CHARGES`, etc.), and computes "
            "`Support`, `Confidence`, and `Lift`. Weekly net revenue forecasting compares Holt-Winters against a year-ago (lag 52) seasonal baseline on identical chronological holdout weeks using MAE, RMSE, and WAPE.",
        ),
    ]

    for kicker, title, body in sections:
        section_header(kicker, title)
        st.markdown(f'<p class="rg-body">{body}</p>', unsafe_allow_html=True)
        st.markdown('<hr class="rg-rule">', unsafe_allow_html=True)
