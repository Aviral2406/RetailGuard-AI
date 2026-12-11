"""Phase 3, Feature 5: Revenue Leakage Detector.

Reconciles gross positive sales and net transaction value without double
counting, analyzes monthly/product/country cancellations, identifies declining
products across comparable 12-month windows, and measures customer revenue
concentration.
"""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from budget_optimizer import _json_dump_strict
from retail_analysis import (
    CHART_DIR,
    OUT_DIR,
    PROCESSED_DIR,
    _product_description_map,
    comparable_windows,
    money,
    pct,
    read_dataframe,
)


def reconcile_gross_to_net(valid: pd.DataFrame) -> dict[str, Any]:
    """Mutually exclusive, collectively exhaustive reconciliation from gross to net."""
    pos_mask = valid["PositivePurchaseFlag"]
    canc_mask = valid["CancellationFlag"] & ~pos_mask
    other_neg_mask = (~valid["CancellationFlag"]) & (~pos_mask) & valid["NegativeAdjustmentFlag"]
    residual_mask = (~pos_mask) & (~valid["NegativeAdjustmentFlag"])

    gross = float(valid.loc[pos_mask, "Revenue"].sum())
    canc = float(valid.loc[canc_mask, "Revenue"].sum())
    other_neg = float(valid.loc[other_neg_mask, "Revenue"].sum())
    residual = float(valid.loc[residual_mask, "Revenue"].sum())
    net = float(valid["Revenue"].sum())
    reconciled_sum = gross + canc + other_neg + residual

    return {
        "gross_positive_sales_gbp": money(gross),
        "recorded_cancellations_gbp": money(canc),
        "other_negative_adjustments_gbp": money(other_neg),
        "other_residual_adjustments_gbp": money(residual),
        "net_transaction_value_gbp": money(net),
        "reconciliation_check_diff_gbp": money(net - reconciled_sum),
        "cancellation_share_of_gross_pct": pct(abs(canc), gross),
        "note": (
            "Partition is mutually exclusive across all valid rows. Negative adjustments "
            "are not assumed to be confirmed product returns."
        ),
    }


def monthly_leakage_table(valid: pd.DataFrame) -> pd.DataFrame:
    df = valid.copy()
    pos_mask = df["PositivePurchaseFlag"]
    canc_mask = df["CancellationFlag"] & ~pos_mask
    other_neg_mask = (~df["CancellationFlag"]) & (~pos_mask) & df["NegativeAdjustmentFlag"]

    df["gross_pos_rev"] = np.where(pos_mask, df["Revenue"], 0.0)
    df["canc_rev"] = np.where(canc_mask, df["Revenue"], 0.0)
    df["other_neg_rev"] = np.where(other_neg_mask, df["Revenue"], 0.0)

    out = (
        df.groupby("YearMonth")
        .agg(
            gross_positive_sales=("gross_pos_rev", "sum"),
            recorded_cancellations=("canc_rev", "sum"),
            other_negative_adjustments=("other_neg_rev", "sum"),
            net_transaction_value=("Revenue", "sum"),
            total_invoices=("Invoice", "nunique"),
        )
        .reset_index()
        .sort_values("YearMonth")
    )
    canc_inv = (
        df.loc[canc_mask]
        .groupby("YearMonth")["Invoice"]
        .nunique()
        .rename("cancellation_invoices")
    )
    out = out.merge(canc_inv, on="YearMonth", how="left")
    out["cancellation_invoices"] = out["cancellation_invoices"].fillna(0).astype(int)
    out["cancellation_value_pct_of_gross"] = [
        pct(abs(c), g) for c, g in zip(out["recorded_cancellations"], out["gross_positive_sales"])
    ]

    dmin, dmax = valid["InvoiceDate"].min(), valid["InvoiceDate"].max()
    first_ym = str(dmin.to_period("M"))
    last_ym = str(dmax.to_period("M"))
    out["incomplete_month"] = False
    if dmin.day != 1:
        out.loc[out["YearMonth"] == first_ym, "incomplete_month"] = True
    if dmax.normalize() < (dmax + pd.offsets.MonthEnd(0)).normalize():
        out.loc[out["YearMonth"] == last_ym, "incomplete_month"] = True

    for col in ("gross_positive_sales", "recorded_cancellations", "other_negative_adjustments", "net_transaction_value"):
        out[col] = out[col].map(money)
    return out


def product_cancellation_table(
    valid: pd.DataFrame,
    min_gross_sales: float = 1000.0,
    min_positive_invoices: int = 10,
) -> pd.DataFrame:
    goods = valid.loc[~valid["IsNonProduct"]].copy()
    labels = _product_description_map(goods)
    pos = goods.loc[goods["PositivePurchaseFlag"]]
    neg = goods.loc[goods["NegativeAdjustmentFlag"]]

    pos_agg = pos.groupby("StockCode").agg(
        gross_positive_sales=("Revenue", "sum"),
        positive_invoices=("Invoice", "nunique"),
        positive_quantity=("Quantity", "sum"),
    )
    neg_agg = neg.groupby("StockCode").agg(
        negative_adjustment_value=("Revenue", "sum"),
        negative_invoices=("Invoice", "nunique"),
        negative_quantity=("Quantity", "sum"),
    )
    out = pos_agg.join(neg_agg, how="left").fillna(0.0)
    out["Description"] = labels.reindex(out.index).fillna("(no description)")
    out = out.reset_index()
    out = out.loc[
        (out["gross_positive_sales"] >= min_gross_sales)
        & (out["positive_invoices"] >= min_positive_invoices)
    ].copy()
    out["cancellation_rate_pct"] = [
        pct(abs(n), g) for n, g in zip(out["negative_adjustment_value"], out["gross_positive_sales"])
    ]
    out["gross_positive_sales"] = out["gross_positive_sales"].map(money)
    out["negative_adjustment_value"] = out["negative_adjustment_value"].map(money)
    return out.sort_values(["negative_adjustment_value", "cancellation_rate_pct"], ascending=[True, False]).reset_index(drop=True)


def declining_products_table(
    valid: pd.DataFrame,
    min_period_a_gross: float = 500.0,
) -> pd.DataFrame:
    a0, a1, b0, b1 = comparable_windows()
    goods = valid.loc[~valid["IsNonProduct"] & valid["PositivePurchaseFlag"]].copy()
    labels = _product_description_map(valid.loc[~valid["IsNonProduct"]])

    pa = goods.loc[goods["InvoiceDate"].between(a0, a1)].groupby("StockCode").agg(
        GrossA=("Revenue", "sum"),
        OrdersA=("Invoice", "nunique"),
    )
    pb = goods.loc[goods["InvoiceDate"].between(b0, b1)].groupby("StockCode").agg(
        GrossB=("Revenue", "sum"),
        OrdersB=("Invoice", "nunique"),
    )
    out = pa.join(pb, how="left").fillna(0.0)
    out = out.loc[out["GrossA"] >= min_period_a_gross].copy()
    out["DeltaGross"] = out["GrossB"] - out["GrossA"]
    out["DeltaGrossPct"] = [pct(d, a) for d, a in zip(out["DeltaGross"], out["GrossA"])]
    out["DeltaOrders"] = out["OrdersB"] - out["OrdersA"]
    out["Description"] = labels.reindex(out.index).fillna("(no description)")
    out = out.reset_index()
    out = out.loc[(out["DeltaGross"] < 0) & (out["DeltaOrders"] < 0)].copy()
    for col in ("GrossA", "GrossB", "DeltaGross"):
        out[col] = out[col].map(money)
    return out.sort_values("DeltaGross", ascending=True).reset_index(drop=True)


def customer_concentration_table(risk_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = risk_df.loc[risk_df["Monetary"] > 0, ["CustomerID", "RFMSegment", "Monetary", "Frequency", "RiskCategory"]].copy()
    df = df.sort_values(["Monetary", "CustomerID"], ascending=[False, True]).reset_index(drop=True)
    total = float(df["Monetary"].sum()) if len(df) else 0.0
    df["Rank"] = np.arange(1, len(df) + 1)
    df["CustomerPercentile"] = df["Rank"] / len(df) * 100.0 if len(df) else 0.0
    df["CumulativeMonetary"] = df["Monetary"].cumsum()
    df["CumulativeSharePct"] = (df["CumulativeMonetary"] / total * 100.0) if total > 0 else 0.0

    n = len(df)
    top10_n = max(1, int(np.ceil(0.10 * n))) if n else 0
    top20_n = max(1, int(np.ceil(0.20 * n))) if n else 0
    stats = {
        "positive_spend_customers": n,
        "total_identified_gross_gbp": money(total),
        "top_10_pct_customers_share_pct": round(float(df.iloc[top10_n - 1]["CumulativeSharePct"]), 2) if n else 0.0,
        "top_20_pct_customers_share_pct": round(float(df.iloc[top20_n - 1]["CumulativeSharePct"]), 2) if n else 0.0,
        "top_50_customers_share_pct": round(float(df.iloc[min(50, n) - 1]["CumulativeSharePct"]), 2) if n else 0.0,
    }
    return df, stats


def make_leakage_charts(
    monthly: pd.DataFrame,
    declining: pd.DataFrame,
    concentration: pd.DataFrame,
) -> list[str]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    saved = []

    if not monthly.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(monthly["YearMonth"], monthly["recorded_cancellations"].abs(), marker="o", label="Recorded cancellations (abs)")
        ax.plot(monthly["YearMonth"], monthly["other_negative_adjustments"].abs(), marker="x", label="Other negative adjustments (abs)")
        ax.set_title("Monthly recorded cancellations and negative adjustments (GBP)")
        ax.set_ylabel("Value (GBP)")
        ax.tick_params(axis="x", rotation=60)
        ax.legend()
        plt.tight_layout()
        p = CHART_DIR / "leakage_monthly_cancellations.png"
        plt.savefig(p, dpi=120)
        plt.close()
        saved.append(str(p))

    if not declining.empty:
        top = declining.head(10)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.barh(top["Description"].str[:35][::-1], top["DeltaGross"][::-1])
        ax.set_title("Top 10 products by YoY gross sales decline (comparable 12m windows)")
        ax.set_xlabel("YoY Gross Sales Change (GBP)")
        plt.tight_layout()
        p = CHART_DIR / "leakage_declining_products.png"
        plt.savefig(p, dpi=120)
        plt.close()
        saved.append(str(p))

    if not concentration.empty:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(concentration["CustomerPercentile"], concentration["CumulativeSharePct"], label="Observed cumulative share")
        ax.plot([0, 100], [0, 100], linestyle="--", color="gray", label="Equal distribution")
        ax.set_title("Customer revenue concentration (identified positive spend)")
        ax.set_xlabel("Cumulative % of Customers (sorted by spend)")
        ax.set_ylabel("Cumulative % of Historical Spend")
        ax.legend()
        plt.tight_layout()
        p = CHART_DIR / "leakage_customer_concentration.png"
        plt.savefig(p, dpi=120)
        plt.close()
        saved.append(str(p))

    return saved


def run_revenue_leakage(
    valid_tx: pd.DataFrame | None = None,
    risk_df: pd.DataFrame | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    if valid_tx is None:
        all_tx = read_dataframe(PROCESSED_DIR / "transactions.parquet")
        valid_tx = all_tx.loc[all_tx["IsValidRecord"]]
    if risk_df is None:
        risk_df = pd.read_csv(OUT_DIR / "customer_risk.csv")

    reconciliation = reconcile_gross_to_net(valid_tx)
    monthly = monthly_leakage_table(valid_tx)
    prod_canc = product_cancellation_table(valid_tx)
    declining = declining_products_table(valid_tx)
    concentration, conc_stats = customer_concentration_table(risk_df)

    # Country cancellation summary
    pos_c = valid_tx.loc[valid_tx["PositivePurchaseFlag"]].groupby("Country")["Revenue"].sum().rename("gross")
    canc_c = valid_tx.loc[valid_tx["CancellationFlag"] & ~valid_tx["PositivePurchaseFlag"]].groupby("Country")["Revenue"].sum().rename("canc")
    c_tbl = pd.concat([pos_c, canc_c], axis=1).fillna(0.0)
    c_tbl = c_tbl.loc[c_tbl["gross"] >= 5000.0].copy()
    c_tbl["cancellation_rate_pct"] = [pct(abs(c), g) for c, g in zip(c_tbl["canc"], c_tbl["gross"])]
    top_countries = c_tbl.sort_values("cancellation_rate_pct", ascending=False).head(10).reset_index().to_dict(orient="records")

    at_risk_spend = float(risk_df.loc[risk_df["RiskCategory"] == "At Risk", "Monetary"].sum())
    crit_spend = float(risk_df.loc[risk_df["RiskCategory"] == "Critical", "Monetary"].sum())

    charts: list[str] = []
    if write_outputs:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        monthly.to_csv(OUT_DIR / "monthly_leakage.csv", index=False)
        prod_canc.to_csv(OUT_DIR / "product_cancellation_analysis.csv", index=False)
        declining.to_csv(OUT_DIR / "declining_products.csv", index=False)
        concentration.to_csv(OUT_DIR / "customer_revenue_concentration.csv", index=False)
        charts = make_leakage_charts(monthly, declining, concentration)

    summary = {
        "status": "completed",
        "reconciliation": reconciliation,
        "customer_concentration": conc_stats,
        "at_risk_and_critical_historical_spend": {
            "at_risk_historical_spend_gbp": money(at_risk_spend),
            "critical_historical_spend_gbp": money(crit_spend),
            "combined_historical_spend_gbp": money(at_risk_spend + crit_spend),
            "caveat": "Historical positive spend of inactive-flagged customers, not guaranteed lost or recoverable revenue.",
        },
        "declining_products_count": int(len(declining)),
        "high_cancellation_products_count": int(len(prod_canc)),
        "top_cancellation_countries_min_5k": top_countries,
        "charts": charts,
    }
    if write_outputs:
        _json_dump_strict(OUT_DIR / "revenue_leakage_summary.json", summary)

    return {
        "summary": summary,
        "monthly_leakage": monthly,
        "product_cancellations": prod_canc,
        "declining_products": declining,
        "customer_concentration": concentration,
    }
