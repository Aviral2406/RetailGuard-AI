"""Module 1–2: load/preprocess Online Retail II, business analytics, RFM K-Means.

Forecasting is preserved but isolated: call `weekly_forecast` only from an
optional flag. It is not required for Modules 1–4.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

log = logging.getLogger("retailguard")

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "online_retail_II (2)" / "online_retail_II.xlsx"
PROCESSED_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
CHART_DIR = OUT_DIR / "charts"
MODEL_DIR = ROOT / "models"

EXPECTED_COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]
SHEETS = ("Year 2009-2010", "Year 2010-2011")
CACHE_SCHEMA_VERSION = "retailguard-v2"
NON_PRODUCT_CODES = {
    "POST",
    "DOT",
    "M",
    "D",
    "S",
    "CRUK",
    "BANK CHARGES",
    "AMAZONFEE",
    "B",
    "C2",
    "PADS",
    "ADJUST",
    "ADJUST2",
    "TEST001",
    "TEST002",
}


def money(x: float) -> float:
    return float(round(float(x), 2))


def pct(n: float, d: float) -> float:
    if d == 0:
        return 0.0
    return float(round(100.0 * n / d, 2))


def _json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_replace(tmp: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, dest)


def parquet_available() -> bool:
    try:
        import pyarrow  # noqa: F401

        return True
    except ImportError:
        return False


def write_dataframe(path: Path, df: pd.DataFrame) -> str:
    """Write parquet when possible; pickle fallback. Atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = "parquet" if path.suffix == ".parquet" and parquet_available() else "pickle"
    if engine == "parquet":
        tmp = path.with_name(path.name + ".tmp")
        try:
            df.to_parquet(tmp, index=False)
            _atomic_replace(tmp, path)
            return "parquet"
        except Exception as exc:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            log.warning("Parquet write failed for %s (%s); falling back to pickle", path.name, exc)
    fallback = path.with_suffix(".pkl") if path.suffix == ".parquet" else path
    tmp = fallback.with_name(fallback.name + ".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(df, fh, protocol=pickle.HIGHEST_PROTOCOL)
    _atomic_replace(tmp, fallback)
    return f"pickle:{fallback.name}"


def read_dataframe(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet" and path.exists() and parquet_available():
        return pd.read_parquet(path)
    pkl = path.with_suffix(".pkl")
    if pkl.exists():
        with pkl.open("rb") as fh:
            return pickle.load(fh)
    if path.exists():
        return pd.read_parquet(path)
    raise FileNotFoundError(path)


def source_fingerprint(path: Path) -> dict[str, Any]:
    st = path.stat()
    return {
        "path": str(path),
        "size": int(st.st_size),
        "mtime": float(st.st_mtime),
        "schema_version": CACHE_SCHEMA_VERSION,
    }


def cache_is_valid(meta_path: Path, source: Path) -> bool:
    if not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    expected = source_fingerprint(source)
    return (
        meta.get("size") == expected["size"]
        and abs(float(meta.get("mtime", 0)) - expected["mtime"]) < 1e-6
        and meta.get("schema_version") == CACHE_SCHEMA_VERSION
        and meta.get("path") == expected["path"]
    )


@dataclass
class TransactionViews:
    """Logical filters over one cleaned frame — not five copies."""

    all_rows: pd.DataFrame  # after exact-duplicate removal + typing
    valid: pd.DataFrame

    @property
    def positive_purchases(self) -> pd.DataFrame:
        return self.valid.loc[self.valid["PositivePurchaseFlag"]]

    @property
    def cancellations_and_adjustments(self) -> pd.DataFrame:
        return self.valid.loc[self.valid["NegativeAdjustmentFlag"]]

    @property
    def identified_purchases(self) -> pd.DataFrame:
        return self.valid.loc[self.valid["PositivePurchaseFlag"] & ~self.valid["IsMissingCustomer"]]


def load_raw(data_path: Path = DATA_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    t0 = time.time()
    frames = []
    sheet_counts: dict[str, int] = {}
    xl = pd.ExcelFile(data_path)
    missing_sheets = [s for s in SHEETS if s not in xl.sheet_names]
    if missing_sheets:
        raise ValueError(f"Missing worksheets {missing_sheets}; found {xl.sheet_names}")
    for sheet in SHEETS:
        log.info("Loading worksheet %s", sheet)
        part = pd.read_excel(xl, sheet_name=sheet)
        missing = [c for c in EXPECTED_COLUMNS if c not in part.columns]
        if missing:
            raise ValueError(f"{sheet} missing columns {missing}; have {list(part.columns)}")
        extra = [c for c in part.columns if c not in EXPECTED_COLUMNS]
        if extra:
            log.info("%s extra columns ignored later: %s", sheet, extra)
        part = part.loc[:, EXPECTED_COLUMNS].copy()
        part["source_year_sheet"] = sheet
        sheet_counts[sheet] = int(len(part))
        frames.append(part)
        log.info("%s rows=%s", sheet, sheet_counts[sheet])
    df = pd.concat(frames, ignore_index=True)
    log.info("Combined raw rows=%s in %.1fs", len(df), time.time() - t0)
    meta = {
        "sheet_row_counts": sheet_counts,
        "raw_rows": int(len(df)),
        "load_seconds": round(time.time() - t0, 2),
    }
    return df, meta


def coerce_types(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={"Customer ID": "CustomerID"})
    issues = {}
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["Country"] = df["Country"].astype("string").str.strip()
    df["Description"] = df["Description"].astype("string")

    qty = pd.to_numeric(df["Quantity"], errors="coerce")
    issues["invalid_quantity_coerced_null"] = int(qty.isna().sum() - df["Quantity"].isna().sum())
    df["Quantity"] = qty

    price = pd.to_numeric(df["Price"], errors="coerce")
    issues["invalid_price_coerced_null"] = int(price.isna().sum() - df["Price"].isna().sum())
    df["Price"] = price

    dates = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    issues["invalid_dates"] = int(dates.isna().sum())
    df["InvoiceDate"] = dates

    cust = pd.to_numeric(df["CustomerID"], errors="coerce")
    df["CustomerID"] = cust
    return df, issues


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    n_dups = int(df.duplicated().sum())
    if n_dups:
        df = df.drop_duplicates(keep="first")
    return df, n_dups


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df
    out["Revenue"] = out["Quantity"] * out["Price"]
    inv = out["Invoice"].str.upper()
    out["CancellationFlag"] = inv.str.startswith("C", na=False)
    out["IsMissingCustomer"] = out["CustomerID"].isna()
    desc = out["Description"].fillna("").astype(str).str.strip()
    out["IsMissingDescription"] = desc.eq("") | out["Description"].isna()
    out["IsInvalidQuantity"] = out["Quantity"].isna()
    out["IsInvalidPrice"] = out["Price"].isna()
    out["IsInvalidDate"] = out["InvoiceDate"].isna()
    out["IsZeroPrice"] = out["Price"].eq(0)
    out["IsNegativePrice"] = out["Price"].lt(0)
    out["IsNegativeQuantity"] = out["Quantity"].lt(0)
    # Negative qty or C-prefix. Not every negative qty is a matched product return.
    out["NegativeAdjustmentFlag"] = out["CancellationFlag"] | out["IsNegativeQuantity"].fillna(False)
    out["PositivePurchaseFlag"] = (
        out["Quantity"].gt(0)
        & out["Price"].gt(0)
        & ~out["CancellationFlag"]
        & ~out["IsInvalidDate"]
    )
    out["IsValidRecord"] = ~(
        out["IsInvalidDate"] | out["IsInvalidQuantity"] | out["IsInvalidPrice"]
    )
    code = out["StockCode"].str.upper()
    out["IsNonProduct"] = code.isin(NON_PRODUCT_CODES) | code.str.match(r"^GIFT", na=False)
    out["Year"] = out["InvoiceDate"].dt.year
    out["Month"] = out["InvoiceDate"].dt.month
    out["YearMonth"] = out["InvoiceDate"].dt.to_period("M").astype(str)
    out["DayOfWeek"] = out["InvoiceDate"].dt.dayofweek
    out["Hour"] = out["InvoiceDate"].dt.hour
    pos_rev = out.loc[out["PositivePurchaseFlag"], "Revenue"]
    if len(pos_rev):
        hi = float(pos_rev.quantile(0.999))
        out["IsUnusualHighValue"] = out["PositivePurchaseFlag"] & out["Revenue"].ge(hi)
        out.attrs["high_value_line_threshold"] = hi
    else:
        out["IsUnusualHighValue"] = False
        out.attrs["high_value_line_threshold"] = None
    return out


def load_or_build_transactions(
    data_path: Path = DATA_PATH,
    processed_dir: Path = PROCESSED_DIR,
) -> tuple[TransactionViews, dict[str, Any]]:
    processed_dir.mkdir(parents=True, exist_ok=True)
    meta_path = processed_dir / "cache_meta.json"
    tx_path = processed_dir / "transactions.parquet"
    raw_path = processed_dir / "transactions_raw.parquet"
    use_cache = cache_is_valid(meta_path, data_path) and (
        tx_path.exists() or tx_path.with_suffix(".pkl").exists()
    ) and (raw_path.exists() or raw_path.with_suffix(".pkl").exists())
    if use_cache:
        log.info("Using processed cache (%s)", processed_dir)
        typed = read_dataframe(tx_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        views = TransactionViews(all_rows=typed, valid=typed.loc[typed["IsValidRecord"]])
        return views, meta

    log.info("Cache missing or stale — reading Excel")
    raw, load_meta = load_raw(data_path)
    write_dataframe(raw_path, raw)
    typed, coerce_issues = coerce_types(raw)
    typed, n_dups = drop_exact_duplicates(typed)
    typed = add_features(typed)
    engine = write_dataframe(tx_path, typed)
    meta = {
        **source_fingerprint(data_path),
        **load_meta,
        "coerce_issues": coerce_issues,
        "exact_duplicates_removed": n_dups,
        "rows_after_dedup": int(len(typed)),
        "cache_engine": engine,
        "high_value_line_threshold": typed.attrs.get("high_value_line_threshold"),
        "notes": (
            "Anonymous (missing Customer ID) lines are retained for revenue analytics. "
            "They are excluded from RFM and personalized risk. "
            "Unusual high-value lines are flagged at the 99.9th percentile of positive "
            "line revenue and are not deleted (wholesale orders can be genuine). "
            "Negative quantity is recorded as an adjustment; only C-prefix invoices are "
            "labelled cancellations. Parquet is used when pyarrow is installed; otherwise pickle."
        ),
    }
    _json_dump(meta_path, meta)
    views = TransactionViews(all_rows=typed, valid=typed.loc[typed["IsValidRecord"]])
    return views, meta


def data_quality_report(views: TransactionViews, load_meta: dict[str, Any]) -> dict[str, Any]:
    all_rows = views.all_rows
    valid = views.valid
    pos = views.positive_purchases
    adj = views.cancellations_and_adjustments
    identified = views.identified_purchases

    gross = float(pos["Revenue"].sum())
    neg_adj = float(adj["Revenue"].sum())
    net = float(valid["Revenue"].sum())
    anon_rev = float(valid.loc[valid["IsMissingCustomer"], "Revenue"].sum())
    identified_gross = float(identified["Revenue"].sum())

    naive_with_dups = net  # already deduped in valid; compare using pre-dedup if present
    n_dups = int(load_meta.get("exact_duplicates_removed", 0))
    raw_rows = int(load_meta.get("raw_rows", len(all_rows) + n_dups))

    abs_qty_as_sales = float((valid["Quantity"].abs() * valid["Price"].fillna(0)).sum())
    drop_anon_net = float(valid.loc[~valid["IsMissingCustomer"], "Revenue"].sum())

    impacts = sorted(
        [
            {
                "issue": "Treat cancellations/negative qty as positive sales (absolute quantity)",
                "owner_metric": "Net transaction value",
                "naive_value": money(abs_qty_as_sales),
                "corrected_value": money(net),
                "absolute_change": money(abs_qty_as_sales - net),
                "pct_of_corrected": pct(abs_qty_as_sales - net, net),
            },
            {
                "issue": "Drop missing-Customer-ID lines from sales totals",
                "owner_metric": "Net transaction value",
                "naive_value": money(drop_anon_net),
                "corrected_value": money(net),
                "absolute_change": money(net - drop_anon_net),
                "pct_of_corrected": pct(net - drop_anon_net, net),
            },
            {
                "issue": "Keep exact duplicate rows",
                "owner_metric": "Row count / duplicated revenue risk",
                "naive_value": raw_rows,
                "corrected_value": int(len(all_rows)),
                "absolute_change": n_dups,
                "pct_of_corrected": pct(n_dups, len(all_rows)),
            },
        ],
        key=lambda x: abs(float(x["absolute_change"])),
        reverse=True,
    )
    worst = impacts[0]
    date_min = valid["InvoiceDate"].min()
    date_max = valid["InvoiceDate"].max()
    return {
        "original_rows": raw_rows,
        "rows_per_worksheet": load_meta.get("sheet_row_counts"),
        "rows_after_exact_duplicate_removal": int(len(all_rows)),
        "removed_duplicate_records": n_dups,
        "valid_records": int(len(valid)),
        "invalid_dates": int(all_rows["IsInvalidDate"].sum()),
        "invalid_quantities": int(all_rows["IsInvalidQuantity"].sum()),
        "invalid_prices": int(all_rows["IsInvalidPrice"].sum()),
        "missing_customer_ids": int(all_rows["IsMissingCustomer"].sum()),
        "pct_lines_missing_customer_id": pct(int(all_rows["IsMissingCustomer"].sum()), len(all_rows)),
        "missing_descriptions": int(all_rows["IsMissingDescription"].sum()),
        "zero_price_rows": int(all_rows["IsZeroPrice"].sum()),
        "negative_price_rows": int(all_rows["IsNegativePrice"].sum()),
        "negative_quantity_rows": int(all_rows["IsNegativeQuantity"].sum()),
        "cancellation_invoice_rows": int(all_rows["CancellationFlag"].sum()),
        "negative_qty_without_C_invoice": int(
            (all_rows["IsNegativeQuantity"] & ~all_rows["CancellationFlag"]).sum()
        ),
        "C_invoice_without_negative_qty": int(
            (all_rows["CancellationFlag"] & ~all_rows["IsNegativeQuantity"]).sum()
        ),
        "unusual_high_value_positive_lines": int(all_rows["IsUnusualHighValue"].sum()),
        "high_value_line_threshold": load_meta.get("high_value_line_threshold"),
        "gross_positive_sales_value": money(gross),
        "recorded_negative_adjustments": money(neg_adj),
        "net_transaction_value": money(net),
        "anonymous_customer_revenue": money(anon_rev),
        "identified_positive_purchase_value": money(identified_gross),
        "unique_identified_customers": int(identified["CustomerID"].nunique()),
        "unique_products": int(valid["StockCode"].nunique()),
        "unique_invoices": int(valid["Invoice"].nunique()),
        "dataset_date_range": {
            "min": str(date_min),
            "max": str(date_max),
        },
        "preprocessing_metric_impacts": impacts,
        "most_consequential_issue": {
            **worst,
            "why": (
                "The largest swing in an owner-facing money metric is treating refunds/"
                "cancellations as extra positive sales. Gross vs net must stay separate; "
                "cancellations are not subtracted twice because line Revenue already carries sign."
            ),
        },
        "definitions": {
            "gross_positive_sales_value": "Sum of Quantity×Price on PositivePurchaseFlag lines (qty>0, price>0, invoice not C).",
            "recorded_negative_adjustments": "Sum of Quantity×Price on C-prefix invoices or qty<0. Not all are verified matched returns.",
            "net_transaction_value": "Sum of Quantity×Price on valid records. Revenue is transaction value, not profit.",
            "anonymous_lines": "Missing Customer ID kept in sales totals; excluded from RFM/risk.",
        },
        "cache": {
            "schema_version": load_meta.get("schema_version"),
            "engine": load_meta.get("cache_engine"),
            "parquet_available": parquet_available(),
        },
    }


def comparable_windows() -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    a0 = pd.Timestamp("2009-12-01")
    a1 = pd.Timestamp("2010-11-30 23:59:59")
    b0 = pd.Timestamp("2010-12-01")
    b1 = pd.Timestamp("2011-11-30 23:59:59")
    return a0, a1, b0, b1


def _product_description_map(df: pd.DataFrame) -> pd.Series:
    sub = df.loc[~df["IsMissingDescription"], ["StockCode", "Description", "InvoiceDate"]]
    if sub.empty:
        return pd.Series(dtype="string")
    sub = sub.sort_values("InvoiceDate")
    return sub.groupby("StockCode")["Description"].last()


def product_sales_change(valid: pd.DataFrame) -> pd.DataFrame:
    """YoY product contribution using comparable 12-month windows.

    Net ranking includes recorded negative adjustments. Gross ranking uses
    positive purchases only. Rank shift shows how cancellation handling
    changes the contribution ranking.
    """
    a0, a1, b0, b1 = comparable_windows()
    goods = valid.loc[~valid["IsNonProduct"]]
    labels = _product_description_map(goods)

    def period_sum(mask: pd.Series, value_mask: pd.Series, col: str) -> pd.Series:
        sub = goods.loc[mask & value_mask]
        return sub.groupby("StockCode")["Revenue"].sum().rename(col)

    in_a = goods["InvoiceDate"].between(a0, a1)
    in_b = goods["InvoiceDate"].between(b0, b1)
    pos = goods["PositivePurchaseFlag"]
    signed = goods["PositivePurchaseFlag"] | goods["NegativeAdjustmentFlag"]

    net_a = period_sum(in_a, signed, "NetA")
    net_b = period_sum(in_b, signed, "NetB")
    gross_a = period_sum(in_a, pos, "GrossA")
    gross_b = period_sum(in_b, pos, "GrossB")
    both = pd.concat([net_a, net_b, gross_a, gross_b], axis=1).fillna(0.0)
    both["Description"] = labels.reindex(both.index).fillna("(no description)")
    both["DeltaNet"] = both["NetB"] - both["NetA"]
    both["DeltaGross"] = both["GrossB"] - both["GrossA"]
    both["AbsDeltaNet"] = both["DeltaNet"].abs()
    both["AbsDeltaGross"] = both["DeltaGross"].abs()
    both["RankNet"] = both["AbsDeltaNet"].rank(ascending=False, method="first")
    both["RankGross"] = both["AbsDeltaGross"].rank(ascending=False, method="first")
    both["RankShift"] = both["RankGross"] - both["RankNet"]
    both = both.reset_index().rename(columns={"index": "StockCode"})
    if "StockCode" not in both.columns:
        both = both.rename(columns={both.columns[0]: "StockCode"})
    return both


def monthly_revenue_table(valid: pd.DataFrame) -> pd.DataFrame:
    pos = valid.loc[valid["PositivePurchaseFlag"]]
    adj = valid.loc[valid["NegativeAdjustmentFlag"]]
    g = pos.groupby("YearMonth").agg(
        gross_positive_sales=("Revenue", "sum"),
        positive_lines=("Invoice", "size"),
        unique_positive_invoices=("Invoice", "nunique"),
        identified_customers=("CustomerID", "nunique"),
    )
    n = valid.groupby("YearMonth").agg(net_transaction_value=("Revenue", "sum"))
    a = adj.groupby("YearMonth").agg(recorded_negative_adjustments=("Revenue", "sum"))
    out = g.join(n, how="outer").join(a, how="outer").fillna(0).reset_index()
    out["year"] = out["YearMonth"].str.slice(0, 4).astype(int)
    out["month"] = out["YearMonth"].str.slice(5, 7).astype(int)
    # Incomplete calendar months at dataset edges
    dmin = valid["InvoiceDate"].min()
    dmax = valid["InvoiceDate"].max()
    out["incomplete_month"] = False
    first_ym = str(dmin.to_period("M"))
    last_ym = str(dmax.to_period("M"))
    if dmin.day != 1:
        out.loc[out["YearMonth"] == first_ym, "incomplete_month"] = True
    month_end = dmax + pd.offsets.MonthEnd(0)
    if dmax.normalize() < month_end.normalize():
        out.loc[out["YearMonth"] == last_ym, "incomplete_month"] = True
    out["gross_positive_sales"] = out["gross_positive_sales"].map(money)
    out["net_transaction_value"] = out["net_transaction_value"].map(money)
    out["recorded_negative_adjustments"] = out["recorded_negative_adjustments"].map(money)
    return out.sort_values("YearMonth")


def country_analysis(valid: pd.DataFrame) -> pd.DataFrame:
    pos = valid.loc[valid["PositivePurchaseFlag"]]
    out = pos.groupby("Country", dropna=False).agg(
        gross_positive_sales=("Revenue", "sum"),
        unique_invoices=("Invoice", "nunique"),
        identified_customers=("CustomerID", "nunique"),
        lines=("Invoice", "size"),
    )
    net = valid.groupby("Country", dropna=False)["Revenue"].sum().rename("net_transaction_value")
    out = out.join(net).fillna(0).reset_index().sort_values("gross_positive_sales", ascending=False)
    out["gross_positive_sales"] = out["gross_positive_sales"].map(money)
    out["net_transaction_value"] = out["net_transaction_value"].map(money)
    return out


def product_analysis(valid: pd.DataFrame, change: pd.DataFrame) -> pd.DataFrame:
    pos = valid.loc[valid["PositivePurchaseFlag"] & ~valid["IsNonProduct"]]
    labels = _product_description_map(valid)
    agg = pos.groupby("StockCode").agg(
        gross_positive_sales=("Revenue", "sum"),
        quantity=("Quantity", "sum"),
        unique_invoices=("Invoice", "nunique"),
    )
    net = (
        valid.loc[~valid["IsNonProduct"] & (valid["PositivePurchaseFlag"] | valid["NegativeAdjustmentFlag"])]
        .groupby("StockCode")["Revenue"]
        .sum()
        .rename("net_transaction_value")
    )
    out = agg.join(net, how="outer").fillna(0)
    out["Description"] = labels.reindex(out.index).fillna("(no description)")
    out = out.reset_index()
    ranks = change[
        ["StockCode", "NetA", "NetB", "GrossA", "GrossB", "DeltaNet", "DeltaGross", "RankNet", "RankGross", "RankShift"]
    ]
    out = out.merge(ranks, on="StockCode", how="left")
    return out.sort_values("gross_positive_sales", ascending=False)


def compute_rfm(
    transactions: pd.DataFrame,
    reference_date: pd.Timestamp | None = None,
    historical_cutoff: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """RFM from identified positive purchases strictly before the cutoff/reference.

    Recency: calendar days from last valid purchase to reference_date.
    Frequency: distinct valid purchase invoices (same-day invoices count separately).
    Monetary: sum of valid positive purchase line values (not net of adjustments).
    """
    pos = transactions.loc[
        transactions["PositivePurchaseFlag"] & ~transactions["IsMissingCustomer"]
    ].copy()
    if historical_cutoff is not None:
        pos = pos.loc[pos["InvoiceDate"] < historical_cutoff]
        ref = pd.Timestamp(historical_cutoff)
    else:
        if reference_date is None:
            if pos.empty:
                raise ValueError("No identified positive purchases for RFM")
            ref = pos["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
        else:
            ref = pd.Timestamp(reference_date)
        pos = pos.loc[pos["InvoiceDate"] < ref]
    if pos.empty:
        return pd.DataFrame(), ref

    pos["PurchaseDate"] = pos["InvoiceDate"].dt.normalize()
    g = pos.groupby("CustomerID", sort=False)
    rfm = g.agg(
        FirstPurchaseDate=("InvoiceDate", "min"),
        LastPurchaseDate=("InvoiceDate", "max"),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
        DistinctPurchaseDates=("PurchaseDate", "nunique"),
        TotalLines=("Invoice", "size"),
    )
    rfm["Recency"] = (ref.normalize() - rfm["LastPurchaseDate"].dt.normalize()).dt.days
    rfm["CustomerTenure"] = (ref.normalize() - rfm["FirstPurchaseDate"].dt.normalize()).dt.days
    rfm["TotalOrders"] = rfm["Frequency"]
    rfm["AverageOrderValue"] = rfm["Monetary"] / rfm["Frequency"]
    rfm = rfm.loc[rfm["Frequency"] > 0]
    rfm["CustomerID"] = rfm.index.astype(int)
    rfm = rfm.reset_index(drop=True)
    rfm.attrs["reference_date"] = ref
    return rfm, ref


def _name_segments(profiles: pd.DataFrame) -> pd.Series:
    """Name clusters from relative recency/frequency/monetary — not a fixed k mapping."""
    rec_cut = profiles["recency_mean"].median()
    freq_cut = profiles["frequency_mean"].median()
    mon_cut = profiles["monetary_mean"].median()
    names = []
    for _, r in profiles.iterrows():
        recent = r["recency_mean"] <= rec_cut
        frequent = r["frequency_mean"] >= freq_cut
        valuable = r["monetary_mean"] >= mon_cut
        if recent and frequent and valuable:
            name = "Champions"
        elif recent and frequent:
            name = "Loyal Customers"
        elif recent and valuable:
            name = "Potential Loyalists"
        elif recent:
            name = "Regular Customers"
        elif frequent and valuable:
            name = "At-Risk Customers"
        elif not recent and not frequent:
            name = "Inactive Customers"
        else:
            name = "Low-Frequency Customers"
        names.append(name)
    seen: dict[str, int] = {}
    out = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n} ({seen[n]})")
    return pd.Series(out, index=profiles.index)


def fit_rfm_kmeans(
    rfm: pd.DataFrame,
    random_state: int = 42,
    k_min: int = 2,
    k_max: int = 8,
) -> dict[str, Any]:
    work = rfm.copy()
    n = len(work)
    if n < k_min * 5:
        raise ValueError(f"Too few customers ({n}) to cluster")
    feat = pd.DataFrame(
        {
            "Recency": work["Recency"].astype(float),
            "Frequency": np.log1p(work["Frequency"].astype(float)),
            "Monetary": np.log1p(work["Monetary"].clip(lower=0).astype(float)),
        }
    )
    if feat.nunique().min() <= 1:
        raise ValueError("A clustering feature is constant; cannot run K-Means")
    scaler = StandardScaler()
    X = scaler.fit_transform(feat)
    k_cap = int(min(k_max, max(k_min, n // 10)))
    rows = []
    best = None
    sil_sample = None
    sil_n = n
    if n > 8000:
        sil_n = 4000
        rng = np.random.RandomState(random_state)
        sil_sample = rng.choice(n, size=sil_n, replace=False)
    for k in range(k_min, k_cap + 1):
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = model.fit_predict(X)
        if sil_sample is None:
            sil = float(silhouette_score(X, labels))
        else:
            sil = float(silhouette_score(X[sil_sample], labels[sil_sample]))
        dbi = float(davies_bouldin_score(X, labels))
        rec = {
            "k": k,
            "inertia": float(model.inertia_),
            "silhouette": sil,
            "davies_bouldin": dbi,
            "silhouette_sample_size": sil_n,
        }
        rows.append(rec)
        if best is None or sil > best["silhouette"] + 1e-9 or (
            abs(sil - best["silhouette"]) < 1e-9 and k < best["k"]
        ):
            best = {**rec, "model": model, "labels": labels}
    work["Cluster"] = best["labels"]
    profiles = (
        work.groupby("Cluster")
        .agg(
            customers=("CustomerID", "size"),
            recency_mean=("Recency", "mean"),
            recency_median=("Recency", "median"),
            frequency_mean=("Frequency", "mean"),
            frequency_median=("Frequency", "median"),
            monetary_mean=("Monetary", "mean"),
            monetary_median=("Monetary", "median"),
            monetary_sum=("Monetary", "sum"),
            aov_mean=("AverageOrderValue", "mean"),
        )
        .reset_index()
    )
    profiles["revenue_share_pct"] = 100 * profiles["monetary_sum"] / profiles["monetary_sum"].sum()
    profiles["segment"] = _name_segments(profiles)
    seg_map = dict(zip(profiles["Cluster"].astype(int), profiles["segment"]))
    work["RFMSegment"] = work["Cluster"].map(seg_map)
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X)
    work["pca_x"] = coords[:, 0]
    work["pca_y"] = coords[:, 1]
    return {
        "rfm": work,
        "profiles": profiles,
        "evaluation": pd.DataFrame(rows),
        "chosen_k": int(best["k"]),
        "chosen_silhouette": float(best["silhouette"]),
        "chosen_inertia": float(best["inertia"]),
        "scaler": scaler,
        "kmeans": best["model"],
        "pca": pca,
        "segment_map": seg_map,
        "feature_order": ["Recency", "Frequency", "Monetary"],
        "transforms": {"Frequency": "log1p", "Monetary": "log1p", "Recency": "identity"},
        "silhouette_sampling": None if sil_sample is None else sil_n,
        "n_customers": n,
        "naming_rule": (
            "Compared to the median of cluster-level means: recent = recency_mean <= median; "
            "frequent = frequency_mean >= median; valuable = monetary_mean >= median. "
            "Champions = recent+frequent+valuable; Loyal = recent+frequent; Potential Loyalists = "
            "recent+valuable; Regular = recent; At-Risk = not recent but frequent+valuable; "
            "Inactive = not recent and not frequent; else Low-Frequency. Duplicate names get a suffix. "
            "Names describe this fit only — they are not a universal taxonomy."
        ),
    }


def business_metrics(views: TransactionViews, rfm: pd.DataFrame, change: pd.DataFrame) -> dict[str, Any]:
    valid = views.valid
    pos = views.positive_purchases
    identified = views.identified_purchases
    gross = float(pos["Revenue"].sum())
    net = float(valid["Revenue"].sum())
    orders = int(pos["Invoice"].nunique())
    aov = gross / orders if orders else 0.0
    n_cust = int(rfm["CustomerID"].nunique()) if len(rfm) else 0
    n_repeat = int((rfm["Frequency"] >= 2).sum()) if len(rfm) else 0
    n_cancel_inv = int(valid.loc[valid["CancellationFlag"], "Invoice"].nunique())
    n_all_inv = int(valid["Invoice"].nunique())
    anon_gross = float(pos.loc[pos["IsMissingCustomer"], "Revenue"].sum())
    a0, a1, b0, b1 = comparable_windows()
    net_a = float(valid.loc[valid["InvoiceDate"].between(a0, a1), "Revenue"].sum())
    net_b = float(valid.loc[valid["InvoiceDate"].between(b0, b1), "Revenue"].sum())
    gross_a = float(pos.loc[pos["InvoiceDate"].between(a0, a1), "Revenue"].sum())
    gross_b = float(pos.loc[pos["InvoiceDate"].between(b0, b1), "Revenue"].sum())

    first = identified.groupby("CustomerID")["InvoiceDate"].min().dt.to_period("M").astype(str)
    acquisition = first.value_counts().sort_index()
    observations = []
    observations.append(
        f"Gross positive sales are {money(gross):,.2f} vs net transaction value {money(net):,.2f}; "
        "the gap is recorded cancellations/adjustments plus other signed lines, not profit."
    )
    observations.append(
        f"{pct(int(pos['IsMissingCustomer'].sum()), len(pos))}% of positive-purchase lines have no Customer ID "
        f"({pct(anon_gross, gross)}% of gross positive sales). Repeat-buying and RFM ignore those lines."
    )
    if n_cust:
        observations.append(
            f"Among {n_cust} identified customers, {n_repeat} ({pct(n_repeat, n_cust)}%) have 2+ distinct purchase invoices."
        )
    observations.append(
        f"Comparable windows {a0.date()}–{a1.date()} vs {b0.date()}–{b1.date()}: "
        f"net {money(net_a):,.2f} → {money(net_b):,.2f} ({pct(net_b - net_a, net_a)}%). "
        "December 2011 after 30 Nov is excluded from YoY so both sides are 12 complete months."
    )
    top_shift = change.sort_values("AbsDeltaNet", ascending=False).head(1)
    if len(top_shift):
        r = top_shift.iloc[0]
        observations.append(
            f"Largest absolute net product move: {r['StockCode']} ({str(r['Description'])[:50]}) "
            f"Δnet={money(r['DeltaNet']):,.2f}; gross rank {int(r['RankGross'])} vs net rank {int(r['RankNet'])}."
        )
    return {
        "gross_positive_sales_value": money(gross),
        "net_transaction_value": money(net),
        "recorded_negative_adjustments": money(float(views.cancellations_and_adjustments["Revenue"].sum())),
        "total_valid_orders": orders,
        "order_definition": "Unique Invoice IDs with at least one PositivePurchaseFlag line",
        "total_identified_customers": n_cust,
        "total_valid_products": int(valid.loc[~valid["IsNonProduct"], "StockCode"].nunique()),
        "average_order_value": money(aov),
        "aov_definition": "Gross positive sales / unique positive-purchase invoices",
        "repeat_customer_rate_pct": pct(n_repeat, n_cust),
        "repeat_definition": "Identified customers with Frequency >= 2 distinct purchase invoices",
        "cancellation_rate_pct": pct(n_cancel_inv, n_all_inv),
        "cancellation_rate_definition": "Unique C-prefix invoices / unique valid invoices",
        "anonymous_share_of_gross_positive_sales_pct": pct(anon_gross, gross),
        "year_over_year": {
            "period_a": f"{a0.date()} to {a1.date()}",
            "period_b": f"{b0.date()} to {b1.date()}",
            "net_a": money(net_a),
            "net_b": money(net_b),
            "net_change_pct": pct(net_b - net_a, net_a),
            "gross_a": money(gross_a),
            "gross_b": money(gross_b),
            "gross_change_pct": pct(gross_b - gross_a, gross_a),
            "note": "Aligned 12-month windows; incomplete trailing December 2011 is not in period B.",
        },
        "product_rank_cancellation_effect": {
            "top20_abs_net_vs_gross_overlap": int(
                len(
                    set(change.nsmallest(20, "RankNet")["StockCode"]).intersection(
                        set(change.nsmallest(20, "RankGross")["StockCode"])
                    )
                )
            ),
            "mean_abs_rank_shift_among_top30_net": float(
                round(change.loc[change["RankNet"] <= 30, "RankShift"].abs().mean(), 2)
            ),
        },
        "monthly_acquisition_first_observed": {
            "note": (
                "Counts customers by month of first purchase in this dataset. "
                "That is first observed purchase, not proof the customer is new to the business."
            ),
            "by_yearmonth": {k: int(v) for k, v in acquisition.items()},
        },
        "observations": observations,
    }


def _save_fig(name: str) -> Path:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    path = CHART_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def make_analytics_charts(
    monthly: pd.DataFrame,
    products: pd.DataFrame,
    countries: pd.DataFrame,
    rfm: pd.DataFrame,
    views: TransactionViews,
    cluster_eval: pd.DataFrame,
    clustered: pd.DataFrame,
) -> list[str]:
    saved = []
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(monthly["YearMonth"], monthly["net_transaction_value"], label="Net transaction value")
    ax.plot(monthly["YearMonth"], monthly["gross_positive_sales"], label="Gross positive sales")
    ax.set_title("Monthly revenue (transaction value, not profit)")
    ax.set_xlabel("Year-month")
    ax.set_ylabel("Value")
    ax.legend()
    ax.tick_params(axis="x", rotation=60)
    saved.append(str(_save_fig("monthly_revenue_trend.png")))

    top = products.head(10)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(top["Description"].str[:40][::-1], top["gross_positive_sales"][::-1])
    ax.set_title("Top 10 products by gross positive sales")
    ax.set_xlabel("Gross positive sales")
    saved.append(str(_save_fig("top10_products.png")))

    ctop = countries.head(10)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(ctop["Country"][::-1], ctop["gross_positive_sales"][::-1])
    ax.set_title("Top 10 countries by gross positive sales")
    ax.set_xlabel("Gross positive sales")
    saved.append(str(_save_fig("country_revenue.png")))

    fig, ax = plt.subplots(figsize=(5, 4))
    n_rep = int((rfm["Frequency"] >= 2).sum())
    n_one = int((rfm["Frequency"] == 1).sum())
    ax.bar(["One-time", "Repeat (2+ invoices)"], [n_one, n_rep])
    ax.set_title("Identified customers: repeat vs one-time")
    ax.set_ylabel("Customers")
    saved.append(str(_save_fig("repeat_vs_onetime.png")))

    fig, ax = plt.subplots(figsize=(5, 4))
    gross = float(views.positive_purchases["Revenue"].sum())
    net = float(views.valid["Revenue"].sum())
    ax.bar(["Gross positive sales", "Net transaction value"], [gross, net])
    ax.set_title("Gross versus net (valid records)")
    ax.set_ylabel("Value")
    saved.append(str(_save_fig("gross_vs_net.png")))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(np.log1p(rfm["Monetary"].clip(lower=0)), bins=40)
    ax.set_title("Identified-customer spending distribution")
    ax.set_xlabel("log1p(monetary positive-purchase value)")
    ax.set_ylabel("Customers")
    saved.append(str(_save_fig("customer_spending_distribution.png")))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(cluster_eval["k"], cluster_eval["inertia"], marker="o")
    ax.set_title("K-Means elbow (inertia vs k)")
    ax.set_xlabel("k")
    ax.set_ylabel("Inertia")
    saved.append(str(_save_fig("kmeans_elbow.png")))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(cluster_eval["k"], cluster_eval["silhouette"], marker="o")
    ax.set_title("Silhouette score vs k (higher is better)")
    ax.set_xlabel("k")
    ax.set_ylabel("Silhouette")
    saved.append(str(_save_fig("kmeans_silhouette.png")))

    fig, ax = plt.subplots(figsize=(6, 5))
    for seg, part in clustered.groupby("RFMSegment"):
        ax.scatter(part["pca_x"], part["pca_y"], s=8, alpha=0.6, label=str(seg)[:24])
    ax.set_title("PCA of scaled RFM features, coloured by segment")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(fontsize=7, loc="best")
    saved.append(str(_save_fig("kmeans_pca.png")))

    fig, ax = plt.subplots(figsize=(8, 4))
    sizes = clustered["RFMSegment"].value_counts()
    ax.barh(sizes.index[::-1], sizes.values[::-1])
    ax.set_title("Customer segment sizes")
    ax.set_xlabel("Customers")
    saved.append(str(_save_fig("segment_distribution.png")))
    return saved


def weekly_forecast(df: pd.DataFrame) -> dict[str, Any]:
    """Optional chronological weekly net-value forecast. Not part of Modules 1–4."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    sales = df.loc[(df["PositivePurchaseFlag"] | df["NegativeAdjustmentFlag"]) & df["Price"].ne(0)].copy()
    sales["Week"] = sales["InvoiceDate"].dt.to_period("W-MON").dt.start_time
    series = sales.groupby("Week")["Revenue"].sum().sort_index().asfreq("7D", fill_value=0.0)
    test_n = 16
    train = series.iloc[:-test_n]
    test = series.iloc[-test_n:]
    baseline = pd.Series(
        [
            float(series.loc[t - pd.Timedelta(weeks=52)])
            if (t - pd.Timedelta(weeks=52)) in series.index
            else float(train.iloc[-1])
            for t in test.index
        ],
        index=test.index,
    )
    seasonal_periods = 52 if len(train) >= 104 else 4
    hw = ExponentialSmoothing(
        train.astype(float),
        trend="add",
        seasonal="add",
        seasonal_periods=seasonal_periods,
        initialization_method="estimated",
    ).fit(optimized=True)
    pred = pd.Series(hw.forecast(len(test)).values, index=test.index)

    def metrics(actual: pd.Series, fitted: pd.Series) -> dict[str, float]:
        err = actual.values - fitted.values
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        mape = float(np.mean(np.abs(err) / np.clip(np.abs(actual.values), 1e-9, None)) * 100)
        return {"mae": money(mae), "rmse": money(rmse), "mape_pct": round(mape, 2)}

    hw_m, base_m = metrics(test, pred), metrics(test, baseline)
    return {
        "status": "optional_isolated_from_core_pipeline",
        "measure": "Weekly net transaction value (positive purchases + recorded adjustments)",
        "train_end": str(train.index.max().date()),
        "test_start": str(test.index.min().date()),
        "test_end": str(test.index.max().date()),
        "model": f"Holt-Winters additive seasonality period={seasonal_periods}",
        "baseline": "Year-ago same week (lag 52)",
        "holt_winters_test": hw_m,
        "baseline_test": base_m,
        "winner_on_mae": "holt_winters" if hw_m["mae"] < base_m["mae"] else "baseline",
        "test_detail": [
            {
                "week": str(idx.date()),
                "actual": money(test.loc[idx]),
                "holt_winters": money(pred.loc[idx]),
                "baseline_year_ago": money(baseline.loc[idx]),
            }
            for idx in test.index
        ],
    }


def save_kmeans_bundle(fit: dict[str, Any], reference_date: pd.Timestamp) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / "rfm_kmeans.joblib"
    payload = {
        "scaler": fit["scaler"],
        "kmeans": fit["kmeans"],
        "pca": fit["pca"],
        "k": fit["chosen_k"],
        "feature_order": fit["feature_order"],
        "transforms": fit["transforms"],
        "segment_map": fit["segment_map"],
        "reference_date": str(reference_date.date()),
        "naming_rule": fit["naming_rule"],
    }
    tmp = path.with_suffix(".joblib.tmp")
    joblib.dump(payload, tmp)
    os.replace(tmp, path)
    return path
