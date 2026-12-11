"""Cached data access layer for RetailGuard AI outputs and processed cache.

Uses file modification time in cache keys so stale outputs are never served.
Never trains K-Means or loads the raw Excel workbook from the UI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
PROCESSED_DIR = ROOT / "data" / "processed"


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else -1.0


@st.cache_data(show_spinner=False)
def _load_json_cached(path_str: str, mtime: float) -> dict[str, Any] | None:
    if mtime < 0:
        return None
    try:
        return json.loads(Path(path_str).read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def _load_csv_cached(path_str: str, mtime: float) -> pd.DataFrame | None:
    if mtime < 0:
        return None
    try:
        df = pd.read_csv(path_str)
        if "CustomerID" in df.columns:
            df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce")
        return df
    except Exception:
        return None


def load_json_output(filename: str) -> dict[str, Any] | None:
    path = OUT_DIR / filename
    return _load_json_cached(str(path), _mtime(path))


def load_csv_output(filename: str) -> pd.DataFrame | None:
    path = OUT_DIR / filename
    return _load_csv_cached(str(path), _mtime(path))


def get_reference_date() -> str:
    bm = load_json_output("business_metrics.json")
    if bm and "rfm" in bm and bm["rfm"].get("reference_date"):
        return str(bm["rfm"]["reference_date"])
    risk = load_csv_output("customer_risk.csv")
    if risk is not None and not risk.empty and "AnalysisReferenceDate" in risk.columns:
        return str(pd.Timestamp(risk["AnalysisReferenceDate"].iloc[0]).date())
    return "Unavailable"


@st.cache_data(show_spinner=False)
def load_customer_purchase_dates(customer_id: int, cache_mtime: float) -> pd.DataFrame | None:
    """Lazy-load purchase history for a single customer from processed parquet/pickle."""
    if cache_mtime < 0:
        return None
    try:
        import sys

        src_dir = str(ROOT / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from retail_analysis import read_dataframe

        tx = read_dataframe(PROCESSED_DIR / "transactions.parquet")
        sub = tx.loc[
            tx["IsValidRecord"]
            & tx["PositivePurchaseFlag"]
            & ~tx["IsMissingCustomer"]
            & (tx["CustomerID"] == int(customer_id)),
            ["Invoice", "InvoiceDate", "StockCode", "Description", "Quantity", "Price", "Revenue"],
        ].sort_values("InvoiceDate")
        return sub.reset_index(drop=True)
    except Exception:
        return None


def processed_cache_mtime() -> float:
    p = PROCESSED_DIR / "transactions.parquet"
    if p.exists():
        return p.stat().st_mtime
    pkl = PROCESSED_DIR / "transactions.pkl"
    return pkl.stat().st_mtime if pkl.exists() else -1.0


@st.cache_data(show_spinner=False)
def load_valid_transactions_cached(cache_mtime: float) -> pd.DataFrame | None:
    """Load valid transactions only when user explicitly triggers Stress Test recalculation."""
    if cache_mtime < 0:
        return None
    import sys

    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from retail_analysis import read_dataframe

    all_tx = read_dataframe(PROCESSED_DIR / "transactions.parquet")
    return all_tx.loc[all_tx["IsValidRecord"]]
