"""SYNTHETIC unit checks for interval, risk, and leakage rules.

These rows are synthetic test fixtures, not Online Retail II observations.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from customer_risk import MIN_DISTINCT_DATES_FOR_PERSONALIZED, build_customer_risk, purchase_intervals
from retail_analysis import compute_rfm


def _synth_purchases() -> pd.DataFrame:
    """SYNTHETIC: customers A/B/C with known intervals; D is one-time; E same-day double invoice."""
    rows = []

    def add(cid, dates, invoices_per_day=1):
        for i, d in enumerate(dates):
            for j in range(invoices_per_day if i == 0 else 1):
                rows.append(
                    {
                        "CustomerID": cid,
                        "Invoice": f"{cid}-{i}-{j}",
                        "InvoiceDate": pd.Timestamp(d) + pd.Timedelta(hours=j),
                        "Quantity": 1,
                        "Price": 10.0,
                        "Revenue": 10.0,
                        "PositivePurchaseFlag": True,
                        "IsMissingCustomer": False,
                        "CancellationFlag": False,
                        "NegativeAdjustmentFlag": False,
                    }
                )

    add(1001, ["2011-01-01", "2011-01-06", "2011-01-11", "2011-01-16"])  # every 5 days
    add(1002, ["2011-01-01", "2011-03-02", "2011-05-01"])  # ~60 days
    add(1003, ["2011-01-20"])  # one-time
    add(1004, ["2011-01-01"], invoices_per_day=2)  # same calendar date, two invoices
    return pd.DataFrame(rows)


def test_same_day_does_not_create_zero_interval():
    iv = purchase_intervals(_synth_purchases())
    assert (iv["MeanPurchaseInterval"].dropna() == 0).sum() == 0
    row = iv.loc[iv["CustomerID"] == 1004].iloc[0]
    assert int(row["DistinctPurchaseDates"]) == 1
    assert int(row["ObservedIntervals"]) == 0


def test_one_time_insufficient_not_critical():
    tx = _synth_purchases()
    rfm, ref = compute_rfm(tx, reference_date=pd.Timestamp("2011-02-15"))
    risk = build_customer_risk(rfm, tx.loc[tx["InvoiceDate"] < ref], ref)
    one = risk.loc[risk["CustomerID"] == 1003].iloc[0]
    assert one["RiskCategory"] == "Insufficient Evidence"
    assert pd.isna(one["RiskScore"])
    assert pd.isna(one["InactivityRatio"])


def test_overdue_ratio_for_regular_buyer():
    tx = _synth_purchases()
    ref = pd.Timestamp("2011-02-15")
    rfm, ref = compute_rfm(tx, reference_date=ref)
    risk = build_customer_risk(rfm, tx.loc[tx["InvoiceDate"] < ref], ref)
    a = risk.loc[risk["CustomerID"] == 1001].iloc[0]
    assert int(a["DistinctPurchaseDates"]) >= MIN_DISTINCT_DATES_FOR_PERSONALIZED
    assert abs(float(a["MedianPurchaseInterval"]) - 5.0) < 1e-9
    # last buy 2011-01-16, ref 2011-02-15 → recency 30; ratio 30/5 = 6
    assert int(a["Recency"]) == 30
    assert abs(float(a["InactivityRatio"]) - 6.0) < 1e-9
    assert a["RiskCategory"] == "Critical"
    assert float(a["RiskScore"]) == 100.0  # capped; uncapped ratio remains 6


def test_rfm_frequency_counts_same_day_invoices():
    tx = _synth_purchases()
    rfm, ref = compute_rfm(tx, reference_date=pd.Timestamp("2011-02-15"))
    f = rfm.loc[rfm["CustomerID"] == 1004, "Frequency"].iloc[0]
    assert int(f) == 2  # two invoices on the same date


def test_historical_cutoff_excludes_future_purchases():
    tx = _synth_purchases()
    future = pd.DataFrame(
        [
            {
                "CustomerID": 1001,
                "Invoice": "FUTURE",
                "InvoiceDate": pd.Timestamp("2011-09-10"),
                "Quantity": 1,
                "Price": 10.0,
                "Revenue": 10.0,
                "PositivePurchaseFlag": True,
                "IsMissingCustomer": False,
                "CancellationFlag": False,
                "NegativeAdjustmentFlag": False,
            }
        ]
    )
    all_tx = pd.concat([tx, future], ignore_index=True)
    cutoff = pd.Timestamp("2011-02-15")
    rfm_hist, _ = compute_rfm(all_tx, historical_cutoff=cutoff)
    last = rfm_hist.loc[rfm_hist["CustomerID"] == 1001, "LastPurchaseDate"].iloc[0]
    assert pd.Timestamp(last) < cutoff
    assert pd.Timestamp(last).date().isoformat() == "2011-01-16"


if __name__ == "__main__":
    tests = [
        test_same_day_does_not_create_zero_interval,
        test_one_time_insufficient_not_critical,
        test_overdue_ratio_for_regular_buyer,
        test_rfm_frequency_counts_same_day_invoices,
        test_historical_cutoff_excludes_future_purchases,
    ]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("All SYNTHETIC tests passed")
