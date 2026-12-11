"""SYNTHETIC unit tests for Phase 3 Business Intelligence modules.

Tests Revenue Leakage, Customer Migration, and Market Basket Analysis
using small synthetic fixtures only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from customer_migration import run_customer_migration
from market_basket import compute_association_rules
from retail_analysis import add_features, coerce_types, drop_exact_duplicates
from revenue_leakage import reconcile_gross_to_net


def _synth_raw_tx() -> pd.DataFrame:
    """SYNTHETIC transactions with positive sales, C-cancellations, negative qty, and missing CID."""
    rows = [
        # Positive sale, identified
        {"Invoice": "500001", "StockCode": "A1", "Description": "Item A1", "Quantity": 2, "InvoiceDate": "2010-10-01 10:00", "Price": 10.0, "Customer ID": 1001, "Country": "United Kingdom"},
        {"Invoice": "500001", "StockCode": "B1", "Description": "Item B1", "Quantity": 1, "InvoiceDate": "2010-10-01 10:00", "Price": 20.0, "Customer ID": 1001, "Country": "United Kingdom"},
        # Duplicate A1 within same invoice 500002 (different qty/price so not exact row dup)
        {"Invoice": "500002", "StockCode": "A1", "Description": "Item A1", "Quantity": 1, "InvoiceDate": "2010-10-02 11:00", "Price": 10.0, "Customer ID": None, "Country": "United Kingdom"},
        {"Invoice": "500002", "StockCode": "A1", "Description": "Item A1", "Quantity": 3, "InvoiceDate": "2010-10-02 11:05", "Price": 10.0, "Customer ID": None, "Country": "United Kingdom"},
        {"Invoice": "500002", "StockCode": "B1", "Description": "Item B1", "Quantity": 1, "InvoiceDate": "2010-10-02 11:05", "Price": 20.0, "Customer ID": None, "Country": "United Kingdom"},
        # Non-product POST line
        {"Invoice": "500002", "StockCode": "POST", "Description": "POSTAGE", "Quantity": 1, "InvoiceDate": "2010-10-02 11:05", "Price": 15.0, "Customer ID": None, "Country": "United Kingdom"},
        # Cancellation C-invoice
        {"Invoice": "C500003", "StockCode": "A1", "Description": "Item A1", "Quantity": -1, "InvoiceDate": "2010-10-03 12:00", "Price": 10.0, "Customer ID": 1001, "Country": "United Kingdom"},
        # Non-C negative adjustment
        {"Invoice": "500004", "StockCode": "B1", "Description": "Item B1", "Quantity": -1, "InvoiceDate": "2010-10-04 12:00", "Price": 20.0, "Customer ID": 1001, "Country": "United Kingdom"},
    ]
    typed, _ = coerce_types(pd.DataFrame(rows))
    typed, _ = drop_exact_duplicates(typed)
    return add_features(typed)


def test_revenue_leakage_reconciliation():
    tx = _synth_raw_tx()
    valid = tx.loc[tx["IsValidRecord"]]
    rec = reconcile_gross_to_net(valid)
    # Gross = 2*10 + 1*20 + 1*10 + 3*10 + 1*20 + 1*15 = 115
    # Canc = -10, OtherNeg = -20, Net = 85
    assert abs(rec["gross_positive_sales_gbp"] - 115.0) < 1e-6
    assert abs(rec["recorded_cancellations_gbp"] - (-10.0)) < 1e-6
    assert abs(rec["other_negative_adjustments_gbp"] - (-20.0)) < 1e-6
    assert abs(rec["net_transaction_value_gbp"] - 85.0) < 1e-6
    assert abs(rec["reconciliation_check_diff_gbp"]) < 1e-9


def test_market_basket_dedup_and_metrics():
    tx = _synth_raw_tx()
    valid = tx.loc[tx["IsValidRecord"]]
    rules, meta = compute_association_rules(
        valid, min_support=0.5, min_confidence=0.5, min_lift=0.5, min_cooccurrence=2
    )
    # 2 positive invoices (500001, 500002 - missing CID 500002 is included!), POST excluded
    assert meta["total_eligible_baskets"] == 2
    assert not rules.empty
    assert "POST" not in set(rules["AntecedentStockCode"])
    assert "POST" not in set(rules["ConsequentStockCode"])
    # A1 and B1 co-occur in 2/2 baskets -> Support=1.0, Confidence=1.0, Lift=1.0
    row = rules.iloc[0]
    assert int(row["CooccurrenceCount"]) == 2
    assert abs(float(row["Support"]) - 1.0) < 1e-6
    assert abs(float(row["Confidence"]) - 1.0) < 1e-6
    assert abs(float(row["Lift"]) - 1.0) < 1e-6


def test_customer_migration_no_future_leakage():
    # Create 12 synthetic customers across 2010-08 to 2011-10
    rows = []
    for cid in range(1, 13):
        # Varied recency and frequency before 2011-06-01 so RFM features are non-constant
        base_dates = ["2010-09-01", "2010-12-01", "2011-03-01"]
        if cid % 2 == 0:
            base_dates.append("2011-05-15")
        if cid % 3 == 0:
            base_dates.append("2011-04-10")
        for d in base_dates:
            rows.append(
                {
                    "CustomerID": cid,
                    "Invoice": f"E-{cid}-{d}",
                    "InvoiceDate": pd.Timestamp(d),
                    "Quantity": cid,
                    "Price": 50.0,
                    "Revenue": float(cid * 50.0),
                    "PositivePurchaseFlag": True,
                    "IsMissingCustomer": False,
                }
            )
        # Half stay active in [2011-06-01, 2011-09-01), half also have future 2011-10-01
        if cid <= 6:
            rows.append(
                {
                    "CustomerID": cid,
                    "Invoice": f"L-{cid}",
                    "InvoiceDate": pd.Timestamp("2011-08-01"),
                    "Quantity": cid * 2,
                    "Price": 50.0,
                    "Revenue": float(cid * 100.0),
                    "PositivePurchaseFlag": True,
                    "IsMissingCustomer": False,
                }
            )
        # Future after later_date=2011-09-01 (must be ignored!)
        rows.append(
            {
                "CustomerID": cid,
                "Invoice": f"F-{cid}",
                "InvoiceDate": pd.Timestamp("2011-10-15"),
                "Quantity": 100,
                "Price": 100.0,
                "Revenue": 10000.0,
                "PositivePurchaseFlag": True,
                "IsMissingCustomer": False,
            }
        )
    ident_df = pd.DataFrame(rows)
    res = run_customer_migration(
        ident_df,
        earlier_date=pd.Timestamp("2011-06-01"),
        later_date=pd.Timestamp("2011-09-01"),
        window_days=365,
        write_outputs=False,
    )
    mig = res["migration"]
    assert res["summary"]["comparable_cohort_customers"] == 12
    # Verify future 10,000.0 purchase on 2011-10-15 did not enter LaterMonetary (max without future is 5*12*50 = 3000)
    assert mig["LaterMonetary"].max() < 5000.0
    assert abs(float(mig.loc[mig["CustomerID"] == 12, "LaterMonetary"].iloc[0]) - 3000.0) < 1e-6


if __name__ == "__main__":
    tests = [
        test_revenue_leakage_reconciliation,
        test_market_basket_dedup_and_metrics,
        test_customer_migration_no_future_leakage,
    ]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("All SYNTHETIC business intelligence tests passed")
