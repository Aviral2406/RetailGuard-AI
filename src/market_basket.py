"""Phase 3, Feature 7: Market Basket Analysis.

Identifies products frequently purchased together at the invoice level using
sparse pair counting (no dense one-hot matrix). Missing CustomerIDs remain
eligible when the invoice is a valid positive purchase. Non-product StockCodes
are excluded.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from budget_optimizer import _json_dump_strict
from retail_analysis import (
    CHART_DIR,
    OUT_DIR,
    PROCESSED_DIR,
    _product_description_map,
    read_dataframe,
)


def compute_association_rules(
    valid_tx: pd.DataFrame,
    min_support: float = 0.01,
    min_confidence: float = 0.25,
    min_lift: float = 2.0,
    min_cooccurrence: int = 50,
    max_basket_items: int = 50,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute pairwise association rules from valid positive-purchase invoices."""
    pos = valid_tx.loc[valid_tx["PositivePurchaseFlag"] & ~valid_tx["IsNonProduct"]].copy()
    if pos.empty:
        return pd.DataFrame(), {"total_eligible_baskets": 0, "candidate_products": 0}

    labels = _product_description_map(pos).to_dict()
    baskets_df = pos.loc[:, ["Invoice", "StockCode"]].drop_duplicates()
    total_baskets = int(baskets_df["Invoice"].nunique())
    if total_baskets == 0:
        return pd.DataFrame(), {"total_eligible_baskets": 0, "candidate_products": 0}

    item_counts = baskets_df["StockCode"].value_counts()
    min_item_count = max(int(min_cooccurrence), int(min_support * total_baskets))
    # Ensure at least min_support * total_baskets when min_cooccurrence is smaller
    min_item_count = max(1, int(min_support * total_baskets))
    freq_items = set(item_counts.loc[item_counts >= min_item_count].index.astype(str))

    filtered = baskets_df.loc[baskets_df["StockCode"].isin(freq_items)]
    grouped = filtered.groupby("Invoice")["StockCode"].apply(lambda s: sorted(set(s.astype(str))))

    pair_counts: Counter[tuple[str, str]] = Counter()
    skipped_large_baskets = 0
    for items in grouped:
        if len(items) < 2:
            continue
        if len(items) > max_basket_items:
            skipped_large_baskets += 1
            continue
        pair_counts.update(combinations(items, 2))

    rules = []
    for (a, b), co_cnt in pair_counts.items():
        if co_cnt < min_cooccurrence:
            continue
        supp_ab = co_cnt / total_baskets
        if supp_ab < min_support:
            continue
        cnt_a = int(item_counts[a])
        cnt_b = int(item_counts[b])
        supp_a = cnt_a / total_baskets
        supp_b = cnt_b / total_baskets

        for ant, con, cnt_ant, supp_con in ((a, b, cnt_a, supp_b), (b, a, cnt_b, supp_a)):
            conf = co_cnt / cnt_ant
            lift = conf / supp_con if supp_con > 0 else 0.0
            if conf >= min_confidence and lift >= min_lift:
                ant_desc = str(labels.get(ant, "(no description)"))
                con_desc = str(labels.get(con, "(no description)"))
                rules.append(
                    {
                        "AntecedentStockCode": ant,
                        "AntecedentDescription": ant_desc,
                        "ConsequentStockCode": con,
                        "ConsequentDescription": con_desc,
                        "CooccurrenceCount": int(co_cnt),
                        "Support": round(float(supp_ab), 6),
                        "Confidence": round(float(conf), 6),
                        "Lift": round(float(lift), 4),
                        "RecommendationExplanation": (
                            f"Customers buying {ant} ({ant_desc[:28]}) also bought {con} ({con_desc[:28]}) "
                            f"in {conf*100:.1f}% of those invoices (Lift={lift:.2f}x, n={co_cnt}). "
                            "Candidate for bundle testing; association does not prove causal uplift."
                        ),
                    }
                )

    rules_df = pd.DataFrame(rules)
    if not rules_df.empty:
        rules_df = rules_df.sort_values(
            ["Lift", "CooccurrenceCount", "Confidence"], ascending=[False, False, False]
        ).reset_index(drop=True)

    meta = {
        "total_eligible_baskets": total_baskets,
        "candidate_products_above_min_support": int(len(freq_items)),
        "skipped_large_baskets_gt_max_items": int(skipped_large_baskets),
        "max_basket_items_cap": int(max_basket_items),
        "thresholds": {
            "min_support": float(min_support),
            "min_confidence": float(min_confidence),
            "min_lift": float(min_lift),
            "min_cooccurrence": int(min_cooccurrence),
        },
    }
    return rules_df, meta


def make_basket_chart(rules_df: pd.DataFrame) -> str:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    top = rules_df.head(12)
    labels = [
        f"{r['AntecedentStockCode']} -> {r['ConsequentStockCode']}" for _, r in top.iterrows()
    ]
    ax.barh(labels[::-1], top["Lift"][::-1])
    ax.set_title("Top product association rules by Lift (co-occurrence, not causal lift)")
    ax.set_xlabel("Lift")
    plt.tight_layout()
    p = CHART_DIR / "market_basket_top_associations.png"
    plt.savefig(p, dpi=120)
    plt.close()
    return str(p)


def run_market_basket(
    valid_tx: pd.DataFrame | None = None,
    min_support: float = 0.01,
    min_confidence: float = 0.25,
    min_lift: float = 2.0,
    min_cooccurrence: int = 50,
    write_outputs: bool = True,
) -> dict[str, Any]:
    if valid_tx is None:
        all_tx = read_dataframe(PROCESSED_DIR / "transactions.parquet")
        valid_tx = all_tx.loc[all_tx["IsValidRecord"]]

    rules_df, meta = compute_association_rules(
        valid_tx,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        min_cooccurrence=min_cooccurrence,
    )

    # Deduplicated undirected product bundles (top rule per unordered pair)
    if not rules_df.empty:
        pair_key = [
            tuple(sorted((str(a), str(b))))
            for a, b in zip(rules_df["AntecedentStockCode"], rules_df["ConsequentStockCode"])
        ]
        bundles_df = rules_df.assign(_pair=pair_key).drop_duplicates(subset=["_pair"]).drop(columns=["_pair"]).head(50)
    else:
        bundles_df = rules_df.copy()

    chart_path = ""
    if write_outputs:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        rules_df.to_csv(OUT_DIR / "association_rules.csv", index=False)
        bundles_df.to_csv(OUT_DIR / "product_bundles.csv", index=False)
        if not rules_df.empty:
            chart_path = make_basket_chart(rules_df)

    network_edges = (
        rules_df.head(50)[
            ["AntecedentStockCode", "ConsequentStockCode", "CooccurrenceCount", "Support", "Confidence", "Lift"]
        ].to_dict(orient="records")
        if not rules_df.empty
        else []
    )

    summary = {
        "status": "completed",
        **meta,
        "rules_found": int(len(rules_df)),
        "bundle_candidates": int(len(bundles_df)),
        "network_edges_top50": network_edges,
        "caveat": "Invoice-level co-occurrence does not prove that offering a bundle causes incremental sales.",
        "charts": [chart_path] if chart_path else [],
    }
    if write_outputs:
        _json_dump_strict(OUT_DIR / "market_basket_summary.json", summary)

    return {
        "summary": summary,
        "rules": rules_df,
        "bundles": bundles_df,
    }
