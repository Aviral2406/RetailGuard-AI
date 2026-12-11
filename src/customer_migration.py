"""Phase 3, Feature 6: Customer Migration Analysis.

Tracks how customer segments and personalized risk evolve between two
historical snapshots (default 2011-06-01 and 2011-09-01) using comparable
fixed-length observation windows and a single reference K-Means pipeline fit
strictly on the earlier snapshot (no future leakage).
"""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from budget_optimizer import _json_dump_strict
from customer_risk import build_customer_risk
from retail_analysis import (
    CHART_DIR,
    OUT_DIR,
    PROCESSED_DIR,
    compute_rfm,
    fit_rfm_kmeans,
    money,
    read_dataframe,
)

DEFAULT_EARLIER_SNAPSHOT = pd.Timestamp("2011-06-01")
DEFAULT_LATER_SNAPSHOT = pd.Timestamp("2011-09-01")
DEFAULT_WINDOW_DAYS = 365


def _snapshot_features(
    identified_purchases: pd.DataFrame,
    snapshot_date: pd.Timestamp,
    window_days: int = DEFAULT_WINDOW_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconstruct RFM and risk strictly from [snapshot_date - window_days, snapshot_date)."""
    start = snapshot_date - pd.Timedelta(days=window_days)
    win_tx = identified_purchases.loc[
        (identified_purchases["InvoiceDate"] >= start)
        & (identified_purchases["InvoiceDate"] < snapshot_date)
    ]
    rfm, ref = compute_rfm(win_tx, reference_date=snapshot_date)
    if rfm.empty:
        return rfm, pd.DataFrame()
    risk = build_customer_risk(rfm, win_tx, ref)
    return rfm, risk


def _apply_reference_kmeans(
    rfm_df: pd.DataFrame,
    fit: dict[str, Any],
) -> pd.DataFrame:
    """Apply earlier-snapshot scaler, K-Means centroids, and segment_map to another snapshot."""
    work = rfm_df.copy()
    if work.empty:
        work["Cluster"] = pd.Series(dtype=int)
        work["RFMSegment"] = pd.Series(dtype=str)
        return work
    feat = pd.DataFrame(
        {
            "Recency": work["Recency"].astype(float),
            "Frequency": np.log1p(work["Frequency"].astype(float)),
            "Monetary": np.log1p(work["Monetary"].clip(lower=0).astype(float)),
        }
    )
    X = fit["scaler"].transform(feat)
    labels = fit["kmeans"].predict(X)
    work["Cluster"] = labels
    work["RFMSegment"] = work["Cluster"].map(fit["segment_map"])
    return work


def _segment_quality_order(profiles: pd.DataFrame) -> dict[str, int]:
    """Rank segments from lowest value/activity (0) to highest based on actual cluster means."""
    prof = profiles.copy()
    prof["composite"] = (
        prof["monetary_mean"].rank(pct=True)
        + prof["frequency_mean"].rank(pct=True)
        - prof["recency_mean"].rank(pct=True)
    )
    prof = prof.sort_values("composite", ascending=True).reset_index(drop=True)
    return {str(seg): int(idx) for idx, seg in enumerate(prof["segment"])}


def make_migration_heatmap(matrix: pd.DataFrame) -> str:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    vals = matrix.values.astype(float)
    im = ax.imshow(vals, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_xticklabels(matrix.columns, rotation=25, ha="right", fontsize=8)
    ax.set_yticklabels(matrix.index, fontsize=8)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{int(vals[i, j])}", ha="center", va="center", color="black", fontsize=9)
    ax.set_title("Customer segment migration matrix (earlier -> later snapshot)")
    ax.set_xlabel("Later Snapshot Segment")
    ax.set_ylabel("Earlier Snapshot Segment")
    fig.colorbar(im, ax=ax, label="Customers")
    plt.tight_layout()
    p = CHART_DIR / "customer_migration_heatmap.png"
    plt.savefig(p, dpi=120)
    plt.close()
    return str(p)


def run_customer_migration(
    identified_purchases: pd.DataFrame | None = None,
    earlier_date: pd.Timestamp = DEFAULT_EARLIER_SNAPSHOT,
    later_date: pd.Timestamp = DEFAULT_LATER_SNAPSHOT,
    window_days: int = DEFAULT_WINDOW_DAYS,
    write_outputs: bool = True,
) -> dict[str, Any]:
    if identified_purchases is None:
        all_tx = read_dataframe(PROCESSED_DIR / "transactions.parquet")
        valid = all_tx.loc[all_tx["IsValidRecord"]]
        identified_purchases = valid.loc[valid["PositivePurchaseFlag"] & ~valid["IsMissingCustomer"]]

    dmin = identified_purchases["InvoiceDate"].min()
    dmax = identified_purchases["InvoiceDate"].max()
    if earlier_date <= dmin or later_date > dmax + pd.Timedelta(days=1) or earlier_date >= later_date:
        raise ValueError(
            f"Snapshots {earlier_date.date()} -> {later_date.date()} not supported by data range [{dmin.date()}, {dmax.date()}]"
        )

    rfm_early, risk_early = _snapshot_features(identified_purchases, earlier_date, window_days)
    rfm_late, risk_late = _snapshot_features(identified_purchases, later_date, window_days)

    # Fit K-Means ONLY on earlier snapshot, apply identically to later snapshot
    ref_fit = fit_rfm_kmeans(rfm_early)
    early_seg = ref_fit["rfm"][["CustomerID", "RFMSegment", "Cluster"]].merge(
        risk_early[["CustomerID", "Recency", "Frequency", "Monetary", "InactivityRatio", "RiskCategory", "EvidenceLevel"]],
        on="CustomerID",
        how="inner",
    )
    late_clustered = _apply_reference_kmeans(rfm_late, ref_fit)
    late_seg = late_clustered[["CustomerID", "RFMSegment", "Cluster"]].merge(
        risk_late[["CustomerID", "Recency", "Frequency", "Monetary", "InactivityRatio", "RiskCategory", "EvidenceLevel"]],
        on="CustomerID",
        how="inner",
    )

    seg_order = _segment_quality_order(ref_fit["profiles"])
    best_seg = max(seg_order, key=seg_order.get)

    early_ids = set(early_seg["CustomerID"].astype(int))
    late_ids = set(late_seg["CustomerID"].astype(int))
    both_ids = sorted(early_ids & late_ids)
    new_later_ids = sorted(late_ids - early_ids)
    dormant_later_ids = sorted(early_ids - late_ids)

    e_sub = early_seg.loc[early_seg["CustomerID"].isin(both_ids)].rename(
        columns={
            "RFMSegment": "EarlierSegment",
            "Cluster": "EarlierCluster",
            "Recency": "EarlierRecency",
            "Frequency": "EarlierFrequency",
            "Monetary": "EarlierMonetary",
            "InactivityRatio": "EarlierInactivityRatio",
            "RiskCategory": "EarlierRiskCategory",
            "EvidenceLevel": "EarlierEvidenceLevel",
        }
    )
    l_sub = late_seg.loc[late_seg["CustomerID"].isin(both_ids)].rename(
        columns={
            "RFMSegment": "LaterSegment",
            "Cluster": "LaterCluster",
            "Recency": "LaterRecency",
            "Frequency": "LaterFrequency",
            "Monetary": "LaterMonetary",
            "InactivityRatio": "LaterInactivityRatio",
            "RiskCategory": "LaterRiskCategory",
            "EvidenceLevel": "LaterEvidenceLevel",
        }
    )
    mig = e_sub.merge(l_sub, on="CustomerID", how="inner")

    directions = []
    risk_inc = []
    for _, row in mig.iterrows():
        eo = seg_order.get(str(row["EarlierSegment"]), 0)
        lo = seg_order.get(str(row["LaterSegment"]), 0)
        if lo > eo:
            directions.append("Improved")
        elif lo < eo:
            directions.append("Deteriorated")
        else:
            directions.append("Maintained Favourable" if str(row["EarlierSegment"]) == best_seg else "Maintained")
        er = row["EarlierInactivityRatio"]
        lr = row["LaterInactivityRatio"]
        risk_inc.append(bool(pd.notna(er) and pd.notna(lr) and float(lr) > float(er)))

    mig["MigrationDirection"] = directions
    mig["PersonalizedRiskIncreased"] = risk_inc
    mig["MonetaryDelta"] = (mig["LaterMonetary"] - mig["EarlierMonetary"]).map(money)

    deteriorating = mig.loc[
        (mig["MigrationDirection"] == "Deteriorated")
        | ((mig["EarlierSegment"] == best_seg) & mig["PersonalizedRiskIncreased"])
    ].sort_values(["EarlierMonetary", "CustomerID"], ascending=[False, True]).reset_index(drop=True)

    matrix = pd.crosstab(mig["EarlierSegment"], mig["LaterSegment"])

    # Sankey-compatible nodes & links
    e_labels = [f"Earlier: {s}" for s in matrix.index]
    l_labels = [f"Later: {s}" for s in matrix.columns]
    sankey_nodes = e_labels + l_labels
    sankey_links = []
    for i, es in enumerate(matrix.index):
        for j, ls in enumerate(matrix.columns):
            val = int(matrix.loc[es, ls])
            if val > 0:
                sankey_links.append(
                    {
                        "source": i,
                        "target": len(e_labels) + j,
                        "source_label": e_labels[i],
                        "target_label": l_labels[j],
                        "value": val,
                    }
                )

    chart_path = ""
    if write_outputs:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        mig.to_csv(OUT_DIR / "customer_migration.csv", index=False)
        matrix.reset_index().to_csv(OUT_DIR / "migration_matrix.csv", index=False)
        deteriorating.to_csv(OUT_DIR / "deteriorating_customers.csv", index=False)
        chart_path = make_migration_heatmap(matrix)

    dir_counts = mig["MigrationDirection"].value_counts().to_dict() if not mig.empty else {}
    summary = {
        "status": "completed",
        "earlier_snapshot": str(earlier_date.date()),
        "later_snapshot": str(later_date.date()),
        "observation_window_days": int(window_days),
        "comparable_cohort_customers": int(len(mig)),
        "newly_observed_later_customers": int(len(new_later_ids)),
        "dormant_no_purchase_later_window": int(len(dormant_later_ids)),
        "migration_direction_counts": {str(k): int(v) for k, v in dir_counts.items()},
        "deteriorating_or_risk_escalated_count": int(len(deteriorating)),
        "personalized_risk_increased_count": int(mig["PersonalizedRiskIncreased"].sum()) if not mig.empty else 0,
        "segment_quality_order": seg_order,
        "sankey": {"nodes": sankey_nodes, "links": sankey_links},
        "methodology_note": (
            "Reference K-Means scaler and centroids fit strictly on earlier snapshot and applied "
            "unchanged to later snapshot over equal 365-day observation windows."
        ),
        "charts": [chart_path] if chart_path else [],
    }
    if write_outputs:
        _json_dump_strict(OUT_DIR / "migration_summary.json", summary)

    return {
        "summary": summary,
        "migration": mig,
        "matrix": matrix,
        "deteriorating": deteriorating,
    }
