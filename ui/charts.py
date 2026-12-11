"""Editorial Plotly visualization builders for RetailGuard AI."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ui.labels import label_scenario
from ui.theme import get_tokens


def _apply_editorial_layout(fig: go.Figure, theme_mode: str, title: str = "", height: int = 380) -> go.Figure:
    t = get_tokens(theme_mode)
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Barlow Condensed, Bahnschrift Condensed, sans-serif", size=20, color=t["ink"]),
            x=0.0,
            xanchor="left",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, Segoe UI, sans-serif", size=12, color=t["graphite"]),
        height=height,
        margin=dict(l=16, r=16, t=48 if title else 20, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(bgcolor=t["surface"], font_color=t["ink"], bordercolor=t["ash"]),
    )
    fig.update_xaxes(showgrid=False, linecolor=t["ash"], tickcolor=t["ash"], zeroline=False)
    fig.update_yaxes(
        showgrid=True,
        gridcolor=t["ash"],
        gridwidth=0.5,
        linecolor=t["ash"],
        zeroline=False,
    )
    return fig


def chart_monthly_revenue(monthly: pd.DataFrame, theme_mode: str) -> go.Figure:
    t = get_tokens(theme_mode)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly["YearMonth"],
            y=monthly["gross_positive_sales"],
            mode="lines",
            name="Gross positive sales",
            line=dict(color=t["graphite"], width=1.8, dash="dot"),
            hovertemplate="%{x}<br>Gross: £%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["YearMonth"],
            y=monthly["net_transaction_value"],
            mode="lines+markers",
            name="Net transaction value",
            line=dict(color=t["cobalt"], width=2.8),
            marker=dict(size=5, color=t["cobalt"]),
            hovertemplate="%{x}<br>Net: £%{y:,.2f}<extra></extra>",
        )
    )
    return _apply_editorial_layout(fig, theme_mode, "Monthly gross vs net transaction value (GBP)", height=380)


def chart_risk_distribution(risk_counts: dict[str, int], theme_mode: str) -> go.Figure:
    t = get_tokens(theme_mode)
    order = ["Healthy", "Needs Attention", "At Risk", "Critical", "Insufficient Evidence"]
    vals = [int(risk_counts.get(k, 0)) for k in order]
    total = sum(vals) or 1
    pcts = [100.0 * v / total for v in vals]
    colors = [t["sem_pos"], t["graphite"], t["sem_warn"], t["sem_neg"], t["ash"]]
    labels = [f"{v:,} ({p:.1f}%)" for v, p in zip(vals, pcts)]

    fig = go.Figure(
        go.Bar(
            x=vals[::-1],
            y=order[::-1],
            orientation="h",
            marker_color=colors[::-1],
            text=labels[::-1],
            textposition="outside",
            hovertemplate="%{y}: %{x:,} customers<extra></extra>",
        )
    )
    fig = _apply_editorial_layout(fig, theme_mode, "Customer Inactivity Risk Distribution", height=320)
    fig.update_xaxes(range=[0, max(vals) * 1.25 if vals else 10])
    return fig


def chart_waterfall_reconciliation(rec: dict[str, Any], theme_mode: str) -> go.Figure:
    t = get_tokens(theme_mode)
    x = [
        "Gross Positive Sales",
        "Recorded Cancellations",
        "Other Neg. Adjustments",
        "Other Residuals",
        "Net Transaction Value",
    ]
    y = [
        float(rec.get("gross_positive_sales_gbp", 0.0)),
        float(rec.get("recorded_cancellations_gbp", 0.0)),
        float(rec.get("other_negative_adjustments_gbp", 0.0)),
        float(rec.get("other_residual_adjustments_gbp", 0.0)),
        float(rec.get("net_transaction_value_gbp", 0.0)),
    ]
    measure = ["absolute", "relative", "relative", "relative", "total"]
    fig = go.Figure(
        go.Waterfall(
            x=x,
            y=y,
            measure=measure,
            increasing=dict(marker=dict(color=t["cobalt"])),
            decreasing=dict(marker=dict(color=t["sem_neg"])),
            totals=dict(marker=dict(color=t["ink"])),
            connector=dict(line=dict(color=t["ash"], width=1)),
            text=[f"£{v/1e6:.2f}M" for v in y],
            textposition="outside",
        )
    )
    return _apply_editorial_layout(fig, theme_mode, "Gross-to-net transaction value reconciliation (GBP)", height=380)


def chart_cluster_eval(eval_df: pd.DataFrame, theme_mode: str) -> go.Figure:
    t = get_tokens(theme_mode)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=eval_df["k"],
            y=eval_df["silhouette"],
            mode="lines+markers+text",
            name="Silhouette score",
            text=[f"{v:.3f}" for v in eval_df["silhouette"]],
            textposition="top center",
            line=dict(color=t["cobalt"], width=2.5),
            marker=dict(size=7, color=t["cobalt"]),
        )
    )
    return _apply_editorial_layout(fig, theme_mode, "Optimal Number of Customer Segments (Silhouette Score)", height=320)


def chart_pca_segments(rfm_df: pd.DataFrame, theme_mode: str) -> go.Figure:
    t = get_tokens(theme_mode)
    fig = go.Figure()
    if "pca_x" not in rfm_df.columns or "pca_y" not in rfm_df.columns:
        return _apply_editorial_layout(fig, theme_mode, "PCA projection unavailable", height=320)
    palette = [t["cobalt"], t["graphite"], t["sem_warn"], t["sem_neg"], t["ink"]]
    for i, (seg, part) in enumerate(rfm_df.groupby("RFMSegment")):
        sample = part.head(1500)
        fig.add_trace(
            go.Scatter(
                x=sample["pca_x"],
                y=sample["pca_y"],
                mode="markers",
                name=str(seg),
                marker=dict(size=5, opacity=0.65, color=palette[i % len(palette)]),
                hovertemplate=f"{seg}<br>PC1=%{{x:.2f}}, PC2=%{{y:.2f}}<extra></extra>",
            )
        )
    return _apply_editorial_layout(fig, theme_mode, "Customer Segment Separation by Purchase Behavior", height=340)


def chart_replay_comparison(metrics_df: pd.DataFrame, metric_col: str, title: str, theme_mode: str) -> go.Figure:
    t = get_tokens(theme_mode)
    fig = go.Figure()
    styles = {
        "traditional_recency": dict(color=t["cobalt"], width=2.8, dash="solid"),
        "personalized_inactivity": dict(color=t["ink"], width=2.2, dash="solid"),
        "random": dict(color=t["muted"], width=1.6, dash="dash"),
    }
    labels = {
        "traditional_recency": "Traditional Recency (Days Since Last Order)",
        "personalized_inactivity": "Personalized Purchase-Cycle Ratio",
        "random": "Random Selection (Baseline)",
    }
    for method in ("traditional_recency", "personalized_inactivity", "random"):
        sub = metrics_df.loc[metrics_df["method"] == method].sort_values("actual_k")
        if sub.empty:
            continue
        st_cfg = styles[method]
        fig.add_trace(
            go.Scatter(
                x=sub["actual_k"],
                y=sub[metric_col],
                mode="lines+markers",
                name=labels[method],
                line=st_cfg,
                marker=dict(size=7),
            )
        )
    return _apply_editorial_layout(fig, theme_mode, title, height=340)


def chart_stress_overlap(scenario_df: pd.DataFrame, theme_mode: str) -> go.Figure:
    t = get_tokens(theme_mode)
    ev = scenario_df.loc[scenario_df["status"] == "evaluated"].copy()
    fig = go.Figure()
    if ev.empty:
        return _apply_editorial_layout(fig, theme_mode, "No evaluated stress scenarios", height=320)
    y_labels = [label_scenario(s) for s in ev["scenario_label"][::-1]]
    fig.add_trace(
        go.Bar(
            x=ev["baseline_overlap_pct"][::-1],
            y=y_labels,
            orientation="h",
            name="Overlap with Standard Plan (%)",
            marker_color=t["cobalt"],
            text=[f"{v:.1f}%" for v in ev["baseline_overlap_pct"][::-1]],
            textposition="outside",
        )
    )
    fig = _apply_editorial_layout(fig, theme_mode, "Customer List Stability Across Stress Scenarios (% Overlap)", height=340)
    fig.update_xaxes(range=[0, 115])
    return fig


def chart_discount_sensitivity_heatmap(sens_df: pd.DataFrame, theme_mode: str) -> go.Figure:
    t = get_tokens(theme_mode)
    if sens_df.empty:
        return _apply_editorial_layout(go.Figure(), theme_mode, "Sensitivity grid unavailable", height=340)
    piv = sens_df.pivot(
        index="incremental_conversion_rate",
        columns="discount_rate",
        values="estimated_contribution_gbp",
    )
    x_labels = [f"{c*100:.0f}%" for c in piv.columns]
    y_labels = [f"{r*100:.0f}%" for r in piv.index]
    z = piv.values
    text = [[f"£{v:,.0f}" for v in row] for row in z]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            text=text,
            texttemplate="%{text}",
            colorscale=[[0.0, t["sem_neg"]], [0.5, t["surface"]], [1.0, t["cobalt"]]],
            zmid=0.0,
            hovertemplate="Discount %{x} | Conv %{y}<br>Contribution: £%{z:,.2f}<extra></extra>",
        )
    )
    fig = _apply_editorial_layout(fig, theme_mode, "Hypothetical contribution sensitivity (Discount vs Conversion)", height=380)
    fig.update_xaxes(title_text="Proposed Discount Rate")
    fig.update_yaxes(title_text="Assumed Incremental Conversion Rate")
    return fig


def chart_migration_sankey(sankey_data: dict[str, Any], theme_mode: str) -> go.Figure:
    t = get_tokens(theme_mode)
    nodes = sankey_data.get("nodes", [])
    links = sankey_data.get("links", [])
    if not nodes or not links:
        return _apply_editorial_layout(go.Figure(), theme_mode, "Migration Sankey unavailable", height=340)
    fig = go.Figure(
        go.Sankey(
            node=dict(
                pad=18,
                thickness=18,
                line=dict(color=t["ash"], width=1),
                label=nodes,
                color=[t["cobalt"] if "Champions" in n else t["graphite"] for n in nodes],
            ),
            link=dict(
                source=[lk["source"] for lk in links],
                target=[lk["target"] for lk in links],
                value=[lk["value"] for lk in links],
                color="rgba(36, 71, 213, 0.22)" if theme_mode == "light" else "rgba(120, 146, 255, 0.25)",
            ),
        )
    )
    return _apply_editorial_layout(fig, theme_mode, "Segment migration flow (Earlier -> Later snapshot)", height=380)


def chart_concentration_curve(conc_df: pd.DataFrame, theme_mode: str) -> go.Figure:
    t = get_tokens(theme_mode)
    sample = conc_df.iloc[::max(1, len(conc_df) // 250)]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sample["CustomerPercentile"],
            y=sample["CumulativeSharePct"],
            mode="lines",
            name="Observed spend share",
            line=dict(color=t["cobalt"], width=2.6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 100],
            y=[0, 100],
            mode="lines",
            name="Equal distribution",
            line=dict(color=t["muted"], width=1.4, dash="dash"),
        )
    )
    fig = _apply_editorial_layout(fig, theme_mode, "Customer revenue concentration curve", height=340)
    fig.update_xaxes(title_text="Cumulative % of Identified Customers")
    fig.update_yaxes(title_text="Cumulative % of Historical Spend")
    return fig


def chart_market_basket_top(rules_df: pd.DataFrame, theme_mode: str) -> go.Figure:
    t = get_tokens(theme_mode)
    top = rules_df.head(12)
    labels = [f"{r['AntecedentStockCode']} → {r['ConsequentStockCode']}" for _, r in top.iterrows()]
    fig = go.Figure(
        go.Bar(
            x=top["Lift"][::-1],
            y=labels[::-1],
            orientation="h",
            marker_color=t["cobalt"],
            text=[f"{v:.1f}x" for v in top["Lift"][::-1]],
            textposition="outside",
        )
    )
    return _apply_editorial_layout(fig, theme_mode, "Top product associations by Lift (co-occurrence, not causal)", height=380)


def chart_forecast_holdout(fc_df: pd.DataFrame, theme_mode: str) -> go.Figure:
    t = get_tokens(theme_mode)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fc_df["week"],
            y=fc_df["actual"],
            mode="lines+markers",
            name="Actual Net Sales",
            line=dict(color=t["ink"], width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_df["week"],
            y=fc_df["baseline_year_ago"],
            mode="lines+markers",
            name="Previous Year's Sales Pattern",
            line=dict(color=t["cobalt"], width=2.2, dash="solid"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_df["week"],
            y=fc_df["holt_winters"],
            mode="lines+markers",
            name="Seasonal Trend Forecast",
            line=dict(color=t["graphite"], width=1.8, dash="dot"),
        )
    )
    return _apply_editorial_layout(fig, theme_mode, "Weekly Net Sales: Actual vs. Historical Testing Forecasts (£)", height=360)


def chart_customer_timeline(cust_tx: pd.DataFrame, ref_date: str, theme_mode: str) -> go.Figure:
    t = get_tokens(theme_mode)
    if "PurchaseDate" in cust_tx.columns:
        daily = cust_tx.loc[:, ["PurchaseDate", "Revenue"]].copy()
        daily["PurchaseDate"] = pd.to_datetime(daily["PurchaseDate"])
    else:
        daily = cust_tx.groupby(cust_tx["InvoiceDate"].dt.normalize())["Revenue"].sum().reset_index()
        daily = daily.rename(columns={"InvoiceDate": "PurchaseDate"})
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=daily["PurchaseDate"],
            y=daily["Revenue"],
            marker_color=t["cobalt"],
            name="Purchase day spend",
            hovertemplate="%{x|%Y-%m-%d}<br>Spend: £%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_vline(x=ref_date, line_width=1.5, line_dash="dash", line_color=t["sem_neg"])
    return _apply_editorial_layout(fig, theme_mode, "Individual purchase history timeline (GBP)", height=280)
