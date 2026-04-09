"""
Reusable Plotly visualisation helpers.

All functions return go.Figure objects so callers can further customise
before displaying or saving.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ── Theme ──────────────────────────────────────────────────────────────────────

_PALETTE = px.colors.qualitative.Plotly
_LAYOUT  = dict(
    template="plotly_white",
    font=dict(family="Inter, Arial, sans-serif", size=13),
    margin=dict(l=60, r=40, t=60, b=50),
)


def _apply_layout(fig: go.Figure, **kwargs) -> go.Figure:
    fig.update_layout(**{**_LAYOUT, **kwargs})
    return fig


# ── Activity over time ─────────────────────────────────────────────────────────

def activity_over_time(
    df: pd.DataFrame,
    ts_col: str = "timestamp_utc",
    freq: str = "ME",
    title: str = "Activity Over Time",
    color_col: str | None = None,
) -> go.Figure:
    """
    Line chart of event counts aggregated by `freq` (e.g. 'ME' = month-end).
    Optionally broken out by a categorical column for multi-series comparison.
    """
    period = df[ts_col].dt.to_period(freq).dt.to_timestamp()

    if color_col:
        agg = (
            df.assign(_period=period)
            .groupby(["_period", color_col])
            .size()
            .reset_index(name="count")
            .rename(columns={"_period": "date"})
        )
        fig = px.line(agg, x="date", y="count", color=color_col,
                      title=title, color_discrete_sequence=_PALETTE)
    else:
        agg = (
            df.assign(_period=period)
            .groupby("_period")
            .size()
            .reset_index(name="count")
            .rename(columns={"_period": "date"})
        )
        fig = px.line(agg, x="date", y="count", title=title)

    return _apply_layout(fig, xaxis_title="", yaxis_title="Events per Period")


# ── Hour-of-day × day-of-week heatmap ─────────────────────────────────────────

def hour_heatmap(
    df: pd.DataFrame,
    ts_col: str = "timestamp_utc",
    title: str = "When Am I Most Active?",
) -> go.Figure:
    """Heatmap of event counts by hour of day (x) and day of week (y)."""
    _DOW = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    pivot = (
        df.assign(hour=df[ts_col].dt.hour, dow=df[ts_col].dt.day_name())
        .groupby(["dow", "hour"])
        .size()
        .reset_index(name="count")
        .pivot(index="dow", columns="hour", values="count")
        .reindex(_DOW)
        .fillna(0)
    )

    fig = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=[f"{h:02d}:00" for h in pivot.columns],
            y=pivot.index.tolist(),
            colorscale="Blues",
            hovertemplate="Hour: %{x}<br>Day: %{y}<br>Events: %{z}<extra></extra>",
        )
    )
    return _apply_layout(fig, title=title, xaxis_title="Hour of Day (UTC)", yaxis_title="")


# ── Topic stacked-area chart ───────────────────────────────────────────────────

def topic_evolution(
    df: pd.DataFrame,
    topic_col: str = "dominant_topic",
    topic_labels: list[str] | None = None,
    ts_col: str = "timestamp_utc",
    freq: str = "QE",
    title: str = "How My Search Interests Evolved",
    top_n_topics: int = 8,
) -> go.Figure:
    """
    Stacked area chart showing topic share over time.

    Keeps only the `top_n_topics` most common topics and groups the rest
    into 'Other' to avoid visual clutter.
    """
    df = df.copy()
    df["period"] = df[ts_col].dt.to_period(freq).dt.to_timestamp()

    # Keep only top N topics
    top_topics = df[topic_col].value_counts().head(top_n_topics).index.tolist()
    df["_topic_display"] = df[topic_col].apply(
        lambda t: (topic_labels[t] if topic_labels and t < len(topic_labels) else f"Topic {t}")
        if t in top_topics
        else "Other"
    )

    pivot = (
        df.groupby(["period", "_topic_display"])
        .size()
        .unstack(fill_value=0)
    )
    pivot = pivot.div(pivot.sum(axis=1), axis=0)

    fig = px.area(
        pivot.reset_index(),
        x="period",
        y=pivot.columns.tolist(),
        title=title,
        color_discrete_sequence=_PALETTE,
    )
    return _apply_layout(
        fig,
        xaxis_title="",
        yaxis_title="Share of Searches",
        legend_title="Topic",
        yaxis_tickformat=".0%",
    )


# ── Cross-surface Sankey ───────────────────────────────────────────────────────

def cross_surface_sankey(
    pairs_df: pd.DataFrame,
    top_n: int = 10,
    title: str = "Search → YouTube Cross-Surface Journeys",
) -> go.Figure:
    """
    Sankey diagram showing which search queries flow into which YouTube channels.

    Nodes: top search queries (left) + top YouTube channels (right)
    Links: pair volume
    """
    if pairs_df.empty:
        return go.Figure()

    flows = (
        pairs_df.groupby(["search_query", "channel"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(top_n * 3)
    )

    queries  = flows["search_query"].unique().tolist()
    channels = flows["channel"].dropna().unique().tolist()
    all_nodes = queries + channels
    node_idx  = {n: i for i, n in enumerate(all_nodes)}

    fig = go.Figure(
        go.Sankey(
            node=dict(
                label=all_nodes,
                color=["#4C72B0"] * len(queries) + ["#DD8452"] * len(channels),
                pad=15,
                thickness=20,
            ),
            link=dict(
                source=[node_idx[r.search_query] for _, r in flows.iterrows()],
                target=[node_idx[r.channel] for _, r in flows.iterrows() if r.channel in node_idx],
                value=flows["count"].tolist(),
            ),
        )
    )
    return _apply_layout(fig, title=title)


# ── Top-N bar chart ────────────────────────────────────────────────────────────

def top_n_bar(
    series: pd.Series,
    n: int = 20,
    title: str = "",
    x_label: str = "Count",
    y_label: str = "",
    color: str = "#4C72B0",
) -> go.Figure:
    """Horizontal bar chart of the top N values in a Series."""
    counts = series.value_counts().head(n).sort_values()
    fig = go.Figure(
        go.Bar(
            x=counts.values,
            y=counts.index.astype(str),
            orientation="h",
            marker_color=color,
        )
    )
    return _apply_layout(fig, title=title, xaxis_title=x_label, yaxis_title=y_label)


# ── Satisfaction score scatter ─────────────────────────────────────────────────

def satisfaction_scatter(
    scores_df: pd.DataFrame,
    title: str = "Video Intent-Satisfaction Scores",
) -> go.Figure:
    """
    Scatter plot of watch_count vs satisfaction_score, coloured by channel.
    Highlights videos that are both frequently watched AND highly satisfying.
    """
    fig = px.scatter(
        scores_df,
        x="watch_count",
        y="satisfaction_score",
        color="channel",
        hover_data=["watch_title", "satisfied_count"],
        size="watch_count",
        title=title,
    )
    fig.add_hline(y=0.5, line_dash="dot", line_color="grey",
                  annotation_text="Neutral (50%)", annotation_position="right")
    return _apply_layout(
        fig,
        xaxis_title="Times Watched",
        yaxis_title="Intent Satisfaction Score",
        showlegend=True,
    )
