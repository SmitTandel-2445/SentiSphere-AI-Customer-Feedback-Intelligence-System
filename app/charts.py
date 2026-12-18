"""Theme-aware Plotly figure builders for real dataset and model analytics."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go

from app.theme import get_plotly_template, get_theme_colors


def _apply_base_layout(fig: go.Figure, height: int = 320, margin: Dict[str, int] | None = None) -> go.Figure:
    """Apply the active theme's Plotly template and clean spacing."""
    template = get_plotly_template()
    fig.update_layout(
        **template,
        height=height,
        margin=margin or {"l": 16, "r": 24, "t": 24, "b": 16},
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def build_sentiment_donut(summary: Dict[str, object]) -> go.Figure:
    """Create a sentiment distribution donut chart."""
    colors = get_theme_colors()
    labels = ["Positive", "Neutral", "Negative"]
    values = [
        int(summary.get("positive", 0)),
        int(summary.get("neutral", 0)),
        int(summary.get("negative", 0)),
    ]
    palette = [colors["positive"], colors["neutral"], colors["negative"]]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.62,
                marker={"colors": palette, "line": {"color": colors["bg_card"], "width": 2}},
                textinfo="percent",
                textfont={"size": 12, "color": colors["text_primary"]},
                hovertemplate="<b>%{label}</b><br>Reviews: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    total_val = int(summary.get("total", 0))
    fig.add_annotation(
        text=f"<b>{total_val:,}</b><br><span style='font-size:11px'>Reviews</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 17, "color": colors["text_primary"]},
    )
    _apply_base_layout(fig, height=300, margin={"l": 10, "r": 10, "t": 16, "b": 10})
    fig.update_layout(legend={"orientation": "h", "y": -0.08, "x": 0.5, "xanchor": "center"})
    return fig


def build_sentiment_breakdown_bar(summary: Dict[str, object]) -> go.Figure:
    """Create a horizontal percentage breakdown bar chart for sentiment classes."""
    colors = get_theme_colors()
    labels = ["Negative", "Neutral", "Positive"]
    pcts = [
        float(summary.get("negative_pct", 0.0)),
        float(summary.get("neutral_pct", 0.0)),
        float(summary.get("positive_pct", 0.0)),
    ]
    counts = [
        int(summary.get("negative", 0)),
        int(summary.get("neutral", 0)),
        int(summary.get("positive", 0)),
    ]
    bar_colors = [colors["negative"], colors["neutral"], colors["positive"]]

    fig = go.Figure(
        go.Bar(
            x=pcts,
            y=labels,
            orientation="h",
            marker={"color": bar_colors, "line": {"width": 0}},
            text=[f"{p:.1f}% ({c:,})" for p, c in zip(pcts, counts)],
            textposition="auto",
            textfont={"color": colors["text_primary"], "size": 12},
            hovertemplate="<b>%{y}</b><br>Share: %{x:.1f}%<extra></extra>",
        )
    )
    _apply_base_layout(fig, height=300, margin={"l": 16, "r": 24, "t": 16, "b": 28})
    fig.update_xaxes(range=[0, max(pcts + [40]) * 1.25], title_text="Share of Reviews (%)")
    fig.update_yaxes(showgrid=False)
    return fig


def build_topic_bar_chart(topics_df: pd.DataFrame) -> go.Figure:
    """Create a horizontal bar chart of discovered topics sorted by review count."""
    colors = get_theme_colors()
    label_col = "topic_label" if "topic_label" in topics_df.columns else "topic"
    ordered = topics_df.sort_values("reviews", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=ordered["reviews"],
            y=ordered[label_col],
            orientation="h",
            marker={"color": colors["accent"]},
            text=[f"{int(v):,}" for v in ordered["reviews"]],
            textposition="outside",
            textfont={"color": colors["text_secondary"], "size": 11},
            hovertemplate="<b>%{y}</b><br>Reviews: %{x:,}<extra></extra>",
        )
    )
    _apply_base_layout(fig, height=max(300, min(460, len(ordered) * 42 + 80)), margin={"l": 16, "r": 56, "t": 16, "b": 28})
    max_reviews = int(ordered["reviews"].max()) if not ordered.empty else 10
    fig.update_xaxes(title_text="Review Count", range=[0, max(10, int(max_reviews * 1.18))])
    fig.update_yaxes(showgrid=False)
    return fig


def build_sentiment_trend_chart(trend_df: pd.DataFrame) -> go.Figure:
    """Create a multi-line sentiment trend chart from actual timestamped review counts."""
    colors = get_theme_colors()
    fig = go.Figure()
    series = [
        ("Positive", colors["positive"]),
        ("Neutral", colors["neutral"]),
        ("Negative", colors["negative"]),
    ]
    for col, color in series:
        if col in trend_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=trend_df["period"],
                    y=trend_df[col],
                    mode="lines+markers",
                    name=col,
                    line={"color": color, "width": 2.4},
                    marker={"size": 6, "color": color},
                )
            )
    _apply_base_layout(fig, height=310, margin={"l": 16, "r": 16, "t": 16, "b": 32})
    fig.update_xaxes(showgrid=False, title_text="Period")
    fig.update_yaxes(title_text="Review Count")
    fig.update_layout(legend={"orientation": "h", "y": 1.12, "x": 1, "xanchor": "right"})
    return fig


def build_keyword_bar_chart(df: pd.DataFrame, tone: str = "accent", height: int = 320) -> go.Figure:
    """Create a readable horizontal bar chart for keyword frequencies."""
    colors = get_theme_colors()
    bar_color = colors.get(tone, colors["accent"])
    ordered = df.sort_values("frequency", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=ordered["frequency"],
            y=ordered["keyword"],
            orientation="h",
            marker={"color": bar_color},
            text=[f"{int(v):,}" for v in ordered["frequency"]],
            textposition="outside",
            textfont={"color": colors["text_secondary"], "size": 11},
            hovertemplate="<b>%{y}</b><br>Mentions: %{x:,}<extra></extra>",
        )
    )
    _apply_base_layout(fig, height=height, margin={"l": 16, "r": 52, "t": 12, "b": 28})
    max_freq = int(ordered["frequency"].max()) if not ordered.empty else 10
    fig.update_xaxes(title_text="Document Frequency", range=[0, max(10, int(max_freq * 1.18))])
    fig.update_yaxes(showgrid=False)
    return fig


def build_confusion_matrix_heatmap(labels: List[str], matrix: List[List[int]]) -> go.Figure:
    """Create a confusion matrix heatmap from actual test-set counts."""
    colors = get_theme_colors()
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=labels,
            y=labels,
            colorscale=[
                [0.0, colors["bg_secondary"]],
                [0.5, colors["border"]],
                [1.0, colors["accent"]],
            ],
            text=[[f"{val:,}" for val in row] for row in matrix],
            texttemplate="%{text}",
            textfont={"size": 14, "color": colors["text_primary"]},
            showscale=False,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z:,}<extra></extra>",
        )
    )
    _apply_base_layout(fig, height=320, margin={"l": 24, "r": 24, "t": 20, "b": 36})
    fig.update_xaxes(title_text="Predicted Label", side="bottom", showgrid=False)
    fig.update_yaxes(title_text="Actual Label", autorange="reversed", showgrid=False)
    return fig
