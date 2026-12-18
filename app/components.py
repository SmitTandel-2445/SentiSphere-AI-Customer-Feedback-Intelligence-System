"""Reusable UI components and Lucide SVG helpers for the Streamlit application."""

from __future__ import annotations

import base64
import html
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import pandas as pd
import streamlit as st

from config.settings import APP_SHORT_NAME, APP_TAGLINE, ICONS_DIR, LOGO_PATH


def render_html_block(markup: str) -> None:
    """Render HTML safely via st.markdown without CommonMark blank-line/indent code-block issues."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def card_container(key: str):
    """Return a Streamlit container styled identically to .fi-card across both Dark and Light modes."""
    return st.container(key=f"fi_card_{key}")


@lru_cache(maxsize=64)
def _read_svg(icon_name: str) -> str:
    """Load an SVG file from assets/icons/ if available."""
    svg_path = ICONS_DIR / f"{icon_name}.svg"
    if not svg_path.exists():
        return ""
    return svg_path.read_text(encoding="utf-8")


def render_icon(
    name: str,
    size: int = 18,
    color: str = "currentColor",
    stroke_width: float = 1.85,
) -> str:
    """Return a single-line inline Lucide SVG string scaled and styled for the active theme."""
    raw_svg = _read_svg(name)
    if not raw_svg:
        return ""
    svg = re.sub(r"<!--.*?-->", "", raw_svg, flags=re.DOTALL).strip()
    svg = re.sub(r'width="[^"]*"', f'width="{size}"', svg, count=1)
    svg = re.sub(r'height="[^"]*"', f'height="{size}"', svg, count=1)
    svg = re.sub(r'stroke="[^"]*"', f'stroke="{color}"', svg, count=1)
    svg = re.sub(r'stroke-width="[^"]*"', f'stroke-width="{stroke_width}"', svg, count=1)
    svg = re.sub(r"\s+", " ", svg).strip()
    return svg


@lru_cache(maxsize=8)
def _read_svg_data_uri(svg_path_str: str) -> str:
    """Load an SVG file as a base64 data URI for reliable inline image rendering."""
    path = Path(svg_path_str)
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def render_svg_image(
    svg_path: Path,
    alt: str,
    width: int = 240,
    css_class: str = "",
) -> str:
    """Return an HTML img tag for a local SVG illustration or logo."""
    data_uri = _read_svg_data_uri(str(svg_path))
    if not data_uri:
        return ""
    cls_attr = f' class="{html.escape(css_class)}"' if css_class else ""
    return (
        f'<img src="{data_uri}" width="{width}" height="{width}" '
        f'alt="{html.escape(alt)}"{cls_attr} />'
    )


def render_logo(size: int = 42) -> str:
    """Return an HTML img tag for the main project logo, falling back to an icon."""
    logo_img = render_svg_image(
        LOGO_PATH,
        alt=f"{APP_SHORT_NAME} Logo",
        width=size,
        css_class="fi-brand-logo-img",
    )
    return logo_img or render_icon("sparkles", size=size)


def render_brand_header(compact: bool = False) -> None:
    """Render the application logo, Alfa Slab One title, and tagline."""
    logo_html = render_logo(size=36 if compact else 56)
    if compact:
        render_html_block(
            f"""
            <div class="fi-sidebar-brand">
                <div class="fi-brand-logo-wrap">{logo_html}</div>
                <div>
                    <div class="fi-brand-title" style="font-size:1.05rem;">{html.escape(APP_SHORT_NAME)}</div>
                    <p class="fi-brand-subtitle">Customer Feedback AI</p>
                </div>
            </div>
            """
        )
        return

    render_html_block(
        f"""
        <div class="fi-topbar-brand">
            <div class="fi-brand-logo-wrap">{logo_html}</div>
            <div>
                <div class="fi-brand-title">{html.escape(APP_SHORT_NAME)}</div>
                <p class="fi-brand-subtitle">{html.escape(APP_TAGLINE)}</p>
            </div>
        </div>
        """
    )


def render_status_badge(
    label: str,
    tone: str = "neutral",
    icon_name: Optional[str] = None,
) -> str:
    """Return HTML markup for a subtle status badge."""
    icon_html = render_icon(icon_name, size=13) if icon_name else ""
    safe_label = html.escape(label)
    return f'<span class="fi-badge tone-{html.escape(tone)}">{icon_html}<span>{safe_label}</span></span>'


def render_page_header(
    title: str,
    subtitle: str,
    icon_name: Optional[str] = None,
    badges: Optional[Sequence[Tuple[str, str, Optional[str]]]] = None,
    hero_image_html: Optional[str] = None,
) -> None:
    """Render a consistent page header with editorial title, subtitle, badges, and optional artwork."""
    icon_html = (
        f'<div class="fi-section-icon" style="margin-top:0.25rem;">{render_icon(icon_name, size=18)}</div>'
        if icon_name
        else ""
    )
    badges_html = ""
    if badges:
        rendered = "".join(render_status_badge(lbl, tone, ic) for lbl, tone, ic in badges)
        badges_html = f'<div class="fi-page-header-badges">{rendered}</div>'

    if hero_image_html:
        left_badges = f'<div style="margin-top:0.65rem;">{badges_html}</div>' if badges_html else ""
        right_block = (
            f'<div class="fi-page-header-art">'
            f'<div class="fi-about-stage fi-about-stage-sm">'
            f'<div class="fi-about-glow fi-about-glow-sm"></div>'
            f'<div class="fi-about-float">{hero_image_html}</div>'
            f'</div>'
            f'</div>'
        )
    else:
        left_badges = ""
        right_block = badges_html

    render_html_block(
        f"""
        <div class="fi-page-header" style="align-items:center;">
            <div class="fi-page-header-left">
                <div style="display:flex;align-items:flex-start;gap:0.75rem;">
                    {icon_html}
                    <div>
                        <h1 class="fi-page-title">{html.escape(title)}</h1>
                        <p class="fi-page-subtitle">{html.escape(subtitle)}</p>
                        {left_badges}
                    </div>
                </div>
            </div>
            {right_block}
        </div>
        """
    )


def render_section_header(
    title: str,
    subtitle: str = "",
    icon_name: Optional[str] = None,
    badge_text: Optional[str] = None,
    badge_tone: str = "accent",
) -> None:
    """Render a section heading with optional Lucide icon, subtitle, and badge."""
    icon_html = (
        f'<div class="fi-section-icon">{render_icon(icon_name, size=16)}</div>'
        if icon_name
        else ""
    )
    subtitle_html = f'<p class="fi-section-subtitle">{html.escape(subtitle)}</p>' if subtitle else ""
    badge_html = render_status_badge(badge_text, tone=badge_tone) if badge_text else ""

    render_html_block(
        f"""
        <div class="fi-section-header">
            <div class="fi-section-header-left">
                {icon_html}
                <div>
                    <h2 class="fi-section-title">{html.escape(title)}</h2>
                    {subtitle_html}
                </div>
            </div>
            {badge_html}
        </div>
        """
    )


def render_kpi_card(
    label: str,
    value: str | int | float,
    delta_text: str = "",
    icon_name: str = "bar-chart-3",
    tone: str = "accent",
    meta_right: str = "",
) -> None:
    """Render a refined KPI metric card with a Lucide icon and metadata footer."""
    icon_svg = render_icon(icon_name, size=17)
    render_html_block(
        f"""
        <div class="fi-kpi-card">
            <div class="fi-kpi-top">
                <span class="fi-kpi-label">{html.escape(str(label))}</span>
                <span class="fi-kpi-icon tone-{html.escape(tone)}">{icon_svg}</span>
            </div>
            <div class="fi-kpi-value">{html.escape(str(value))}</div>
            <div class="fi-kpi-meta">
                <span>{html.escape(delta_text)}</span>
                <span>{html.escape(meta_right)}</span>
            </div>
        </div>
        """
    )


def render_insight_card(
    title: str,
    body: str,
    priority: Optional[str] = None,
    tone: str = "accent",
    icon_name: str = "lightbulb",
    footer: str = "",
) -> None:
    """Render a structured insight or recommendation card."""
    icon_svg = render_icon(icon_name, size=17)
    badge_html = render_status_badge(priority, tone=tone) if priority else ""
    footer_html = f'<div class="fi-insight-footer">{html.escape(footer)}</div>' if footer else ""

    render_html_block(
        f"""
        <div class="fi-insight-card">
            <div class="fi-insight-header">
                <div class="fi-insight-title-wrap">
                    <span class="fi-kpi-icon tone-{html.escape(tone)}" style="width:28px;height:28px;">{icon_svg}</span>
                    <h4 class="fi-insight-title">{html.escape(title)}</h4>
                </div>
                {badge_html}
            </div>
            <p class="fi-insight-body">{html.escape(body)}</p>
            {footer_html}
        </div>
        """
    )


def render_empty_state(
    title: str,
    description: str,
    icon_name: str = "database",
) -> None:
    """Render a centered empty state block when no dataset or matching data is available."""
    icon_svg = render_icon(icon_name, size=24)
    render_html_block(
        f"""
        <div class="fi-empty-state">
            <div class="fi-empty-icon">{icon_svg}</div>
            <h3 class="fi-empty-title">{html.escape(title)}</h3>
            <p class="fi-empty-desc">{html.escape(description)}</p>
        </div>
        """
    )


def render_chart_card_header(title: str, caption: str = "") -> None:
    """Render a subtle heading above a Plotly chart inside a bordered card."""
    caption_html = f'<p class="fi-chart-caption">{html.escape(caption)}</p>' if caption else ""
    render_html_block(
        f"""
        <div style="margin-bottom:0.35rem;">
            <div class="fi-chart-title">{html.escape(title)}</div>
            {caption_html}
        </div>
        """
    )


def _sentiment_tone(val: str) -> str:
    low = val.strip().lower()
    if low in {"positive", "high", "strength", "ready", "completed"}:
        return "positive"
    if low in {"negative", "high priority", "critical"}:
        return "negative"
    if low in {"neutral", "medium priority", "planned", "baseline"}:
        return "neutral"
    return "accent"


def render_styled_table(
    df: pd.DataFrame,
    max_rows: int = 50,
    badge_columns: Iterable[str] = ("sentiment", "priority", "status"),
) -> None:
    """Render a responsive, theme-aware HTML table with escaped values and status badges."""
    if df.empty:
        render_empty_state(
            "No Matching Records",
            "Try adjusting your search query or active filters to see review records.",
            icon_name="search",
        )
        return

    badge_cols = {c.lower() for c in badge_columns}
    preview = df.head(max_rows)

    headers_html = "".join(f"<th>{html.escape(str(col))}</th>" for col in preview.columns)
    rows_html = []
    for _, row in preview.iterrows():
        cells = []
        for col in preview.columns:
            raw_val = "" if pd.isna(row[col]) else str(row[col])
            if col.lower() in badge_cols and raw_val:
                cells.append(f"<td>{render_status_badge(raw_val, tone=_sentiment_tone(raw_val))}</td>")
            else:
                cells.append(f"<td>{html.escape(raw_val)}</td>")
        rows_html.append(f"<tr>{''.join(cells)}</tr>")

    render_html_block(
        f"""
        <div class="fi-table-wrap">
            <table class="fi-table">
                <thead><tr>{headers_html}</tr></thead>
                <tbody>{''.join(rows_html)}</tbody>
            </table>
        </div>
        """
    )
