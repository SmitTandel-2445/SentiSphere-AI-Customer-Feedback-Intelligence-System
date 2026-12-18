"""Centralized Dark/Light theme management for the Streamlit application."""

from __future__ import annotations

from functools import lru_cache
from typing import Dict

import streamlit as st

from config.settings import STYLES_PATH

THEME_STATE_KEY = "app_theme"
DEFAULT_THEME = "dark"

THEME_PALETTES: Dict[str, Dict[str, str]] = {
    "dark": {
        "bg_main": "#111315",
        "bg_sidebar": "#171A1D",
        "bg_card": "#1C2024",
        "bg_panel": "#111315",
        "bg_secondary": "#22272B",
        "bg_recessed": "#1C2024",
        "text_primary": "#F5F5F2",
        "text_secondary": "#A1A8AE",
        "text_muted": "#747D85",
        "accent": "#19B8A6",
        "accent_hover": "#159A8C",
        "accent_soft": "rgba(25, 184, 166, 0.14)",
        "border": "#30363B",
        "positive": "#2DBE82",
        "positive_soft": "rgba(45, 190, 130, 0.14)",
        "negative": "#E46D70",
        "negative_soft": "rgba(228, 109, 112, 0.14)",
        "neutral": "#D9AA58",
        "neutral_soft": "rgba(217, 170, 88, 0.14)",
        "grid_line": "rgba(161, 168, 174, 0.12)",
        "shadow_sm": "0 1px 3px rgba(0, 0, 0, 0.35)",
        "shadow_md": "0 8px 24px rgba(0, 0, 0, 0.45)",
        "color_scheme": "dark",
    },
    "light": {
        "bg_main": "#EDF1F6",
        "bg_sidebar": "#FFFFFF",
        "bg_card": "#FFFFFF",
        "bg_panel": "#FFFFFF",
        "bg_secondary": "#E2E8F0",
        "bg_recessed": "#EBF0F5",
        "text_primary": "#0F172A",
        "text_secondary": "#475569",
        "text_muted": "#64748B",
        "accent": "#0D9488",
        "accent_hover": "#0F766E",
        "accent_soft": "rgba(13, 148, 136, 0.12)",
        "border": "#CBD5E1",
        "positive": "#158056",
        "positive_soft": "rgba(21, 128, 86, 0.12)",
        "negative": "#CF444D",
        "negative_soft": "rgba(207, 68, 77, 0.12)",
        "neutral": "#A66E1B",
        "neutral_soft": "rgba(166, 110, 27, 0.12)",
        "grid_line": "rgba(71, 85, 105, 0.16)",
        "shadow_sm": "0 1px 3px rgba(15, 23, 42, 0.08), 0 1px 2px rgba(15, 23, 42, 0.05)",
        "shadow_md": "0 4px 16px rgba(15, 23, 42, 0.10), 0 1px 4px rgba(15, 23, 42, 0.06)",
        "color_scheme": "light",
    },
}


def initialize_theme() -> str:
    """Initialize theme selection in Streamlit session state if missing."""
    if THEME_STATE_KEY not in st.session_state or st.session_state[THEME_STATE_KEY] not in THEME_PALETTES:
        st.session_state[THEME_STATE_KEY] = DEFAULT_THEME
    return st.session_state[THEME_STATE_KEY]


def get_theme() -> str:
    """Return the currently active theme name ('dark' or 'light')."""
    return initialize_theme()


def toggle_theme() -> str:
    """Switch between dark and light themes and persist in session state."""
    current = get_theme()
    next_theme = "light" if current == "dark" else "dark"
    st.session_state[THEME_STATE_KEY] = next_theme
    return next_theme


def get_theme_colors(theme_name: str | None = None) -> Dict[str, str]:
    """Return the palette dictionary for the active or requested theme."""
    active = theme_name if theme_name in THEME_PALETTES else get_theme()
    return THEME_PALETTES[active]


@lru_cache(maxsize=2)
def _read_css_cached(path_str: str, mtime_ns: int) -> str:
    """Read and cache global CSS in memory, invalidating automatically on file change."""
    del mtime_ns  # Used strictly as cache key.
    from pathlib import Path

    return Path(path_str).read_text(encoding="utf-8")


def _load_base_css() -> str:
    """Read the global CSS file from assets/styles/main.css using mtime cache."""
    if STYLES_PATH.exists():
        return _read_css_cached(str(STYLES_PATH), STYLES_PATH.stat().st_mtime_ns)
    return ""


def _build_theme_variables_css(colors: Dict[str, str]) -> str:
    """Build dynamic CSS custom properties for the active theme."""
    return f"""
    :root, .stApp {{
        color-scheme: {colors['color_scheme']};
        --bg-main: {colors['bg_main']};
        --bg-sidebar: {colors['bg_sidebar']};
        --bg-card: {colors['bg_card']};
        --bg-panel: {colors['bg_panel']};
        --bg-secondary: {colors['bg_secondary']};
        --bg-recessed: {colors['bg_recessed']};
        --text-primary: {colors['text_primary']};
        --text-secondary: {colors['text_secondary']};
        --text-muted: {colors['text_muted']};
        --accent: {colors['accent']};
        --accent-hover: {colors['accent_hover']};
        --accent-soft: {colors['accent_soft']};
        --border: {colors['border']};
        --positive: {colors['positive']};
        --positive-soft: {colors['positive_soft']};
        --negative: {colors['negative']};
        --negative-soft: {colors['negative_soft']};
        --neutral: {colors['neutral']};
        --neutral-soft: {colors['neutral_soft']};
        --grid-line: {colors['grid_line']};
        --shadow-sm: {colors['shadow_sm']};
        --shadow-md: {colors['shadow_md']};
    }}
    """


def apply_theme() -> None:
    """Inject global stylesheet (with @import Google Fonts first) and active theme variables."""
    colors = get_theme_colors()
    vars_css = _build_theme_variables_css(colors)
    base_css = _load_base_css()
    # Using style-only st.html sends CSS to Streamlit's event container with zero layout gap.
    st.html(f"<style>{base_css}\n{vars_css}</style>")


def get_plotly_template() -> Dict[str, object]:
    """Return a Plotly layout configuration dictionary matching the active theme."""
    colors = get_theme_colors()
    return {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {
            "family": "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
            "color": colors["text_primary"],
            "size": 12,
        },
        "title": {
            "font": {
                "family": "'Instrument Serif', Georgia, serif",
                "color": colors["text_primary"],
                "size": 20,
            }
        },
        "xaxis": {
            "gridcolor": colors["grid_line"],
            "zerolinecolor": colors["border"],
            "linecolor": colors["border"],
            "tickfont": {"color": colors["text_secondary"], "size": 11},
            "title_font": {"color": colors["text_secondary"], "size": 12},
        },
        "yaxis": {
            "gridcolor": colors["grid_line"],
            "zerolinecolor": colors["border"],
            "linecolor": colors["border"],
            "tickfont": {"color": colors["text_secondary"], "size": 11},
            "title_font": {"color": colors["text_secondary"], "size": 12},
        },
        "legend": {
            "font": {"color": colors["text_secondary"], "size": 11},
            "bgcolor": "rgba(0,0,0,0)",
        },
        "hoverlabel": {
            "bgcolor": colors["bg_card"],
            "bordercolor": colors["border"],
            "font": {"color": colors["text_primary"], "family": "'Inter', sans-serif"},
        },
    }
