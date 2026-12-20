"""Collapsible multipage navigation and sticky top header for the Streamlit app."""

from __future__ import annotations

from dataclasses import dataclass
import html
from typing import Callable, Dict, List

import streamlit as st

from app.backend_service import (
    get_dataset_mode,
    get_dataset_status,
    is_using_sample_fallback,
    restore_cleaned_dataset,
)
from app.components import render_brand_header, render_html_block, render_icon, render_status_badge
from app.theme import get_theme, toggle_theme
from config.settings import BASE_DIR


@dataclass(frozen=True)
class NavItem:
    """Metadata for a registered application page."""

    key: str
    title: str
    material_icon: str
    lucide_icon: str
    url_path: str


NAV_ITEMS: List[NavItem] = [
    NavItem("overview", "Overview", ":material/dashboard:", "layout-dashboard", ""),
    NavItem("upload", "Upload Dataset", ":material/upload:", "upload", "upload-dataset"),
    NavItem("sentiment", "Sentiment Analysis", ":material/sentiment_satisfied:", "smile", "sentiment-analysis"),
    NavItem("topics", "Topic Discovery", ":material/layers:", "layers", "topic-discovery"),
    NavItem("keywords", "Keyword Analysis", ":material/sell:", "tags", "keyword-analysis"),
    NavItem("insights", "Business Insights", ":material/lightbulb:", "lightbulb", "business-insights"),
    NavItem("performance", "Model Performance", ":material/monitoring:", "chart-no-axes-combined", "model-performance"),
    NavItem("about", "About Project", ":material/info:", "info", "about-project"),
]

_PAGES_STATE_KEY = "_registered_nav_pages"


def build_navigation(overview_callable: Callable[[], None]):
    """Register all 8 pages via st.navigation with collapsible sidebar support."""
    pages_dir = BASE_DIR / "app" / "pages"
    page_sources = {
        "overview": overview_callable,
        "upload": pages_dir / "01_Upload_Dataset.py",
        "sentiment": pages_dir / "02_Sentiment_Analysis.py",
        "topics": pages_dir / "03_Topic_Discovery.py",
        "keywords": pages_dir / "04_Keyword_Analysis.py",
        "insights": pages_dir / "05_Business_Insights.py",
        "performance": pages_dir / "06_Model_Performance.py",
        "about": pages_dir / "07_About_Project.py",
    }

    pages: Dict[str, object] = {}
    for item in NAV_ITEMS:
        pages[item.key] = st.Page(
            page_sources[item.key],
            title=item.title,
            icon=item.material_icon,
            url_path=item.url_path or None,
            default=(item.key == "overview"),
        )

    st.session_state[_PAGES_STATE_KEY] = pages
    return st.navigation(list(pages.values()), position="sidebar", expanded=True)


def render_sidebar_chrome() -> None:
    """Render sidebar dataset status and theme indicator below the page navigation list."""
    status_label, status_tone = get_dataset_status()
    current_theme = get_theme()
    theme_label = "Dark Mode" if current_theme == "dark" else "Light Mode"
    theme_icon = "moon" if current_theme == "dark" else "sun"

    with st.sidebar:
        render_html_block(
            f"""
            <div class="fi-sidebar-footer">
                <div style="font-size:0.74rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.05em;margin-bottom:0.45rem;">
                    Workspace Status
                </div>
                <div style="margin-bottom:0.55rem;">
                    {render_status_badge(status_label, tone=status_tone, icon_name="database")}
                </div>
                <div style="display:flex;align-items:center;gap:0.4rem;font-size:0.78rem;color:var(--text-secondary);">
                    {render_icon(theme_icon, size=14)}
                    <span>Active theme: <strong style="color:var(--text-primary);">{theme_label}</strong></span>
                </div>
            </div>
            """
        )

        if get_dataset_mode() != "cleaned":
            btn_text = "Load Sample Dataset" if is_using_sample_fallback() else "Load Cleaned Dataset"
            if st.button(
                btn_text,
                key="sidebar_load_cleaned_btn",
                icon=":material/restart_alt:",
                width="stretch",
            ):
                restore_cleaned_dataset()
                st.rerun()


def render_top_bar(active_key: str) -> None:
    """Render a sticky top header with leftmost slide-sidebar Menu button, brand, and theme toggle."""
    current_theme = get_theme()
    next_label = "Light Mode" if current_theme == "dark" else "Dark Mode"
    next_icon = ":material/light_mode:" if current_theme == "dark" else ":material/dark_mode:"

    with st.container(key="fi_sticky_header"):
        col_menu, col_brand, col_actions = st.columns([0.85, 6.95, 1.9], vertical_alignment="center")

        with col_menu:
            safe_page_key = html.escape(active_key)
            st.html(
                f"""
                <button
                    type="button"
                    id="fi-header-menu-btn"
                    class="fi-header-menu-btn"
                    data-fi-page="{safe_page_key}"
                    aria-label="Toggle navigation sidebar"
                    aria-expanded="false"
                >
                    <span class="fi-hamburger-lines" aria-hidden="true">
                        <span></span><span></span><span></span>
                    </span>
                    <span>Menu</span>
                </button>
                <script>
                (function () {{
                    var activePage = "{safe_page_key}";
                    if (window.__fiLastPage !== activePage) {{
                        var isSwitch = typeof window.__fiLastPage !== "undefined";
                        window.__fiLastPage = activePage;
                        if (isSwitch) {{
                            var mainEl = document.querySelector('[data-testid="stMain"]');
                            if (mainEl) {{
                                mainEl.classList.add("fi-page-anim-reset");
                                void mainEl.offsetWidth;
                                requestAnimationFrame(function () {{
                                    mainEl.classList.remove("fi-page-anim-reset");
                                }});
                            }}
                        }}
                    }}

                    if (!window.__fiSidebarMenuBound) {{
                        window.__fiSidebarMenuBound = true;
                        document.addEventListener("click", function (event) {{
                            var menuBtn = event.target.closest("#fi-header-menu-btn");
                            if (!menuBtn) return;

                            var sidebar = document.querySelector('[data-testid="stSidebar"]');
                            var isExpanded = sidebar && sidebar.getAttribute("data-collapsed") === "false";
                            var collapseBtn = document.querySelector('[data-testid="stSidebarCollapseButton"] button');
                            var expandBtn = document.querySelector('[data-testid="stExpandSidebarButton"]');

                            if (isExpanded && collapseBtn) {{
                                collapseBtn.click();
                                menuBtn.setAttribute("aria-expanded", "false");
                            }} else if (!isExpanded && expandBtn) {{
                                expandBtn.click();
                                menuBtn.setAttribute("aria-expanded", "true");
                            }} else if (expandBtn) {{
                                expandBtn.click();
                            }} else if (collapseBtn) {{
                                collapseBtn.click();
                            }}
                        }});
                    }}
                }})();
                </script>
                """,
                width="content",
                unsafe_allow_javascript=True,
            )

        with col_brand:
            render_brand_header(compact=False)

        with col_actions:
            if st.button(
                next_label,
                key=f"theme_toggle_{active_key}",
                icon=next_icon,
                width="stretch",
            ):
                toggle_theme()
                st.rerun()
