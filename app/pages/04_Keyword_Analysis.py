"""Page 5: Keyword Analysis — Statistical & TF-IDF keywords across sentiments and categories."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from app.backend_service import get_active_analytics_bundle, get_active_reviews_df, get_dataset_mode
from app.charts import build_keyword_bar_chart
from app.components import (
    card_container,
    render_chart_card_header,
    render_empty_state,
    render_html_block,
    render_page_header,
    render_section_header,
    render_status_badge,
    render_styled_table,
)
from app.navigation import render_top_bar

_PLOTLY_CONFIG = {"displayModeBar": False}


def render_page() -> None:
    """Render the Keyword Analysis page."""
    render_top_bar("keywords")

    mode = get_dataset_mode()
    render_page_header(
        title="Keyword Analysis",
        subtitle="Inspect frequent unigrams and bigrams across Positive, Negative, and Neutral reviews using readable horizontal bars.",
        icon_name="tags",
        badges=[("TF-IDF + Document Frequency", "accent", "tags"), ("Uploaded Data" if mode == "uploaded" else "Cleaned Dataset", "positive", "database")],
    )

    active_df = get_active_reviews_df()
    analytics = get_active_analytics_bundle()
    if active_df is None or active_df.empty or analytics is None:
        render_empty_state(
            "No Dataset Active for Keyword Analysis",
            "Load the cleaned dataset or upload a CSV dataset to explore extracted keywords.",
            icon_name="tags",
        )
        return

    kw_data = analytics["keywords"]
    overall_df = kw_data.get("overall", pd.DataFrame())
    pos_df = kw_data.get("positive", pd.DataFrame())
    neg_df = kw_data.get("negative", pd.DataFrame())
    neu_df = kw_data.get("neutral", pd.DataFrame())

    render_section_header(
        "Most Frequent Keywords",
        subtitle="Top recurring terms across all reviews ranked by document frequency.",
        icon_name="bar-chart-3",
    )

    if not overall_df.empty:
        with card_container("kw_overall"):
            render_chart_card_header("Overall Top Keywords", "Document frequency across active reviews.")
            st.plotly_chart(build_keyword_bar_chart(overall_df, tone="accent", height=340), width="stretch", theme=None, config=_PLOTLY_CONFIG)
    else:
        render_empty_state("No Keywords Extracted", "Insufficient non-empty review text.", icon_name="tags")

    c_pos, c_neg = st.columns(2)
    with c_pos:
        with card_container("kw_positive"):
            render_chart_card_header("Positive Keywords", "Frequent phrases in Positive feedback.")
            if not pos_df.empty:
                st.plotly_chart(build_keyword_bar_chart(pos_df, tone="positive", height=300), width="stretch", theme=None, config=_PLOTLY_CONFIG)
            else:
                render_empty_state("No Positive Keywords", "No Positive reviews present.", icon_name="smile")

    with c_neg:
        with card_container("kw_negative"):
            render_chart_card_header("Negative Keywords", "Frequent phrases in Negative feedback & complaints.")
            if not neg_df.empty:
                st.plotly_chart(build_keyword_bar_chart(neg_df, tone="negative", height=300), width="stretch", theme=None, config=_PLOTLY_CONFIG)
            else:
                render_empty_state("No Negative Keywords", "No Negative reviews present.", icon_name="alert-circle")

    if not neu_df.empty:
        with card_container("kw_neutral"):
            render_chart_card_header("Neutral Keywords", "Frequent phrases in Neutral reviews.")
            st.plotly_chart(build_keyword_bar_chart(neu_df, tone="neutral", height=280), width="stretch", theme=None, config=_PLOTLY_CONFIG)

    # Keyword search across all sentiment buckets
    render_section_header(
        "Keyword Search",
        subtitle="Search extracted keywords across Positive, Neutral, Negative, and Overall sets.",
        icon_name="search",
    )

    combined_frames = [f for f in [overall_df, pos_df, neg_df, neu_df] if not f.empty]
    if combined_frames:
        all_kws = pd.concat(combined_frames, ignore_index=True)
        s_col, f_col = st.columns([2, 1.2])
        with s_col:
            kw_query = st.text_input("Search extracted keywords", placeholder="e.g., quality, money, not good...", key="kw_search")
        with f_col:
            sent_filter = st.selectbox("Sentiment Scope", ["All", "Positive", "Negative", "Neutral"], key="kw_sent_filter")

        filtered_kws = all_kws.copy()
        if sent_filter != "All":
            filtered_kws = filtered_kws[filtered_kws["sentiment"] == sent_filter]
        if kw_query.strip():
            q = kw_query.strip().lower()
            filtered_kws = filtered_kws[filtered_kws["keyword"].astype(str).str.lower().str.contains(q, na=False, regex=False)]

        display_kw = filtered_kws.rename(
            columns={
                "keyword": "Keyword / Phrase",
                "frequency": "Review Count",
                "tfidf_score": "Mean TF-IDF",
                "sentiment": "Sentiment",
            }
        )
        render_styled_table(display_kw, max_rows=30, badge_columns=("Sentiment",))

    # Category / Product-wise keyword section
    cat_kws = analytics.get("category_keywords", {})
    cat_highlights = analytics.get("categories", {}).get("highlights", [])
    if cat_kws:
        render_section_header(
            "Category / Product-Wise Keywords",
            subtitle="Inspect top keywords and positive vs. complaint terms for specific products or categories.",
            icon_name="layers",
        )
        selected_group = st.selectbox("Select Product / Category", list(cat_kws.keys()), key="kw_category_filter")
        group_kw_df = cat_kws.get(selected_group, pd.DataFrame())
        if not group_kw_df.empty:
            with card_container("kw_group"):
                render_chart_card_header(f"Top Keywords — {selected_group[:70]}", "Ranked by document frequency.")
                st.plotly_chart(build_keyword_bar_chart(group_kw_df, tone="accent", height=280), width="stretch", theme=None, config=_PLOTLY_CONFIG)

        match_hl = next((h for h in cat_highlights if h["category"] == selected_group), None)
        if match_hl:
            pos_tags = "".join(f'<span class="fi-tag">{html.escape(t)}</span>' for t in match_hl["top_positive_terms"]) or '<span class="fi-tag">None</span>'
            neg_tags = "".join(f'<span class="fi-tag">{html.escape(t)}</span>' for t in match_hl["top_complaint_terms"]) or '<span class="fi-tag">None</span>'
            render_html_block(
                f"""
                <div class="fi-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.6rem;">
                        <strong style="color:var(--text-primary);font-size:0.96rem;">Feedback Highlights</strong>
                        <div>
                            {render_status_badge(f"{match_hl['total_reviews']:,} Reviews", tone="accent")}
                            {render_status_badge(f"Avg {match_hl['avg_rating']}★" if match_hl['avg_rating'] is not None else "No Rating", tone="neutral")}
                        </div>
                    </div>
                    <div style="margin-bottom:0.6rem;">
                        <div style="font-size:0.78rem;color:var(--positive);font-weight:600;margin-bottom:0.2rem;">Common Positive Terms</div>
                        <div class="fi-tag-row">{pos_tags}</div>
                    </div>
                    <div>
                        <div style="font-size:0.78rem;color:var(--negative);font-weight:600;margin-bottom:0.2rem;">Frequent Complaint Terms</div>
                        <div class="fi-tag-row">{neg_tags}</div>
                    </div>
                </div>
                """
            )


render_page()
