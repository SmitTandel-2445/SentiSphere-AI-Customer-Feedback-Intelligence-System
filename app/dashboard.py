"""Main entry point and Overview Dashboard for the AI Customer Feedback Intelligence System."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is importable when launched via `streamlit run app/dashboard.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.backend_service import (
    clear_active_dataset,
    get_active_filter_options,
    get_active_reviews_df,
    get_active_sentiment_bundle,
    get_active_topics_bundle,
    get_dataset_mode,
    get_dataset_status,
    get_evidence_snapshot,
    initialize_backend_state,
    is_using_sample_fallback,
    models_ready,
    restore_cleaned_dataset,
)
from app.charts import (
    build_sentiment_breakdown_bar,
    build_sentiment_donut,
    build_topic_bar_chart,
)
from app.components import (
    card_container,
    render_chart_card_header,
    render_empty_state,
    render_insight_card,
    render_kpi_card,
    render_page_header,
    render_section_header,
    render_styled_table,
    render_svg_image,
)
from app.navigation import build_navigation, render_sidebar_chrome, render_top_bar
from app.theme import apply_theme, initialize_theme
from config.settings import APP_SHORT_NAME, ICONS_DIR, LOGO_PATH, PROJECT_NAME

_PLOTLY_CONFIG = {"displayModeBar": False}


def render_overview_page() -> None:
    """Render Page 1: Overview Dashboard backed by real data and ML outputs."""
    render_top_bar("overview")

    status_label, status_tone = get_dataset_status()
    mode = get_dataset_mode()
    ready = models_ready()

    badges = [(status_label, status_tone, "database")]
    if ready["sentiment_model"] and ready["topic_models"]:
        badges.append(("ML & Topic Models Ready", "positive", "check-circle"))
    else:
        badges.append(("Models Pending", "neutral", "alert-circle"))

    overview_art = render_svg_image(
        ICONS_DIR / "about.svg",
        alt="AI Customer Feedback Intelligence System Illustration",
        width=160,
    )

    render_page_header(
        title="Overview",
        subtitle="Understand your customer feedback at a glance across sentiment, recurring topics, and business priorities.",
        icon_name="layout-dashboard",
        badges=badges,
        hero_image_html=overview_art,
    )

    act_left, act_mid, act_right = st.columns([6, 2, 2], vertical_alignment="center")
    using_sample = is_using_sample_fallback()
    with act_left:
        if mode == "uploaded":
            st.caption("Showing your uploaded CSV dataset scored with the trained sentiment and K-Means topic models.")
        elif mode == "cleaned" and using_sample:
            st.caption("Showing sample_reviews.csv demo fallback scored with the trained ML models (upload any CSV to analyze your own data).")
        elif mode == "cleaned":
            st.caption("Showing cleaned Flipkart customer review analytics and trained K-Means topic discovery results.")
        else:
            st.caption("No dataset currently active. Restore the default dataset or upload a CSV on Upload Dataset.")
    with act_mid:
        if mode != "empty":
            if st.button("Clear Active View", key="overview_clear_btn", icon=":material/visibility_off:", width="stretch"):
                clear_active_dataset()
                st.rerun()
        else:
            restore_label = "Load Sample Dataset" if using_sample else "Load Cleaned Dataset"
            if st.button(restore_label, key="overview_restore_btn", icon=":material/restart_alt:", width="stretch", type="primary"):
                restore_cleaned_dataset()
                st.rerun()
    with act_right:
        if st.button("Refresh View", key="overview_refresh_btn", icon=":material/refresh:", width="stretch"):
            st.rerun()

    active_df = get_active_reviews_df()
    analytics = get_active_sentiment_bundle()
    if active_df is None or active_df.empty or analytics is None:
        render_empty_state(
            "No Feedback Dataset Active",
            "Upload a CSV file on the Upload Dataset page or click 'Load Cleaned Dataset' above to inspect real analytics.",
            icon_name="database",
        )
        return

    summary = analytics["sentiment_summary"]
    topics_bundle = get_active_topics_bundle()

    # 1. KPI Cards
    render_section_header(
        "Key Feedback Metrics",
        subtitle="Actual review volume and sentiment polarity breakdown across the active dataset.",
        icon_name="bar-chart-3",
        badge_text=f"Avg Rating: {summary['avg_rating']}★" if summary.get("avg_rating") is not None else "Active Dataset",
        badge_tone="accent",
    )

    source_tag = "Uploaded + ML" if mode == "uploaded" else "Cleaned Dataset"
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Total Reviews",
            f"{summary['total']:,}",
            delta_text="Active records analyzed",
            icon_name="message-square",
            tone="accent",
            meta_right=source_tag,
        )
    with k2:
        render_kpi_card(
            "Positive Reviews",
            f"{summary['positive']:,}",
            delta_text=f"{summary['positive_pct']}% of dataset",
            icon_name="smile",
            tone="positive",
            meta_right=source_tag,
        )
    with k3:
        render_kpi_card(
            "Negative Reviews",
            f"{summary['negative']:,}",
            delta_text=f"{summary['negative_pct']}% of dataset",
            icon_name="alert-circle",
            tone="negative",
            meta_right=source_tag,
        )
    with k4:
        render_kpi_card(
            "Neutral Reviews",
            f"{summary['neutral']:,}",
            delta_text=f"{summary['neutral_pct']}% of dataset",
            icon_name="minus-circle",
            tone="neutral",
            meta_right=source_tag,
        )

    # 2. Sentiment Overview & Topic Overview
    render_section_header(
        "Sentiment & Topic Overview",
        subtitle="Interactive visualizations computed from actual dataset labels, model predictions, and K-Means clusters.",
        icon_name="layers",
        badge_text="Live Analytics",
        badge_tone="positive",
    )

    ch1, ch2 = st.columns([1, 1])
    with ch1:
        with card_container("overview_donut"):
            render_chart_card_header(
                "Sentiment Distribution",
                "Proportion of Positive, Neutral, and Negative reviews.",
            )
            st.plotly_chart(build_sentiment_donut(summary), width="stretch", theme=None, config=_PLOTLY_CONFIG)

    with ch2:
        with card_container("overview_bar"):
            render_chart_card_header(
                "Sentiment Share Breakdown",
                "Percentage comparison across sentiment polarities.",
            )
            st.plotly_chart(build_sentiment_breakdown_bar(summary), width="stretch", theme=None, config=_PLOTLY_CONFIG)

    if topics_bundle and topics_bundle.get("topics_summary") is not None and not topics_bundle["topics_summary"].empty:
        with card_container("overview_topics"):
            render_chart_card_header(
                "Most Discussed Topics (K-Means Clusters)",
                "Volume of customer reviews grouped by saved TF-IDF + K-Means cluster centroids.",
            )
            st.plotly_chart(build_topic_bar_chart(topics_bundle["topics_summary"]), width="stretch", theme=None, config=_PLOTLY_CONFIG)
    else:
        render_empty_state(
            "Topic Clustering Unavailable",
            "Run the topic training script or upload reviews after training K-Means to view cluster distributions.",
            icon_name="layers",
        )

    # 3. Customer Feedback Explorer Table
    render_section_header(
        "Customer Feedback Explorer",
        subtitle="Search and filter actual customer reviews (displaying up to 25 matching records).",
        icon_name="file-text",
        badge_text=f"{len(active_df):,} Records",
        badge_tone="accent",
    )

    filter_opts = get_active_filter_options()
    group_col = filter_opts.get("group_col")

    f1, f2, f3 = st.columns([2.2, 1.1, 1.4])
    with f1:
        search_query = st.text_input(
            "Search reviews",
            placeholder="Search review text or keywords...",
            max_chars=120,
            key="overview_search",
        )
    with f2:
        sentiments = filter_opts.get("sentiment_options", ["All"])
        selected_sentiment = st.selectbox("Filter by Sentiment", sentiments, key="overview_sentiment_filter")
    with f3:
        if group_col:
            selected_group = st.selectbox(
                "Filter by Product / Category",
                filter_opts.get("top_group_options", ["All"]),
                key="overview_category_filter",
            )
        else:
            selected_group = "All"

    filtered = active_df
    if selected_sentiment != "All" and "sentiment" in filtered.columns:
        filtered = filtered[filtered["sentiment"].astype(str) == selected_sentiment]
    if selected_group != "All" and group_col:
        filtered = filtered[filtered[group_col].astype(str) == selected_group]
    if search_query.strip():
        q = search_query.strip().lower()
        text_col = "review_text" if "review_text" in filtered.columns else filtered.columns[0]
        filtered = filtered[filtered[text_col].astype(str).str.lower().str.contains(q, na=False, regex=False)]

    preferred_cols = [
        c for c in ["review_text", "sentiment", "predicted_sentiment", "topic", group_col, "rating"]
        if c and c in filtered.columns
    ]
    table_df = filtered[preferred_cols].head(25).rename(
        columns={
            "review_text": "Review Text",
            "sentiment": "Sentiment",
            "predicted_sentiment": "Predicted Sentiment",
            "topic": "Topic",
            "product_category": "Product Category",
            "product_name": "Product Name",
            "rating": "Rating",
        }
    )
    render_styled_table(table_df, max_rows=25, badge_columns=("Sentiment", "Predicted Sentiment"))

    # 4. Evidence-Based Business Insights Preview
    render_section_header(
        "Evidence-Based Insights Preview",
        subtitle="Real statistical highlights from active data. Visit Business Insights to generate local FLAN-T5 summaries.",
        icon_name="lightbulb",
        badge_text="Actual Data Evidence",
        badge_tone="positive",
    )

    evidence = get_evidence_snapshot()
    if evidence and evidence.get("has_sufficient_evidence"):
        neg_kws = ", ".join(evidence["negative_keywords"][:5]) or "None detected"
        pos_kws = ", ".join(evidence["positive_keywords"][:5]) or "None detected"
        neg_sample = evidence["negative_samples"][0] if evidence["negative_samples"] else "No negative samples in current view."
        pos_sample = evidence["positive_samples"][0] if evidence["positive_samples"] else "No positive samples in current view."
        worst_items = ", ".join(evidence["high_complaint_categories"][:2]) or "N/A"

        row1 = st.columns(2)
        with row1[0]:
            render_insight_card(
                title="Frequent Customer Complaint Signals",
                body=f"Top negative terms: {neg_kws}. Sample: \"{neg_sample}\"",
                priority=f"{summary['negative_pct']}% Negative",
                tone="negative",
                icon_name="alert-circle",
                footer="Observed Statistical Evidence",
            )
        with row1[1]:
            render_insight_card(
                title="Most Appreciated Feedback Signals",
                body=f"Top positive terms: {pos_kws}. Sample: \"{pos_sample}\"",
                priority=f"{summary['positive_pct']}% Positive",
                tone="positive",
                icon_name="thumbs-up",
                footer="Observed Statistical Evidence",
            )

        row2 = st.columns(2)
        with row2[0]:
            render_insight_card(
                title="Higher-Complaint Products / Categories",
                body=f"Items with highest negative review share among top volume: {worst_items}.",
                priority="Review Needed",
                tone="neutral",
                icon_name="trending-up",
                footer="Observed Category Analytics",
            )
        with row2[1]:
            render_insight_card(
                title="Overall Satisfaction Baseline",
                body=(
                    f"Across {summary['total']:,} reviews, average rating is {summary.get('avg_rating', 'N/A')}★ "
                    f"with {summary['neutral_pct']}% Neutral feedback."
                ),
                priority="Baseline",
                tone="accent",
                icon_name="sparkles",
                footer="Observed Dataset Metrics",
            )


def main() -> None:
    """Configure Streamlit app, initialize state/theme, and run multipage navigation."""
    page_icon = LOGO_PATH if LOGO_PATH.exists() else ":material/analytics:"
    st.set_page_config(
        page_title=f"{APP_SHORT_NAME} — {PROJECT_NAME}",
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    initialize_theme()
    initialize_backend_state()
    apply_theme()

    page = build_navigation(render_overview_page)
    render_sidebar_chrome()
    page.run()


if __name__ == "__main__":
    main()
