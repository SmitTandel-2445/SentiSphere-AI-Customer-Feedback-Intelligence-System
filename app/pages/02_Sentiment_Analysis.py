"""Page 3: Sentiment Analysis — Real distribution, live predictor, category split, and explorer."""

from __future__ import annotations

import streamlit as st

from app.backend_service import (
    get_active_reviews_df,
    get_active_sentiment_bundle,
    get_dataset_mode,
    get_sample_model_predictions,
    models_ready,
    predict_single_review,
)
from app.charts import (
    build_sentiment_breakdown_bar,
    build_sentiment_donut,
    build_sentiment_trend_chart,
)
from app.components import (
    card_container,
    render_chart_card_header,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_section_header,
    render_status_badge,
    render_styled_table,
)
from app.navigation import render_top_bar

_PLOTLY_CONFIG = {"displayModeBar": False}


def render_page() -> None:
    """Render the Sentiment Analysis page."""
    render_top_bar("sentiment")

    mode = get_dataset_mode()
    ready = models_ready()
    badges = [
        ("ML Sentiment Pipeline Active" if ready["sentiment_model"] else "Model Missing", "positive" if ready["sentiment_model"] else "negative", "smile"),
        ("Uploaded + Scored" if mode == "uploaded" else "Cleaned Dataset", "accent", "database"),
    ]

    render_page_header(
        title="Sentiment Analysis",
        subtitle="Inspect polarity distribution, test live review predictions with class probabilities, and explore category breakdowns.",
        icon_name="smile",
        badges=badges,
    )

    # Live Single-Review Predictor
    render_section_header(
        "Live Single-Review Sentiment Predictor",
        subtitle="Run the trained TF-IDF + Logistic Regression pipeline on any review text without retraining.",
        icon_name="sparkles",
        badge_text="Trained Pipeline" if ready["sentiment_model"] else "Unavailable",
        badge_tone="positive" if ready["sentiment_model"] else "negative",
    )

    if ready["sentiment_model"]:
        with card_container("sentiment_live_predict"):
            user_review = st.text_area(
                "Enter a customer review to analyze",
                placeholder="e.g., Great battery life and build quality, though delivery took an extra day.",
                height=85,
                max_chars=2000,
                key="live_sentiment_input",
            )
            if st.button("Predict Sentiment", key="live_sentiment_btn", icon=":material/psychology:", type="primary"):
                if not user_review.strip():
                    st.warning("Please enter review text before predicting.")
                else:
                    pred = predict_single_review(user_review)
                    tone = {"Positive": "positive", "Negative": "negative", "Neutral": "neutral"}.get(pred["sentiment"], "accent")
                    probs = pred.get("probabilities", {})
                    st.markdown(
                        f"**Predicted Sentiment:** {render_status_badge(pred['sentiment'], tone=tone)} "
                        f"&nbsp;&nbsp; **Confidence:** `{pred['confidence'] * 100:.1f}%`",
                        unsafe_allow_html=True,
                    )
                    if probs:
                        p1, p2, p3 = st.columns(3)
                        with p1:
                            render_kpi_card("Positive Prob", f"{probs.get('Positive', 0.0) * 100:.1f}%", icon_name="smile", tone="positive")
                        with p2:
                            render_kpi_card("Neutral Prob", f"{probs.get('Neutral', 0.0) * 100:.1f}%", icon_name="minus-circle", tone="neutral")
                        with p3:
                            render_kpi_card("Negative Prob", f"{probs.get('Negative', 0.0) * 100:.1f}%", icon_name="alert-circle", tone="negative")
    else:
        render_empty_state(
            "Sentiment Model Not Trained Yet",
            "Run `python -m src.sentiment.train` to train and persist `models/sentiment_pipeline.joblib`.",
            icon_name="alert-circle",
        )

    active_df = get_active_reviews_df()
    analytics = get_active_sentiment_bundle()
    if active_df is None or active_df.empty or analytics is None:
        render_empty_state(
            "No Dataset Active",
            "Load the cleaned dataset or upload a CSV to inspect sentiment analytics and review tables.",
            icon_name="smile",
        )
        return

    summary = analytics["sentiment_summary"]

    render_section_header(
        "Dataset Polarity Summary",
        subtitle="Counts and shares across Positive, Negative, and Neutral classes.",
        icon_name="bar-chart-3",
    )

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Positive Sentiment", f"{summary['positive']:,}", delta_text=f"{summary['positive_pct']}% of reviews", icon_name="smile", tone="positive")
    with k2:
        render_kpi_card("Negative Sentiment", f"{summary['negative']:,}", delta_text=f"{summary['negative_pct']}% of reviews", icon_name="alert-circle", tone="negative")
    with k3:
        render_kpi_card("Neutral Sentiment", f"{summary['neutral']:,}", delta_text=f"{summary['neutral_pct']}% of reviews", icon_name="minus-circle", tone="neutral")

    c1, c2 = st.columns([1, 1])
    with c1:
        with card_container("sentiment_donut"):
            render_chart_card_header("Sentiment Distribution", "Proportion of polarity classes.")
            st.plotly_chart(build_sentiment_donut(summary), width="stretch", theme=None, config=_PLOTLY_CONFIG)

    with c2:
        with card_container("sentiment_bar"):
            render_chart_card_header("Polarity Share Comparison", "Percentage breakdown across classes.")
            st.plotly_chart(build_sentiment_breakdown_bar(summary), width="stretch", theme=None, config=_PLOTLY_CONFIG)

    # Trends (ONLY when valid dates exist)
    render_section_header(
        "Review Sentiment Trends",
        subtitle="Time-series polarity breakdown (rendered only when valid timestamp data is present).",
        icon_name="trending-up",
    )
    trends = analytics["trends"]
    if trends.get("available") and not trends["data"].empty:
        with card_container("sentiment_trends"):
            render_chart_card_header(
                "Sentiment Over Time",
                f"Grouped by '{trends.get('date_column', 'date')}'",
            )
            st.plotly_chart(build_sentiment_trend_chart(trends["data"]), width="stretch", theme=None, config=_PLOTLY_CONFIG)
    else:
        render_empty_state(
            "Time-Series Trend Unavailable",
            trends.get("reason", "No valid date column found in the active dataset."),
            icon_name="trending-up",
        )

    # Category-wise sentiment & Rating split
    by_cat = analytics["by_category"]
    if not by_cat.empty:
        render_section_header(
            "Sentiment by Product / Category",
            subtitle="Top reviewed categories or products with sentiment shares.",
            icon_name="layers",
        )
        cat_display = by_cat.rename(
            columns={
                "group": "Product / Category",
                "total": "Total",
                "positive_pct": "Positive %",
                "negative_pct": "Negative %",
            }
        )
        render_styled_table(cat_display, max_rows=15, badge_columns=())

    # Review-level predictions & probability table
    render_section_header(
        "Review-Level Predictions & Probabilities",
        subtitle="Inspect actual reviews alongside trained model predictions and class probabilities.",
        icon_name="filter",
    )

    if mode == "uploaded":
        pred_source_df = active_df
    else:
        pred_source_df = get_sample_model_predictions(limit=150)
        if pred_source_df.empty:
            pred_source_df = active_df.head(150)
        else:
            st.caption("Showing cached model predictions & probabilities for the first 150 cleaned reviews.")

    group_col = "product_category" if "product_category" in pred_source_df.columns else (
        "product_name" if "product_name" in pred_source_df.columns else None
    )

    f1, f2, f3 = st.columns([2.2, 1.1, 1.3])
    with f1:
        query = st.text_input("Search feedback", placeholder="Search review text...", max_chars=120, key="sentiment_search")
    with f2:
        s_opts = ["All", "Positive", "Neutral", "Negative"]
        s_filter = st.selectbox("Sentiment", s_opts, key="sentiment_polarity_filter")
    with f3:
        if group_col:
            cats = ["All"] + sorted(pred_source_df[group_col].dropna().astype(str).unique().tolist())[:30]
            c_filter = st.selectbox("Product / Category", cats, key="sentiment_category_filter")
        else:
            c_filter = "All"

    filtered = pred_source_df.copy()
    if query.strip():
        q = query.strip().lower()
        text_col = "review_text" if "review_text" in filtered.columns else filtered.columns[0]
        filtered = filtered[filtered[text_col].astype(str).str.lower().str.contains(q, na=False, regex=False)]
    if s_filter != "All":
        target_s_col = "predicted_sentiment" if "predicted_sentiment" in filtered.columns else "sentiment"
        if target_s_col in filtered.columns:
            filtered = filtered[filtered[target_s_col].astype(str) == s_filter]
    if c_filter != "All" and group_col:
        filtered = filtered[filtered[group_col].astype(str) == c_filter]

    cols = [
        c for c in ["review_text", "sentiment", "predicted_sentiment", "confidence", "prob_positive", "prob_negative", "rating"]
        if c in filtered.columns
    ]
    display_df = filtered[cols].rename(
        columns={
            "review_text": "Review Text",
            "sentiment": "Dataset Label",
            "predicted_sentiment": "Predicted",
            "confidence": "Confidence",
            "prob_positive": "P(Pos)",
            "prob_negative": "P(Neg)",
            "rating": "Rating",
        }
    )
    render_styled_table(display_df, max_rows=30, badge_columns=("Dataset Label", "Predicted"))


render_page()
