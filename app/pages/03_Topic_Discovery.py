"""Page 4: Topic Discovery — K-Means clusters, top keywords, sentiment split, and representatives."""

from __future__ import annotations

import html

import streamlit as st

from app.backend_service import get_active_reviews_df, get_active_topics_bundle, get_dataset_mode
from app.charts import build_topic_bar_chart
from app.components import (
    card_container,
    render_chart_card_header,
    render_empty_state,
    render_html_block,
    render_kpi_card,
    render_page_header,
    render_section_header,
    render_status_badge,
)
from app.navigation import render_top_bar

_PLOTLY_CONFIG = {"displayModeBar": False}


def render_page() -> None:
    """Render the Topic Discovery page."""
    render_top_bar("topics")

    mode = get_dataset_mode()
    render_page_header(
        title="Topic Discovery",
        subtitle="Inspect unsupervised TF-IDF + K-Means clusters, top centroid keywords, sentiment split, and closest representative reviews.",
        icon_name="layers",
        badges=[("TF-IDF + K-Means", "accent", "layers"), ("Uploaded Data" if mode == "uploaded" else "Trained Clusters", "positive", "check-circle")],
    )

    active_df = get_active_reviews_df()
    topics_bundle = get_active_topics_bundle()
    if active_df is None or active_df.empty:
        render_empty_state(
            "No Dataset Active for Topic Discovery",
            "Load the cleaned dataset or upload a CSV dataset to view discovered topics.",
            icon_name="layers",
        )
        return

    if not topics_bundle or topics_bundle.get("topics_summary") is None or topics_bundle["topics_summary"].empty:
        render_empty_state(
            "Topic Clustering Unavailable",
            "Run `python -m src.topics.clustering` to generate `models/kmeans_model.joblib` and topic metadata.",
            icon_name="alert-circle",
        )
        return

    topics_df = topics_bundle["topics_summary"]
    keywords_map = topics_bundle.get("keywords", {})
    reps_map = topics_bundle.get("representative_reviews", {})
    silhouette = topics_bundle.get("silhouette")

    render_section_header(
        "Topic Discovery Summary",
        subtitle="Cluster sizes and quality metrics from K-Means centroid assignment.",
        icon_name="layers",
        badge_text=f"Cosine Silhouette: {silhouette}" if silhouette is not None else "Assigned via Saved K-Means",
        badge_tone="accent",
    )

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card(
            "Discovered Clusters",
            len(topics_df),
            delta_text="K-Means cluster count",
            icon_name="layers",
            tone="accent",
        )
    with k2:
        top_topic = topics_df.sort_values("reviews", ascending=False).iloc[0]
        render_kpi_card(
            "Largest Cluster",
            f"{int(top_topic['reviews']):,}",
            delta_text=str(top_topic["topic_label"]),
            icon_name="bar-chart-3",
            tone="accent",
        )
    with k3:
        clustered_total = int(topics_bundle.get("total_clustered") or topics_df["reviews"].sum())
        render_kpi_card(
            "Clustered Reviews",
            f"{clustered_total:,}",
            delta_text="Assigned to centroids",
            icon_name="check-circle",
            tone="positive",
        )

    if topics_bundle.get("note"):
        st.caption(topics_bundle["note"])

    with card_container("topics_bar"):
        render_chart_card_header(
            "Topic Distribution",
            "Number of customer reviews assigned to each TF-IDF + K-Means cluster.",
        )
        st.plotly_chart(build_topic_bar_chart(topics_df), width="stretch", theme=None, config=_PLOTLY_CONFIG)

    render_section_header(
        "Topic Keywords & Representative Reviews",
        subtitle="Top centroid terms, sentiment balance, and reviews closest to each cluster center.",
        icon_name="message-square",
    )

    label_col = "topic_label" if "topic_label" in topics_df.columns else "topic"
    selected_topic = st.selectbox(
        "Focus on Cluster",
        ["All Clusters"] + topics_df[label_col].tolist(),
        key="topic_focus_select",
    )

    visible_topics = topics_df if selected_topic == "All Clusters" else topics_df[topics_df[label_col] == selected_topic]

    cols = st.columns(2)
    for idx, (_, row) in enumerate(visible_topics.iterrows()):
        cid = row["topic_id"]
        kws = keywords_map.get(str(cid)) or keywords_map.get(int(cid)) or []
        kw_html = "".join(f'<span class="fi-tag">{html.escape(str(kw))}</span>' for kw in kws[:8])

        pos_badge = render_status_badge(f"Pos: {int(row['positive']):,} ({row['positive_pct']}%)", tone="positive")
        neu_badge = render_status_badge(f"Neu: {int(row['neutral']):,} ({row['neutral_pct']}%)", tone="neutral")
        neg_badge = render_status_badge(f"Neg: {int(row['negative']):,} ({row['negative_pct']}%)", tone="negative")

        reps = reps_map.get(str(cid)) or reps_map.get(int(cid)) or []
        rep_text = reps[0]["review_text"] if reps else "No representative sample available."
        rep_sim = reps[0].get("similarity") if reps else None
        sim_note = f" (cosine sim: {rep_sim})" if rep_sim is not None else ""

        with cols[idx % 2]:
            render_html_block(
                f"""
                <div class="fi-card">
                    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.5rem;margin-bottom:0.5rem;">
                        <h4 style="margin:0;color:var(--text-primary);font-size:1.02rem;font-weight:600;">
                            {html.escape(str(row[label_col]))}
                        </h4>
                        {render_status_badge(f"{int(row['reviews']):,} Reviews", tone="accent")}
                    </div>
                    <div style="display:flex;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.75rem;">
                        {pos_badge}{neu_badge}{neg_badge}
                    </div>
                    <div style="font-size:0.76rem;text-transform:uppercase;letter-spacing:0.04em;color:var(--text-muted);margin-bottom:0.25rem;">
                        Top Cluster Keywords
                    </div>
                    <div class="fi-tag-row" style="margin-bottom:0.85rem;">
                        {kw_html}
                    </div>
                    <div style="font-size:0.76rem;text-transform:uppercase;letter-spacing:0.04em;color:var(--text-muted);margin-bottom:0.25rem;">
                        Closest Representative Review{html.escape(sim_note)}
                    </div>
                    <p style="margin:0;font-size:0.85rem;color:var(--text-secondary);font-style:italic;border-left:2px solid var(--accent);padding-left:0.65rem;">
                        "{html.escape(str(rep_text))}"
                    </p>
                </div>
                """
            )


render_page()
