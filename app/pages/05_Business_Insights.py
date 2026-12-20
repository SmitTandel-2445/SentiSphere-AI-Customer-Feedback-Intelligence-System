"""Page 6: Business Insights — Observed statistical findings + local FLAN-T5-small AI summaries."""

from __future__ import annotations

import html

import streamlit as st

from app.backend_service import (
    can_trigger_ai_insights,
    get_active_categories_bundle,
    get_active_reviews_df,
    get_active_sentiment_bundle,
    get_dataset_mode,
    get_evidence_snapshot,
    get_or_generate_ai_insights,
)
from app.components import (
    render_empty_state,
    render_html_block,
    render_icon,
    render_insight_card,
    render_page_header,
    render_section_header,
    render_status_badge,
)
from app.navigation import render_top_bar


def render_page() -> None:
    """Render the Business Insights page."""
    render_top_bar("insights")

    mode = get_dataset_mode()
    render_page_header(
        title="Business Insights",
        subtitle="Evidence-grounded statistical findings paired with local google/flan-t5-small summaries and recommendations.",
        icon_name="lightbulb",
        badges=[
            ("Local FLAN-T5-small", "accent", "sparkles"),
            ("Uploaded Data" if mode == "uploaded" else "Cleaned Dataset", "positive", "database"),
        ],
    )

    active_df = get_active_reviews_df()
    analytics = get_active_sentiment_bundle()
    categories = get_active_categories_bundle() or {}
    evidence = get_evidence_snapshot()

    if active_df is None or active_df.empty or analytics is None or not evidence or not evidence.get("has_sufficient_evidence"):
        render_empty_state(
            "Insufficient Evidence for Business Insights",
            "Load the cleaned dataset or upload a CSV dataset to generate grounded statistical findings and AI summaries.",
            icon_name="lightbulb",
        )
        return

    summary = analytics["sentiment_summary"]
    cat_highlights = categories.get("highlights", [])

    # 1. Observed Statistical Findings (Always deterministic & exact)
    render_section_header(
        "Observed Statistical Findings",
        subtitle="Factual measurements computed directly from active reviews, keywords, and category analytics.",
        icon_name="bar-chart-3",
        badge_text="Observed Data",
        badge_tone="positive",
    )

    neg_kws = ", ".join(evidence["negative_keywords"][:6]) or "None identified"
    pos_kws = ", ".join(evidence["positive_keywords"][:6]) or "None identified"
    neg_samples = evidence["negative_samples"]
    pos_samples = evidence["positive_samples"]

    c1, c2 = st.columns(2)
    with c1:
        sample_neg_text = neg_samples[0] if neg_samples else "No negative sample available."
        render_insight_card(
            title="Observed Customer Complaints",
            body=f"{summary['negative']:,} Negative reviews ({summary['negative_pct']}%). Frequent complaint terms: {neg_kws}. Real example: \"{sample_neg_text}\"",
            priority=f"{summary['negative_pct']}% Negative",
            tone="negative",
            icon_name="alert-circle",
            footer="Statistical Keyword & Review Evidence",
        )
    with c2:
        sample_pos_text = pos_samples[0] if pos_samples else "No positive sample available."
        render_insight_card(
            title="Observed Customer Strengths",
            body=f"{summary['positive']:,} Positive reviews ({summary['positive_pct']}%). Frequent praise terms: {pos_kws}. Real example: \"{sample_pos_text}\"",
            priority=f"{summary['positive_pct']}% Positive",
            tone="positive",
            icon_name="thumbs-up",
            footer="Statistical Keyword & Review Evidence",
        )

    if cat_highlights:
        top_worst = sorted(cat_highlights, key=lambda x: x["negative_pct"], reverse=True)[:2]
        top_best = sorted(cat_highlights, key=lambda x: x["positive_pct"], reverse=True)[:2]
        r2_l, r2_r = st.columns(2)
        with r2_l:
            worst_desc = " | ".join(
                f"{item['category'][:45]} ({item['negative_pct']}% neg, avg {item['avg_rating']}★)"
                for item in top_worst
            )
            render_insight_card(
                title="Highest Complaint-Rate Items",
                body=worst_desc,
                priority="Priority Attention",
                tone="neutral",
                icon_name="trending-up",
                footer="Observed Category / Product Analytics",
            )
        with r2_r:
            best_desc = " | ".join(
                f"{item['category'][:45]} ({item['positive_pct']}% pos, avg {item['avg_rating']}★)"
                for item in top_best
            )
            render_insight_card(
                title="Top-Rated Items",
                body=best_desc,
                priority="High Satisfaction",
                tone="positive",
                icon_name="check-circle",
                footer="Observed Category / Product Analytics",
            )

    # 2. Local Generative AI Section (google/flan-t5-small)
    render_section_header(
        "Local Generative AI Summaries & Recommendations",
        subtitle="Grounded natural-language synthesis powered locally by google/flan-t5-small (CPU).",
        icon_name="sparkles",
        badge_text="AI-Generated (Evidence-Grounded)",
        badge_tone="accent",
    )

    col_btn, col_note = st.columns([1.8, 4.2], vertical_alignment="center")
    with col_btn:
        run_ai = st.button(
            "Generate / Refresh AI Insights",
            key="generate_flan_t5_btn",
            icon=":material/auto_awesome:",
            type="primary",
            width="stretch",
        )
    with col_note:
        st.caption(
            "Runs local google/flan-t5-small inference on precomputed analytics and representative review snippets (cached in session)."
        )

    ai_result = st.session_state.get("cached_ai_insights")
    if run_ai:
        allowed, wait_secs = can_trigger_ai_insights()
        if not allowed and ai_result is not None:
            st.info(f"Cooldown active to keep the shared Cloud demo responsive. Try again in {wait_secs}s.")
        else:
            with st.spinner("Running local google/flan-t5-small inference..."):
                ai_result = get_or_generate_ai_insights(force_refresh=True)
    elif ai_result is not None and ai_result.get("mode") != mode:
        with st.spinner("Updating insights for active dataset..."):
            ai_result = get_or_generate_ai_insights(force_refresh=True)

    if ai_result is None:
        render_empty_state(
            "AI Synthesis Ready On Demand",
            "Click 'Generate / Refresh AI Insights' above to run local google/flan-t5-small summarization on the observed evidence.",
            icon_name="sparkles",
        )
        return

    llm_used = ai_result.get("llm_used", False)
    llm_status = ai_result.get("llm_status")
    status_badge = (
        render_status_badge("Model: google/flan-t5-small (Local CPU)", tone="positive")
        if llm_used
        else render_status_badge("Statistical Fallback (Local LLM Unavailable)", tone="neutral")
    )
    if not llm_used and llm_status and getattr(llm_status, "error", None):
        st.warning(f"Local LLM fallback active: {llm_status.error}")

    sparkles_svg = render_icon("sparkles", size=18)
    render_html_block(
        f"""
        <div class="fi-card" style="border-left:3px solid var(--accent);">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.75rem;margin-bottom:0.65rem;flex-wrap:wrap;">
                <div style="display:flex;align-items:center;gap:0.55rem;">
                    <span class="fi-kpi-icon">{sparkles_svg}</span>
                    <strong style="color:var(--text-primary);font-size:0.98rem;">AI Executive Summary</strong>
                </div>
                {status_badge}
            </div>
            <p style="margin:0;color:var(--text-secondary);font-size:0.92rem;line-height:1.65;">
                {html.escape(ai_result["executive_summary"])}
            </p>
        </div>
        """
    )

    ai_l, ai_r = st.columns(2)
    with ai_l:
        render_insight_card(
            title="AI Complaints Synthesis",
            body=ai_result["complaints_summary"],
            priority="AI Summary" if llm_used else "Fallback",
            tone="negative",
            icon_name="alert-circle",
            footer="Grounded in negative keywords & real complaints",
        )
    with ai_r:
        render_insight_card(
            title="AI Strengths Synthesis",
            body=ai_result["strengths_summary"],
            priority="AI Summary" if llm_used else "Fallback",
            tone="positive",
            icon_name="thumbs-up",
            footer="Grounded in positive keywords & real reviews",
        )

    render_insight_card(
        title="AI-Suggested Business Improvements",
        body=ai_result["recommendations_text"],
        priority="AI Suggestion" if llm_used else "Fallback",
        tone="accent",
        icon_name="lightbulb",
        footer="Advisory suggestion tied to observed complaint patterns",
    )

    topic_findings = ai_result.get("topic_findings", [])
    if topic_findings:
        render_section_header(
            "Topic-Level Findings",
            subtitle="Per-cluster summaries grounded in K-Means keywords, sentiment split, and representative reviews.",
            icon_name="layers",
        )
        t_cols = st.columns(2)
        for idx, tf in enumerate(topic_findings):
            with t_cols[idx % 2]:
                render_insight_card(
                    title=tf["topic_label"],
                    body=tf["summary"],
                    priority=f"{tf['reviews']:,} Reviews",
                    tone="accent",
                    icon_name="layers",
                    footer=f"Pos: {tf['positive_pct']}% | Neg: {tf['negative_pct']}% | {'FLAN-T5' if tf['llm_generated'] else 'Observed Stats'}",
                )


render_page()
