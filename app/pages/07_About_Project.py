"""Page 8: About Project — Platform overview, capabilities, workflow, and purpose."""

from __future__ import annotations

import html

import streamlit as st

from app.components import (
    render_html_block,
    render_insight_card,
    render_page_header,
    render_section_header,
    render_svg_image,
)
from app.navigation import render_top_bar
from config.settings import ICONS_DIR


def render_page() -> None:
    """Render the About Project page."""
    render_top_bar("about")

    render_page_header(
        title="About System",
        subtitle="Understand how AI Customer Feedback Intelligence System turns raw reviews into clear business decisions.",
        icon_name="info",
    )

    # 1. Hero Introduction + free-floating animated about.svg illustration
    about_svg_path = ICONS_DIR / "about.svg"
    about_img_html = render_svg_image(
        about_svg_path,
        alt="AI Customer Feedback Intelligence System Illustration",
        width=285,
    )

    col_intro, col_art = st.columns([1.35, 1.0], vertical_alignment="center")
    with col_intro:
        render_html_block(
            """
            <div class="fi-card" style="padding:1.5rem 1.65rem;">
                <h2 class="fi-section-title" style="margin-bottom:0.75rem;">AI Customer Feedback Intelligence System</h2>
                <p style="margin:0 0 0.9rem 0;font-size:0.96rem;color:var(--text-primary);line-height:1.7;">
                    <strong>AI Customer Feedback Intelligence System</strong> is an intelligent analytics platform
                    designed to help businesses understand what their customers are saying.
                </p>
                <p style="margin:0;font-size:0.92rem;color:var(--text-secondary);line-height:1.7;">
                    It combines Machine Learning, Natural Language Processing, and Generative AI to analyze
                    customer reviews, identify sentiment, discover recurring topics, and transform unstructured
                    feedback into meaningful business insights.
                </p>
            </div>
            """
        )

    with col_art:
        render_html_block(
            f"""
            <div class="fi-about-stage">
                <div class="fi-about-glow"></div>
                <div class="fi-about-float">
                    {about_img_html}
                </div>
            </div>
            """
        )

    # 2. What the system does
    render_section_header(
        "What the system does",
        subtitle="Core capabilities turning unstructured customer reviews into structured intelligence.",
        icon_name="layers",
    )

    capabilities = [
        (
            "Sentiment Intelligence",
            "Identifies positive, negative, and neutral customer opinions using Machine Learning.",
            "smile",
            "positive",
        ),
        (
            "Topic Discovery",
            "Groups similar feedback to uncover common customer concerns and interests.",
            "layers",
            "accent",
        ),
        (
            "Feedback Analytics",
            "Converts customer reviews into interactive visualizations and measurable insights.",
            "bar-chart-3",
            "accent",
        ),
        (
            "AI-Powered Insights",
            "Uses a local Generative AI model to summarize findings and suggest potential improvements.",
            "sparkles",
            "neutral",
        ),
    ]

    r1 = st.columns(2)
    for idx, (title, desc, icon_name, tone) in enumerate(capabilities[:2]):
        with r1[idx]:
            render_insight_card(title=title, body=desc, tone=tone, icon_name=icon_name)

    r2 = st.columns(2)
    for idx, (title, desc, icon_name, tone) in enumerate(capabilities[2:4]):
        with r2[idx]:
            render_insight_card(title=title, body=desc, tone=tone, icon_name=icon_name)

    # 3. Workflow: From raw reviews to actionable insights
    render_section_header(
        "From raw reviews to actionable insights.",
        subtitle="End-to-end intelligence flow from feedback ingestion to executive recommendations.",
        icon_name="trending-up",
    )

    pipeline_steps = [
        ("Customer Reviews", "Raw feedback data"),
        ("Text Processing", "Cleaning and preparation"),
        ("Machine Learning & NLP", "Sentiment and topic discovery"),
        ("Business Analytics", "Patterns, trends and visualizations"),
        ("AI-Powered Insights", "Summaries and recommendations"),
    ]

    steps_parts = []
    for idx, (step_title, step_desc) in enumerate(pipeline_steps):
        steps_parts.append(
            f"""
            <div style="text-align:center;padding:0.35rem 0;">
                <div style="font-weight:600;font-size:0.96rem;color:var(--text-primary);">
                    {html.escape(step_title)}
                </div>
                <div style="font-size:0.84rem;color:var(--text-secondary);margin-top:0.15rem;">
                    {html.escape(step_desc)}
                </div>
            </div>
            """
        )
        if idx < len(pipeline_steps) - 1:
            steps_parts.append(
                '<div style="text-align:center;color:var(--accent);font-size:0.95rem;line-height:1;padding:0.2rem 0;">↓</div>'
            )

    render_html_block(
        f"""
        <div class="fi-card" style="padding:1.4rem 1.25rem;display:flex;flex-direction:column;align-items:center;gap:0.25rem;">
            {''.join(steps_parts)}
        </div>
        """
    )

    # 4. Built with a purpose
    render_html_block(
        """
        <div class="fi-card" style="border-left:3px solid var(--accent);padding:1.35rem 1.5rem;margin-top:0.35rem;">
            <h3 style="margin:0 0 0.45rem 0;font-size:1.35rem;">Built with a purpose.</h3>
            <p style="margin:0;font-size:0.92rem;color:var(--text-secondary);line-height:1.65;">
                Our goal is to bridge the gap between customer feedback and business decisions by making review
                analysis more accessible, understandable, and actionable.
            </p>
        </div>
        """
    )


render_page()
