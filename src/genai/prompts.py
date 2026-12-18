"""Evidence-grounded prompt templates tuned for local google/flan-t5-small."""

from __future__ import annotations

from typing import Any, Dict, List


def _format_keywords(terms: List[str], limit: int = 6) -> str:
    return ", ".join(terms[:limit]) if terms else "none"


def _format_samples(samples: List[str], limit: int = 3) -> str:
    cleaned = [s[:140].strip() for s in samples[:limit] if s and s.strip()]
    return " | ".join(cleaned) if cleaned else "none"


def build_executive_summary_prompt(evidence: Dict[str, Any]) -> str:
    """Build a natural-language summarization prompt for FLAN-T5-small."""
    summary = evidence.get("sentiment_summary", {})
    pos_kw = _format_keywords(evidence.get("positive_keywords", []), 5)
    neg_kw = _format_keywords(evidence.get("negative_keywords", []), 5)
    topics = _format_keywords(evidence.get("top_topic_labels", []), 3)

    context = (
        f"Across {summary.get('total', 0):,} e-commerce product reviews with an average rating of "
        f"{summary.get('avg_rating', 'N/A')} out of 5, {summary.get('positive_pct', 0)}% are positive, "
        f"{summary.get('neutral_pct', 0)}% are neutral, and {summary.get('negative_pct', 0)}% are negative. "
        f"Customers frequently praise {pos_kw}, while negative reviews mention {neg_kw}. "
        f"Common discussion themes include {topics}."
    )
    return (
        "Summarize the following customer product feedback findings in two clear sentences "
        "using only the facts provided:\n\n"
        f"{context}"
    )


def build_complaints_prompt(evidence: Dict[str, Any]) -> str:
    """Build a grounded question-answering prompt for customer complaints."""
    neg_kw = _format_keywords(evidence.get("negative_keywords", []), 6)
    neg_samples = _format_samples(evidence.get("negative_samples", []), 3)
    return (
        "Read these negative e-commerce product reviews and summarize the main product problems "
        "customers are complaining about in one or two sentences:\n\n"
        f"Common complaint terms: {neg_kw}. "
        f"Customer complaints: {neg_samples}."
    )


def build_strengths_prompt(evidence: Dict[str, Any]) -> str:
    """Build a grounded prompt summarizing appreciated product features."""
    pos_kw = _format_keywords(evidence.get("positive_keywords", []), 6)
    pos_samples = _format_samples(evidence.get("positive_samples", []), 3)
    return (
        "Read these positive e-commerce product reviews and summarize what customers like most "
        "in one or two sentences:\n\n"
        f"Positive highlights: {pos_kw}. "
        f"Customer praise: {pos_samples}."
    )


def build_recommendations_prompt(evidence: Dict[str, Any]) -> str:
    """Build a grounded prompt for actionable business recommendations."""
    neg_kw = _format_keywords(evidence.get("negative_keywords", []), 6)
    worst_products = _format_keywords(evidence.get("high_complaint_categories", []), 3)
    neg_samples = _format_samples(evidence.get("negative_samples", []), 2)
    return (
        "Based on these product quality complaints and affected items, suggest practical steps "
        "the business should take to improve customer satisfaction:\n\n"
        f"Frequent issues: {neg_kw}. "
        f"Items with higher complaint rates: {worst_products}. "
        f"Examples: {neg_samples}."
    )


def build_topic_summary_prompt(
    topic_label: str,
    keywords: List[str],
    positive_pct: float,
    negative_pct: float,
    sample_reviews: List[str],
) -> str:
    """Build a grounded prompt summarizing a single discovered product review cluster."""
    kw_str = _format_keywords(keywords, 5)
    samples_str = _format_samples(sample_reviews, 2)
    return (
        "Summarize what customers discuss in this e-commerce product review group in one clear sentence:\n\n"
        f"Group keywords: {kw_str}. "
        f"Sentiment breakdown: {positive_pct}% positive and {negative_pct}% negative. "
        f"Sample product reviews: {samples_str}."
    )
