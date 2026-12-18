"""Evidence-grounded business insight generation using analytics + local FLAN-T5."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from config.settings import LLM_MAX_NEW_TOKENS, LOCAL_LLM_MODEL_ID
from src.analytics.category_analytics import analyze_categories
from src.analytics.keyword_extractor import extract_sentiment_keywords
from src.analytics.sentiment_analytics import compute_sentiment_summary
from src.genai.llm_loader import LLMStatus, generate_with_local_llm
from src.genai.prompts import (
    build_complaints_prompt,
    build_executive_summary_prompt,
    build_recommendations_prompt,
    build_strengths_prompt,
    build_topic_summary_prompt,
)


def _select_representative_samples(
    df: pd.DataFrame,
    sentiment_label: str,
    limit: int = 3,
) -> List[str]:
    """Select concise, diverse real review snippets across products for prompt grounding."""
    if df is None or df.empty or "sentiment" not in df.columns:
        return []
    text_col = "review_text" if "review_text" in df.columns else df.columns[0]
    mask = df["sentiment"].astype(str).str.strip().str.lower() == sentiment_label.lower()
    if not mask.any():
        return []

    # Bound candidate slicing to 400 matching rows first so 168k+ DataFrames aren't copied whole.
    sub = df.loc[mask].head(400).copy()
    sub["_text"] = sub[text_col].dropna().astype(str).str.strip()
    informative = sub[sub["_text"].str.len().between(25, 160)]
    pool = informative if not informative.empty else sub[sub["_text"] != ""]
    if "product_name" in pool.columns:
        pool = pool.drop_duplicates(subset=["product_name"])
    unique_samples = pool["_text"].drop_duplicates().head(limit).tolist()
    return [s[:160] for s in unique_samples]


def _is_valid_grounded_output(text: Optional[str], evidence_blob: str) -> bool:
    """Reject degenerate fragments or off-domain movie hallucinations from small seq2seq models."""
    if not text or len(text.strip()) < 24:
        return False
    low = text.lower()
    ev_low = evidence_blob.lower()
    for off_domain in ("movie", "film", "cinema", "actor"):
        if off_domain in low and off_domain not in ev_low:
            return False
    return True


def build_evidence_bundle(
    df: pd.DataFrame,
    sentiment_summary: Optional[Dict[str, Any]] = None,
    topics_summary: Optional[pd.DataFrame] = None,
    keywords_dict: Optional[Dict[str, pd.DataFrame]] = None,
    category_summary: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Assemble compact, purely factual analytics evidence prior to LLM prompting."""
    if df is None or df.empty:
        return {"has_sufficient_evidence": False, "sentiment_summary": compute_sentiment_summary(df)}

    summary = sentiment_summary or compute_sentiment_summary(df)
    kw_data = keywords_dict or extract_sentiment_keywords(df, top_n=10, min_df=2)

    pos_kw = (
        kw_data["positive"]["keyword"].tolist()
        if "positive" in kw_data and not kw_data["positive"].empty
        else []
    )
    neg_kw = (
        kw_data["negative"]["keyword"].tolist()
        if "negative" in kw_data and not kw_data["negative"].empty
        else []
    )

    top_topic_labels: List[str] = []
    if topics_summary is not None and not topics_summary.empty and "topic_label" in topics_summary.columns:
        top_topic_labels = topics_summary["topic_label"].astype(str).head(5).tolist()

    high_complaint_cats: List[str] = []
    if category_summary is None:
        cat_out = analyze_categories(df, top_n=8)
        category_summary = cat_out.get("summary")
    if category_summary is not None and not category_summary.empty:
        ordered = category_summary.sort_values("negative_pct", ascending=False)
        high_complaint_cats = ordered["category"].astype(str).head(4).tolist()

    pos_samples = _select_representative_samples(df, "Positive", limit=3)
    neg_samples = _select_representative_samples(df, "Negative", limit=3)

    return {
        "has_sufficient_evidence": int(summary.get("total", 0)) >= 1,
        "sentiment_summary": summary,
        "positive_keywords": pos_kw,
        "negative_keywords": neg_kw,
        "top_topic_labels": top_topic_labels,
        "high_complaint_categories": high_complaint_cats,
        "positive_samples": pos_samples,
        "negative_samples": neg_samples,
    }


def _fallback_statistical_insights(evidence: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic evidence-only fallback used when the local LLM cannot be loaded."""
    s = evidence["sentiment_summary"]
    pos_kw = ", ".join(evidence["positive_keywords"][:5]) or "none identified"
    neg_kw = ", ".join(evidence["negative_keywords"][:5]) or "none identified"
    topics = ", ".join(evidence["top_topic_labels"][:3]) or "no clustered topics available"

    return {
        "executive_summary": (
            f"Observed across {s['total']:,} reviews: {s['positive_pct']}% Positive, "
            f"{s['neutral_pct']}% Neutral, and {s['negative_pct']}% Negative "
            f"(average rating: {s.get('avg_rating', 'N/A')}). "
            f"Leading themes include {topics}."
        ),
        "complaints_summary": (
            f"Negative feedback ({s['negative']:,} reviews) most frequently references: {neg_kw}."
            if s.get("negative", 0) > 0
            else "No negative reviews are present in the active dataset to report complaints."
        ),
        "strengths_summary": (
            f"Positive feedback ({s['positive']:,} reviews) most frequently highlights: {pos_kw}."
            if s.get("positive", 0) > 0
            else "No positive reviews are present in the active dataset to report strengths."
        ),
        "recommendations_text": (
            f"Prioritize investigating complaints linked to {neg_kw}."
            if s.get("negative", 0) > 0
            else "Insufficient negative feedback evidence to propose corrective actions."
        ),
    }


def generate_business_insights(
    df: pd.DataFrame,
    sentiment_summary: Optional[Dict[str, Any]] = None,
    topics_summary: Optional[pd.DataFrame] = None,
    keywords_dict: Optional[Dict[str, pd.DataFrame]] = None,
    category_summary: Optional[pd.DataFrame] = None,
    representative_reviews: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    allow_llm_download: bool = True,
    max_new_tokens: int = LLM_MAX_NEW_TOKENS,
) -> Dict[str, Any]:
    """Generate grounded natural-language summaries and recommendations via local FLAN-T5."""
    evidence = build_evidence_bundle(
        df=df,
        sentiment_summary=sentiment_summary,
        topics_summary=topics_summary,
        keywords_dict=keywords_dict,
        category_summary=category_summary,
    )

    if not evidence.get("has_sufficient_evidence"):
        return {
            "has_sufficient_evidence": False,
            "llm_used": False,
            "llm_status": LLMStatus(available=False, model_id=LOCAL_LLM_MODEL_ID, error="Insufficient dataset records."),
            "executive_summary": "Insufficient customer feedback evidence available to generate insights.",
            "complaints_summary": "Insufficient evidence.",
            "strengths_summary": "Insufficient evidence.",
            "recommendations_text": "Upload or load a valid customer review dataset to generate recommendations.",
            "topic_findings": [],
            "evidence": evidence,
        }

    fallback = _fallback_statistical_insights(evidence)

    evidence_blob = " ".join(
        evidence.get("positive_keywords", [])
        + evidence.get("negative_keywords", [])
        + evidence.get("positive_samples", [])
        + evidence.get("negative_samples", [])
    )

    exec_out, status = generate_with_local_llm(
        build_executive_summary_prompt(evidence),
        max_new_tokens=max_new_tokens,
        allow_download=allow_llm_download,
    )
    if not _is_valid_grounded_output(exec_out, evidence_blob):
        exec_out = None
    llm_used = bool(status.available)

    if status.available:
        comp_out, _ = (
            generate_with_local_llm(
                build_complaints_prompt(evidence),
                max_new_tokens=max_new_tokens,
                allow_download=allow_llm_download,
            )
            if evidence["negative_samples"]
            else ("No negative feedback reviews are available in the active dataset.", status)
        )
        if not _is_valid_grounded_output(comp_out, evidence_blob):
            comp_out = None

        str_out, _ = (
            generate_with_local_llm(
                build_strengths_prompt(evidence),
                max_new_tokens=max_new_tokens,
                allow_download=allow_llm_download,
            )
            if evidence["positive_samples"]
            else ("No positive feedback reviews are available in the active dataset.", status)
        )
        if not _is_valid_grounded_output(str_out, evidence_blob):
            str_out = None

        rec_out, _ = (
            generate_with_local_llm(
                build_recommendations_prompt(evidence),
                max_new_tokens=max_new_tokens,
                allow_download=allow_llm_download,
            )
            if evidence["negative_samples"]
            else ("Insufficient negative feedback evidence to suggest corrective improvements.", status)
        )
        if not _is_valid_grounded_output(rec_out, evidence_blob):
            rec_out = None
    else:
        comp_out = fallback["complaints_summary"]
        str_out = fallback["strengths_summary"]
        rec_out = fallback["recommendations_text"]

    # Topic-level findings (top 4 clusters by size)
    topic_findings: List[Dict[str, Any]] = []
    if topics_summary is not None and not topics_summary.empty:
        for _, trow in topics_summary.head(4).iterrows():
            cid = str(trow.get("topic_id", ""))
            label = str(trow.get("topic_label", f"Topic {cid}"))
            pos_pct = float(trow.get("positive_pct", 0.0))
            neg_pct = float(trow.get("negative_pct", 0.0))
            reviews_cnt = int(trow.get("reviews", 0))

            rep_texts: List[str] = []
            if representative_reviews and cid in representative_reviews:
                rep_texts = [str(r.get("review_text", "")) for r in representative_reviews[cid]]

            kws = [p.strip() for p in label.split(":", 1)[-1].split("/") if p.strip()]
            topic_summary_text: Optional[str] = None
            if status.available:
                candidate, _ = generate_with_local_llm(
                    build_topic_summary_prompt(label, kws, pos_pct, neg_pct, rep_texts),
                    max_new_tokens=96,
                    allow_download=allow_llm_download,
                )
                if _is_valid_grounded_output(candidate, evidence_blob + " ".join(rep_texts)):
                    topic_summary_text = candidate

            topic_findings.append(
                {
                    "topic_id": cid,
                    "topic_label": label,
                    "reviews": reviews_cnt,
                    "positive_pct": pos_pct,
                    "negative_pct": neg_pct,
                    "summary": topic_summary_text
                    or f"{label} covers {reviews_cnt:,} reviews ({pos_pct}% positive, {neg_pct}% negative).",
                    "llm_generated": bool(topic_summary_text),
                }
            )

    return {
        "has_sufficient_evidence": True,
        "llm_used": llm_used,
        "llm_status": status,
        "executive_summary": exec_out or fallback["executive_summary"],
        "complaints_summary": comp_out or fallback["complaints_summary"],
        "strengths_summary": str_out or fallback["strengths_summary"],
        "recommendations_text": rec_out or fallback["recommendations_text"],
        "topic_findings": topic_findings,
        "evidence": evidence,
    }
