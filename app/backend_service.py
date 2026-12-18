"""Cached backend service layer bridging ML/NLP/GenAI modules and Streamlit UI."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from config.settings import (
    CLEANED_DATA_PATH,
    KMEANS_MODEL_PATH,
    SENTIMENT_EVAL_REPORT_PATH,
    SENTIMENT_PIPELINE_PATH,
    TOPIC_METADATA_PATH,
    TOPIC_VECTORIZER_PATH,
)
from src.analytics.category_analytics import analyze_categories
from src.analytics.keyword_extractor import extract_category_keywords, extract_sentiment_keywords
from src.analytics.sentiment_analytics import (
    compute_sentiment_summary,
    get_sentiment_by_category,
    get_sentiment_by_rating,
    get_sentiment_trends,
)
from src.data.cleaner import clean_dataset
from src.data.validator import ValidationResult, validate_dataset
from src.genai.insight_generator import build_evidence_bundle, generate_business_insights
from src.sentiment.evaluate import load_evaluation_report
from src.sentiment.predict import predict_batch, predict_sentiment
from src.topics.clustering import load_topic_metadata
from src.topics.topic_analyzer import discover_topics

DATASET_MODE_KEY = "dataset_mode"  # 'cleaned' | 'uploaded' | 'empty'
UPLOADED_DF_KEY = "uploaded_df"
UPLOADED_META_KEY = "uploaded_meta"
UPLOADED_TOPICS_KEY = "uploaded_topics"
AI_INSIGHTS_CACHE_KEY = "cached_ai_insights"


def initialize_backend_state() -> None:
    """Initialize dataset mode and uploaded-data session keys."""
    if DATASET_MODE_KEY not in st.session_state:
        st.session_state[DATASET_MODE_KEY] = "cleaned" if CLEANED_DATA_PATH.exists() else "empty"
    if UPLOADED_DF_KEY not in st.session_state:
        st.session_state[UPLOADED_DF_KEY] = None
    if UPLOADED_META_KEY not in st.session_state:
        st.session_state[UPLOADED_META_KEY] = None
    if UPLOADED_TOPICS_KEY not in st.session_state:
        st.session_state[UPLOADED_TOPICS_KEY] = None
    if AI_INSIGHTS_CACHE_KEY not in st.session_state:
        st.session_state[AI_INSIGHTS_CACHE_KEY] = None


def get_dataset_mode() -> str:
    """Return active dataset mode ('cleaned', 'uploaded', or 'empty')."""
    initialize_backend_state()
    return str(st.session_state[DATASET_MODE_KEY])


def clear_active_dataset() -> None:
    """Switch to empty state and clear any uploaded dataset from session state."""
    initialize_backend_state()
    st.session_state[UPLOADED_DF_KEY] = None
    st.session_state[UPLOADED_META_KEY] = None
    st.session_state[UPLOADED_TOPICS_KEY] = None
    st.session_state[AI_INSIGHTS_CACHE_KEY] = None
    st.session_state[DATASET_MODE_KEY] = "empty"


def restore_cleaned_dataset() -> None:
    """Switch active dataset mode back to the cleaned training/analytics dataset."""
    initialize_backend_state()
    st.session_state[AI_INSIGHTS_CACHE_KEY] = None
    st.session_state[DATASET_MODE_KEY] = "cleaned" if CLEANED_DATA_PATH.exists() else "empty"


@st.cache_data(show_spinner=False)
def load_cleaned_dataset_cached() -> Optional[pd.DataFrame]:
    """Load data/processed/cleaned_reviews.csv once and cache across reruns."""
    if not CLEANED_DATA_PATH.exists():
        return None
    return pd.read_csv(CLEANED_DATA_PATH, low_memory=False)


@st.cache_data(show_spinner=False)
def get_cleaned_analytics_bundle() -> Optional[Dict[str, Any]]:
    """Compute and cache sentiment, keyword, and category analytics for cleaned_reviews.csv."""
    df = load_cleaned_dataset_cached()
    if df is None or df.empty:
        return None

    sent_summary = compute_sentiment_summary(df)
    by_rating = get_sentiment_by_rating(df)
    by_category = get_sentiment_by_category(df, top_n=12)
    trends = get_sentiment_trends(df)
    keywords = extract_sentiment_keywords(df, top_n=12, min_df=20)
    category_keywords = extract_category_keywords(df, top_categories=10, top_n=10)
    categories = analyze_categories(df, top_n=12)

    return {
        "sentiment_summary": sent_summary,
        "by_rating": by_rating,
        "by_category": by_category,
        "trends": trends,
        "keywords": keywords,
        "category_keywords": category_keywords,
        "categories": categories,
    }


@st.cache_data(show_spinner=False)
def get_cached_topic_metadata() -> Optional[Dict[str, Any]]:
    """Load persisted topic clustering metadata for the cleaned dataset."""
    return load_topic_metadata(TOPIC_METADATA_PATH)


@st.cache_data(show_spinner=False)
def get_cached_eval_report() -> Optional[Dict[str, Any]]:
    """Load persisted sentiment model evaluation metrics."""
    return load_evaluation_report(SENTIMENT_EVAL_REPORT_PATH)


def get_active_reviews_df() -> Optional[pd.DataFrame]:
    """Return the active DataFrame ('cleaned' or 'uploaded'), or None when empty."""
    mode = get_dataset_mode()
    if mode == "empty":
        return None
    if mode == "uploaded":
        uploaded = st.session_state.get(UPLOADED_DF_KEY)
        if isinstance(uploaded, pd.DataFrame):
            return uploaded
    return load_cleaned_dataset_cached()


def get_uploaded_meta() -> Optional[Dict[str, Any]]:
    """Return metadata and validation summary for the uploaded CSV, if active."""
    initialize_backend_state()
    return st.session_state.get(UPLOADED_META_KEY)


def get_dataset_status() -> Tuple[str, str]:
    """Return (status_label, tone) describing the active dataset."""
    mode = get_dataset_mode()
    if mode == "empty":
        return ("No Dataset Loaded", "neutral")
    if mode == "uploaded":
        meta = get_uploaded_meta() or {}
        fname = meta.get("filename", "Uploaded CSV")
        rows = meta.get("rows", 0)
        return (f"Uploaded: {fname} ({rows:,} rows)", "positive")
    df = load_cleaned_dataset_cached()
    if df is None:
        return ("Cleaned Dataset Missing", "negative")
    return (f"Flipkart Cleaned ({len(df):,} reviews)", "accent")


def models_ready() -> Dict[str, bool]:
    """Report availability of persisted ML model artifacts."""
    return {
        "sentiment_model": SENTIMENT_PIPELINE_PATH.exists(),
        "topic_models": TOPIC_VECTORIZER_PATH.exists() and KMEANS_MODEL_PATH.exists(),
        "eval_report": SENTIMENT_EVAL_REPORT_PATH.exists(),
        "topic_metadata": TOPIC_METADATA_PATH.exists(),
    }


def process_uploaded_csv(
    raw_df: pd.DataFrame,
    filename: str,
    size_bytes: int,
    column_overrides: Optional[Dict[str, Optional[str]]] = None,
) -> Tuple[bool, ValidationResult, Optional[Dict[str, Any]]]:
    """Validate, safely clean, and score an uploaded CSV without altering training data."""
    working_df = raw_df.copy()

    # Apply optional user column mapping overrides cleanly before validation/cleaning.
    if column_overrides:
        rename_map = {}
        for target_name, src_col in column_overrides.items():
            if src_col and src_col in working_df.columns and src_col != target_name:
                rename_map[src_col] = target_name
        if rename_map:
            working_df = working_df.rename(columns=rename_map)

    val_result = validate_dataset(working_df, require_sentiment=False, require_rating=False)
    if not val_result.is_valid:
        return False, val_result, None

    cleaned_df, clean_summary = clean_dataset(working_df, deduplicate=True)
    if cleaned_df.empty:
        val_result.is_valid = False
        val_result.errors.append("No valid non-empty review records remained after cleaning.")
        return False, val_result, None

    # Score sentiment using trained pipeline if available.
    if SENTIMENT_PIPELINE_PATH.exists():
        preds_df = predict_batch(cleaned_df["review_text"])
        for col in preds_df.columns:
            cleaned_df[col] = preds_df[col].values
        # Use model prediction as active sentiment when uploaded CSV has no ground-truth label.
        if "sentiment" not in cleaned_df.columns:
            cleaned_df["sentiment"] = cleaned_df["predicted_sentiment"]
            cleaned_df["sentiment_source"] = "Model Prediction"
        else:
            cleaned_df["sentiment_source"] = "CSV Label + Model Prediction"
    elif "sentiment" not in cleaned_df.columns:
        val_result.warnings.append(
            "Trained sentiment model not found and CSV lacks a sentiment column; sentiment visuals unavailable."
        )

    # Assign K-Means topics if topic artifacts exist.
    topics_result: Optional[Dict[str, Any]] = None
    if TOPIC_VECTORIZER_PATH.exists() and KMEANS_MODEL_PATH.exists():
        topics_result = discover_topics(
            cleaned_df,
            text_col="review_text",
            sentiment_col="sentiment" if "sentiment" in cleaned_df.columns else "",
            top_keywords_n=8,
            top_reviews_n=3,
            already_cleaned=True,
        )
        cleaned_df = topics_result["df"]

    initialize_backend_state()
    st.session_state[UPLOADED_DF_KEY] = cleaned_df
    st.session_state[UPLOADED_TOPICS_KEY] = topics_result
    st.session_state[AI_INSIGHTS_CACHE_KEY] = None
    st.session_state[UPLOADED_META_KEY] = {
        "filename": filename,
        "rows": len(cleaned_df),
        "raw_rows": len(raw_df),
        "columns": len(cleaned_df.columns),
        "size_kb": round(size_bytes / 1024, 2),
        "cleaning_summary": clean_summary,
        "validation_warnings": val_result.warnings,
        "validation_stats": val_result.stats,
    }
    st.session_state[DATASET_MODE_KEY] = "uploaded"
    return True, val_result, clean_summary


def get_active_analytics_bundle() -> Optional[Dict[str, Any]]:
    """Return analytics bundle for the currently active dataset ('cleaned' or 'uploaded')."""
    mode = get_dataset_mode()
    if mode == "empty":
        return None
    if mode == "uploaded":
        df = get_active_reviews_df()
        if df is None or df.empty:
            return None
        return {
            "sentiment_summary": compute_sentiment_summary(df),
            "by_rating": get_sentiment_by_rating(df),
            "by_category": get_sentiment_by_category(df, top_n=12),
            "trends": get_sentiment_trends(df),
            "keywords": extract_sentiment_keywords(df, top_n=12, min_df=2),
            "category_keywords": extract_category_keywords(df, top_categories=10, top_n=10),
            "categories": analyze_categories(df, top_n=12),
        }
    return get_cleaned_analytics_bundle()


def get_active_topics_bundle() -> Optional[Dict[str, Any]]:
    """Return topic discovery summary, keywords, and representative reviews for active data."""
    mode = get_dataset_mode()
    if mode == "empty":
        return None
    if mode == "uploaded":
        return st.session_state.get(UPLOADED_TOPICS_KEY)

    meta = get_cached_topic_metadata()
    if not meta:
        return None
    return {
        "topics_summary": pd.DataFrame(meta.get("topic_summary", [])),
        "keywords": meta.get("cluster_keywords", {}),
        "labels": meta.get("cluster_labels", {}),
        "representative_reviews": meta.get("representative_reviews", {}),
        "silhouette": meta.get("final_silhouette_cosine"),
        "k_experiments": meta.get("k_experiments", []),
        "total_clustered": meta.get("total_clustered_reviews", 0),
        "note": meta.get("note", ""),
    }


def predict_single_review(text: str) -> Dict[str, Any]:
    """Run single-review prediction safely using the cached sentiment pipeline."""
    return predict_sentiment(text)


@st.cache_data(show_spinner=False)
def get_sample_model_predictions(limit: int = 100) -> pd.DataFrame:
    """Run batch sentiment prediction on a bounded slice of cleaned reviews for UI inspection."""
    df = load_cleaned_dataset_cached()
    if df is None or df.empty or not SENTIMENT_PIPELINE_PATH.exists():
        return pd.DataFrame()
    sample = df.head(limit).copy().reset_index(drop=True)
    preds = predict_batch(sample["review_text"])
    for col in preds.columns:
        sample[col] = preds[col].values
    return sample


def get_evidence_snapshot() -> Optional[Dict[str, Any]]:
    """Build deterministic statistical evidence snapshot for Business Insights."""
    df = get_active_reviews_df()
    analytics = get_active_analytics_bundle()
    topics = get_active_topics_bundle()
    if df is None or df.empty or not analytics:
        return None
    return build_evidence_bundle(
        df=df,
        sentiment_summary=analytics["sentiment_summary"],
        topics_summary=topics["topics_summary"] if topics else None,
        keywords_dict=analytics["keywords"],
        category_summary=analytics["categories"]["summary"] if analytics.get("categories") else None,
    )


def get_or_generate_ai_insights(force_refresh: bool = False) -> Optional[Dict[str, Any]]:
    """Return cached local FLAN-T5 insights or generate them from active analytics evidence."""
    initialize_backend_state()
    mode = get_dataset_mode()
    if mode == "empty":
        return None

    cached = st.session_state.get(AI_INSIGHTS_CACHE_KEY)
    if cached is not None and not force_refresh and cached.get("mode") == mode:
        return cached

    df = get_active_reviews_df()
    analytics = get_active_analytics_bundle()
    topics = get_active_topics_bundle()
    if df is None or df.empty or not analytics:
        return None

    result = generate_business_insights(
        df=df,
        sentiment_summary=analytics["sentiment_summary"],
        topics_summary=topics["topics_summary"] if topics else None,
        keywords_dict=analytics["keywords"],
        category_summary=analytics["categories"]["summary"] if analytics.get("categories") else None,
        representative_reviews=topics.get("representative_reviews") if topics else None,
        allow_llm_download=True,
    )
    result["mode"] = mode
    st.session_state[AI_INSIGHTS_CACHE_KEY] = result
    return result
