"""Cached backend service layer bridging ML/NLP/GenAI modules and Streamlit UI."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from config.settings import (
    CLEANED_DATA_GZ_PATH,
    CLEANED_DATA_PATH,
    KMEANS_MODEL_PATH,
    SAMPLE_DATA_PATH,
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
from src.data.upload_security import (
    AI_COOLDOWN_SECONDS,
    MAX_UPLOAD_ROWS,
    check_rate_limit,
    redact_pii,
)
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
UPLOADED_CACHE_KEY = "uploaded_analytics_cache"
AI_INSIGHTS_CACHE_KEY = "cached_ai_insights"
AI_LAST_TRIGGER_KEY = "ai_last_trigger_ts"


def has_cleaned_dataset() -> bool:
    """Return True when either cleaned_reviews.csv or cleaned_reviews.csv.gz exists."""
    return CLEANED_DATA_PATH.exists() or CLEANED_DATA_GZ_PATH.exists()


def has_default_dataset() -> bool:
    """Return True when cleaned dataset (.csv or .csv.gz) or sample_reviews.csv exists."""
    return has_cleaned_dataset() or SAMPLE_DATA_PATH.exists()


def is_using_sample_fallback() -> bool:
    """Return True when running without cleaned dataset (only sample_reviews.csv exists)."""
    return (not has_cleaned_dataset()) and SAMPLE_DATA_PATH.exists()


def initialize_backend_state() -> None:
    """Initialize dataset mode and uploaded-data session keys."""
    if DATASET_MODE_KEY not in st.session_state:
        st.session_state[DATASET_MODE_KEY] = "cleaned" if has_default_dataset() else "empty"
    if UPLOADED_DF_KEY not in st.session_state:
        st.session_state[UPLOADED_DF_KEY] = None
    if UPLOADED_META_KEY not in st.session_state:
        st.session_state[UPLOADED_META_KEY] = None
    if UPLOADED_TOPICS_KEY not in st.session_state:
        st.session_state[UPLOADED_TOPICS_KEY] = None
    if UPLOADED_CACHE_KEY not in st.session_state:
        st.session_state[UPLOADED_CACHE_KEY] = {}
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
    st.session_state[UPLOADED_CACHE_KEY] = {}
    st.session_state[AI_INSIGHTS_CACHE_KEY] = None
    st.session_state[DATASET_MODE_KEY] = "empty"


def restore_cleaned_dataset() -> None:
    """Switch active dataset mode back to cleaned_reviews.csv or sample_reviews.csv fallback."""
    initialize_backend_state()
    st.session_state[AI_INSIGHTS_CACHE_KEY] = None
    st.session_state[DATASET_MODE_KEY] = "cleaned" if has_default_dataset() else "empty"


def _compute_filter_options(df: pd.DataFrame) -> Dict[str, Any]:
    """Extract sorted sentiment and top category/product filter options once."""
    group_col = (
        "product_category"
        if "product_category" in df.columns
        else ("product_name" if "product_name" in df.columns else None)
    )
    sentiment_options = (
        ["All"] + sorted(df["sentiment"].dropna().astype(str).unique().tolist())
        if "sentiment" in df.columns
        else ["All"]
    )
    top_group_options = (
        ["All"] + df[group_col].dropna().astype(str).value_counts().head(40).index.tolist()
        if group_col
        else ["All"]
    )
    return {
        "group_col": group_col,
        "sentiment_options": sentiment_options,
        "top_group_options": top_group_options,
    }


def _compute_quality_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute column schema table, missing count, and duplicate count once."""
    schema_rows = {
        "Column Name": [str(c) for c in df.columns],
        "Data Type": [str(df[c].dtype) for c in df.columns],
        "Non-Null": [f"{int(df[c].notna().sum()):,}" for c in df.columns],
        "Missing": [f"{int(df[c].isna().sum()):,}" for c in df.columns],
    }
    return {
        "schema_df": pd.DataFrame(schema_rows),
        "total_missing": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


@st.cache_resource(show_spinner=False)
def load_cleaned_dataset_cached() -> Optional[pd.DataFrame]:
    """Load cleaned_reviews.csv (or compressed .csv.gz for Cloud), else fall back to sample_reviews.csv."""
    if CLEANED_DATA_PATH.exists():
        try:
            return pd.read_csv(CLEANED_DATA_PATH, engine="pyarrow")
        except Exception:
            return pd.read_csv(CLEANED_DATA_PATH, low_memory=False)

    if CLEANED_DATA_GZ_PATH.exists():
        return pd.read_csv(CLEANED_DATA_GZ_PATH, compression="gzip", low_memory=False)

    if SAMPLE_DATA_PATH.exists():
        raw_sample = pd.read_csv(SAMPLE_DATA_PATH, low_memory=False)
        cleaned_sample, _ = clean_dataset(
            raw_sample,
            deduplicate=False,
            strict_optional_fields=False,
        )
        if SENTIMENT_PIPELINE_PATH.exists() and not cleaned_sample.empty:
            preds_df = predict_batch(cleaned_sample["cleaned_text"], already_cleaned=True)
            for col in preds_df.columns:
                cleaned_sample[col] = preds_df[col].values
        return cleaned_sample

    return None


@st.cache_data(show_spinner=False)
def get_cleaned_sentiment_summary_bundle() -> Optional[Dict[str, Any]]:
    """Compute and cache fast polarity summaries, distributions, and filter options."""
    df = load_cleaned_dataset_cached()
    if df is None or df.empty:
        return None
    return {
        "sentiment_summary": compute_sentiment_summary(df),
        "by_rating": get_sentiment_by_rating(df),
        "by_category": get_sentiment_by_category(df, top_n=12),
        "trends": get_sentiment_trends(df),
        "filter_options": _compute_filter_options(df),
    }


@st.cache_data(show_spinner=False)
def get_cleaned_sentiment_keywords_cached() -> Optional[Dict[str, pd.DataFrame]]:
    """Compute and cache overall and per-polarity keywords for the cleaned or fallback dataset."""
    df = load_cleaned_dataset_cached()
    if df is None or df.empty:
        return None
    min_df_val = 2 if is_using_sample_fallback() else 20
    return extract_sentiment_keywords(df, top_n=12, min_df=min_df_val)


@st.cache_data(show_spinner=False)
def get_cleaned_category_keywords_cached() -> Optional[Dict[str, pd.DataFrame]]:
    """Compute and cache per-category/product keywords for the cleaned dataset."""
    df = load_cleaned_dataset_cached()
    if df is None or df.empty:
        return None
    return extract_category_keywords(df, top_categories=10, top_n=10)


@st.cache_data(show_spinner=False)
def get_cleaned_categories_cached() -> Optional[Dict[str, Any]]:
    """Compute and cache category analytics highlights for the cleaned dataset."""
    df = load_cleaned_dataset_cached()
    if df is None or df.empty:
        return None
    return analyze_categories(df, top_n=12)


@st.cache_data(show_spinner=False)
def get_cleaned_quality_summary_cached() -> Optional[Dict[str, Any]]:
    """Compute and cache schema and duplicate/missing metrics for cleaned_reviews.csv."""
    df = load_cleaned_dataset_cached()
    if df is None or df.empty:
        return None
    return _compute_quality_summary(df)


@st.cache_data(show_spinner=False)
def get_cleaned_evidence_cached() -> Optional[Dict[str, Any]]:
    """Compute and cache deterministic statistical evidence bundle for cleaned_reviews.csv."""
    df = load_cleaned_dataset_cached()
    sent_bundle = get_cleaned_sentiment_summary_bundle()
    keywords = get_cleaned_sentiment_keywords_cached()
    categories = get_cleaned_categories_cached()
    topics = get_active_topics_bundle()
    if df is None or df.empty or not sent_bundle:
        return None
    return build_evidence_bundle(
        df=df,
        sentiment_summary=sent_bundle["sentiment_summary"],
        topics_summary=topics["topics_summary"] if topics else None,
        keywords_dict=keywords,
        category_summary=categories["summary"] if categories else None,
    )


def get_cleaned_analytics_bundle() -> Optional[Dict[str, Any]]:
    """Return complete cached analytics bundle for cleaned_reviews.csv."""
    sent_bundle = get_cleaned_sentiment_summary_bundle()
    if sent_bundle is None:
        return None
    return {
        "sentiment_summary": sent_bundle["sentiment_summary"],
        "by_rating": sent_bundle["by_rating"],
        "by_category": sent_bundle["by_category"],
        "trends": sent_bundle["trends"],
        "filter_options": sent_bundle["filter_options"],
        "keywords": get_cleaned_sentiment_keywords_cached(),
        "category_keywords": get_cleaned_category_keywords_cached(),
        "categories": get_cleaned_categories_cached(),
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
        return ("No Default Dataset", "negative")
    if is_using_sample_fallback():
        return (f"Sample Demo ({len(df):,} reviews)", "neutral")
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
    max_rows: Optional[int] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Tuple[bool, ValidationResult, Optional[Dict[str, Any]]]:
    """Validate, safely clean, and score an uploaded CSV without altering training data."""
    def _report(pct: int, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(pct, msg)

    _report(10, "Validating columns & dataset schema... (10%)")
    effective_cap = min(int(max_rows), MAX_UPLOAD_ROWS) if (max_rows is not None and max_rows > 0) else MAX_UPLOAD_ROWS
    total_raw_rows = len(raw_df)
    if total_raw_rows > effective_cap:
        working_df = raw_df.sample(n=effective_cap, random_state=42).reset_index(drop=True)
    else:
        working_df = raw_df.copy()

    # Apply optional user column mapping overrides safely without colliding column names.
    if column_overrides:
        for target_name, src_col in column_overrides.items():
            if not src_col or src_col not in working_df.columns or src_col == target_name:
                continue
            if target_name in working_df.columns:
                working_df = working_df.rename(columns={target_name: f"_unmapped_{target_name}"})
            working_df = working_df.rename(columns={src_col: target_name})

    val_result = validate_dataset(working_df, require_sentiment=False, require_rating=False)
    if not val_result.is_valid:
        return False, val_result, None

    _report(30, f"Cleaning {len(working_df):,} reviews & normalizing text... (30%)")
    cleaned_df, clean_summary = clean_dataset(
        working_df,
        deduplicate=True,
        strict_optional_fields=False,
    )
    if cleaned_df.empty:
        val_result.is_valid = False
        val_result.errors.append("No valid non-empty review records remained after cleaning.")
        return False, val_result, None

    # Redact obvious emails/phone numbers in uploaded display columns before UI rendering.
    for pii_col in ("review_text", "review_title", "review_summary"):
        if pii_col in cleaned_df.columns:
            cleaned_df[pii_col] = cleaned_df[pii_col].map(redact_pii)

    # Score sentiment using trained pipeline if available (reuse already-cleaned text).
    if SENTIMENT_PIPELINE_PATH.exists():
        _report(55, f"Running ML sentiment predictions on {len(cleaned_df):,} reviews... (55%)")
        preds_df = predict_batch(cleaned_df["cleaned_text"], already_cleaned=True)
        for col in preds_df.columns:
            cleaned_df[col] = preds_df[col].values
        # Use model prediction as active sentiment when CSV lacks sentiment or has missing labels.
        if "sentiment" not in cleaned_df.columns:
            cleaned_df["sentiment"] = cleaned_df["predicted_sentiment"]
            cleaned_df["sentiment_source"] = "Model Prediction"
        else:
            missing_sent = cleaned_df["sentiment"].isna()
            if missing_sent.any():
                cleaned_df.loc[missing_sent, "sentiment"] = cleaned_df.loc[missing_sent, "predicted_sentiment"]
            cleaned_df["sentiment_source"] = "CSV Label + Model Prediction"
    elif "sentiment" not in cleaned_df.columns:
        val_result.warnings.append(
            "Trained sentiment model not found and CSV lacks a sentiment column; sentiment visuals unavailable."
        )

    # Assign K-Means topics if topic artifacts exist.
    topics_result: Optional[Dict[str, Any]] = None
    if TOPIC_VECTORIZER_PATH.exists() and KMEANS_MODEL_PATH.exists():
        _report(80, "Assigning K-Means topic clusters & extracting top terms... (80%)")
        try:
            topics_result = discover_topics(
                cleaned_df,
                text_col="review_text",
                sentiment_col="sentiment" if "sentiment" in cleaned_df.columns else "",
                top_keywords_n=8,
                top_reviews_n=3,
                already_cleaned=True,
            )
            cleaned_df = topics_result["df"]
        except Exception as exc:
            val_result.warnings.append(f"Topic assignment skipped for uploaded dataset: {exc}")

    if max_rows is not None and max_rows > 0 and total_raw_rows > max_rows:
        val_result.warnings.insert(
            0,
            f"Fast Cloud Sampling active: analyzed {len(working_df):,} randomly sampled rows out of {total_raw_rows:,} total uploaded rows.",
        )

    _report(95, "Finalizing active workspace dataset... (95%)")

    initialize_backend_state()
    st.session_state[UPLOADED_DF_KEY] = cleaned_df
    st.session_state[UPLOADED_TOPICS_KEY] = topics_result
    st.session_state[UPLOADED_CACHE_KEY] = {}
    st.session_state[AI_INSIGHTS_CACHE_KEY] = None
    st.session_state[UPLOADED_META_KEY] = {
        "filename": filename,
        "rows": len(cleaned_df),
        "raw_rows": total_raw_rows,
        "columns": len(cleaned_df.columns),
        "size_kb": round(size_bytes / 1024, 2),
        "cleaning_summary": clean_summary,
        "validation_warnings": val_result.warnings,
        "validation_stats": val_result.stats,
    }
    st.session_state[DATASET_MODE_KEY] = "uploaded"
    return True, val_result, clean_summary


def _get_uploaded_cache_slot() -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    """Return active uploaded DataFrame and its per-upload cache dictionary."""
    df = get_active_reviews_df()
    if df is None or df.empty:
        return None, None
    cache = st.session_state.setdefault(UPLOADED_CACHE_KEY, {})
    return df, cache


def get_active_sentiment_bundle() -> Optional[Dict[str, Any]]:
    """Return lightweight sentiment summaries, charts, and filter options for active data."""
    mode = get_dataset_mode()
    if mode == "empty":
        return None
    if mode == "uploaded":
        df, cache = _get_uploaded_cache_slot()
        if df is None:
            return None
        if "sentiment_bundle" not in cache:
            cache["sentiment_bundle"] = {
                "sentiment_summary": compute_sentiment_summary(df),
                "by_rating": get_sentiment_by_rating(df),
                "by_category": get_sentiment_by_category(df, top_n=12),
                "trends": get_sentiment_trends(df),
                "filter_options": _compute_filter_options(df),
            }
        return cache["sentiment_bundle"]
    return get_cleaned_sentiment_summary_bundle()


def get_active_filter_options() -> Dict[str, Any]:
    """Return cached dropdown filter options for Overview and Sentiment tables."""
    bundle = get_active_sentiment_bundle()
    if bundle and "filter_options" in bundle:
        return bundle["filter_options"]
    return {"group_col": None, "sentiment_options": ["All"], "top_group_options": ["All"]}


def get_active_quality_summary() -> Optional[Dict[str, Any]]:
    """Return cached schema and missing/duplicate summary for Upload Dataset page."""
    mode = get_dataset_mode()
    if mode == "empty":
        return None
    if mode == "uploaded":
        df, cache = _get_uploaded_cache_slot()
        if df is None:
            return None
        if "quality" not in cache:
            cache["quality"] = _compute_quality_summary(df)
        return cache["quality"]
    return get_cleaned_quality_summary_cached()


def get_active_keywords_bundle() -> Optional[Dict[str, Any]]:
    """Return sentiment keywords, category keywords, and category highlights for Keyword Analysis."""
    mode = get_dataset_mode()
    if mode == "empty":
        return None
    if mode == "uploaded":
        df, cache = _get_uploaded_cache_slot()
        if df is None:
            return None
        if "keywords" not in cache:
            cache["keywords"] = extract_sentiment_keywords(df, top_n=12, min_df=2)
        if "category_keywords" not in cache:
            cache["category_keywords"] = extract_category_keywords(df, top_categories=10, top_n=10)
        if "categories" not in cache:
            cache["categories"] = analyze_categories(df, top_n=12)
        return {
            "keywords": cache["keywords"],
            "category_keywords": cache["category_keywords"],
            "categories": cache["categories"],
        }
    return {
        "keywords": get_cleaned_sentiment_keywords_cached(),
        "category_keywords": get_cleaned_category_keywords_cached(),
        "categories": get_cleaned_categories_cached(),
    }


def get_active_categories_bundle() -> Optional[Dict[str, Any]]:
    """Return category analytics summary and highlights without computing per-category keywords."""
    mode = get_dataset_mode()
    if mode == "empty":
        return None
    if mode == "uploaded":
        df, cache = _get_uploaded_cache_slot()
        if df is None:
            return None
        if "categories" not in cache:
            cache["categories"] = analyze_categories(df, top_n=12)
        return cache["categories"]
    return get_cleaned_categories_cached()


def get_active_analytics_bundle() -> Optional[Dict[str, Any]]:
    """Return full analytics bundle for the active dataset ('cleaned' or 'uploaded')."""
    mode = get_dataset_mode()
    if mode == "empty":
        return None
    if mode == "uploaded":
        sent = get_active_sentiment_bundle()
        kw = get_active_keywords_bundle()
        if sent is None or kw is None:
            return None
        return {**sent, **kw}
    return get_cleaned_analytics_bundle()


@st.cache_data(show_spinner=False)
def get_sample_fallback_topics_cached() -> Optional[Dict[str, Any]]:
    """Compute and cache topic discovery on the 12-row sample_reviews.csv fallback."""
    df = load_cleaned_dataset_cached()
    if df is None or df.empty or not (TOPIC_VECTORIZER_PATH.exists() and KMEANS_MODEL_PATH.exists()):
        return None
    try:
        return discover_topics(
            df,
            text_col="review_text",
            sentiment_col="sentiment" if "sentiment" in df.columns else "",
            top_keywords_n=8,
            top_reviews_n=3,
            already_cleaned=True,
        )
    except Exception:
        return None


def get_active_topics_bundle() -> Optional[Dict[str, Any]]:
    """Return topic discovery summary, keywords, and representative reviews for active data."""
    mode = get_dataset_mode()
    if mode == "empty":
        return None
    if mode == "uploaded":
        return st.session_state.get(UPLOADED_TOPICS_KEY)

    if is_using_sample_fallback():
        return get_sample_fallback_topics_cached()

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
    use_cleaned = "cleaned_text" in sample.columns
    preds = predict_batch(
        sample["cleaned_text"] if use_cleaned else sample["review_text"],
        already_cleaned=use_cleaned,
    )
    for col in preds.columns:
        sample[col] = preds[col].values
    return sample


def get_evidence_snapshot() -> Optional[Dict[str, Any]]:
    """Return cached deterministic statistical evidence snapshot for Business Insights & Overview."""
    mode = get_dataset_mode()
    if mode == "empty":
        return None
    if mode == "uploaded":
        df, cache = _get_uploaded_cache_slot()
        if df is None:
            return None
        if "evidence" not in cache:
            sent = get_active_sentiment_bundle()
            if "keywords" not in cache:
                cache["keywords"] = extract_sentiment_keywords(df, top_n=12, min_df=2)
            if "categories" not in cache:
                cache["categories"] = analyze_categories(df, top_n=12)
            topics = get_active_topics_bundle()
            cache["evidence"] = build_evidence_bundle(
                df=df,
                sentiment_summary=sent["sentiment_summary"] if sent else None,
                topics_summary=topics["topics_summary"] if topics else None,
                keywords_dict=cache["keywords"],
                category_summary=cache["categories"]["summary"] if cache.get("categories") else None,
            )
        return cache["evidence"]
    return get_cleaned_evidence_cached()


def can_trigger_ai_insights() -> Tuple[bool, int]:
    """Check whether the per-session cooldown allows regenerating local FLAN-T5 insights."""
    last_ts = st.session_state.get(AI_LAST_TRIGGER_KEY)
    return check_rate_limit(last_ts, time.monotonic(), cooldown_seconds=AI_COOLDOWN_SECONDS)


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
    sent = get_active_sentiment_bundle()
    categories = get_active_categories_bundle()
    evidence = get_evidence_snapshot()
    topics = get_active_topics_bundle()
    if df is None or df.empty or not sent or not evidence:
        return None

    st.session_state[AI_LAST_TRIGGER_KEY] = time.monotonic()
    result = generate_business_insights(
        df=df,
        sentiment_summary=sent["sentiment_summary"],
        topics_summary=topics["topics_summary"] if topics else None,
        keywords_dict={
            "positive": pd.DataFrame({"keyword": evidence.get("positive_keywords", [])}),
            "negative": pd.DataFrame({"keyword": evidence.get("negative_keywords", [])}),
        },
        category_summary=categories["summary"] if categories else None,
        representative_reviews=topics.get("representative_reviews") if topics else None,
        allow_llm_download=True,
    )
    result["mode"] = mode
    st.session_state[AI_INSIGHTS_CACHE_KEY] = result
    return result
