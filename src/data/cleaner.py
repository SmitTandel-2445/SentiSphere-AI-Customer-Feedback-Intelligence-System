"""Milestone 2: Reusable dataset cleaning pipeline and summary reporting."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from config.settings import CLEANED_DATA_PATH, PROCESSED_DATA_DIR
from src.data.loader import load_raw_dataset
from src.data.validator import VALID_RATINGS, infer_column_mapping, normalize_sentiment_value
from src.preprocessing.text_preprocessor import preprocess_reviews

CLEANING_SUMMARY_PATH = PROCESSED_DATA_DIR / "cleaning_summary.json"

_PRODUCT_NOISE_RE = re.compile(r"\?{2,}|[^\x20-\x7E]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def _clean_display_string(val: object, strip_artifacts: bool = False) -> str:
    """Normalize whitespace in display strings while preserving readable punctuation."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    text = str(val).strip()
    if text.lower() == "nan":
        return ""
    if strip_artifacts:
        text = _PRODUCT_NOISE_RE.sub(" ", text)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def _compose_review_text(title: str, summary: str) -> str:
    """Build display review_text from headline (Review) and detailed body (Summary)."""
    if summary and title:
        if summary.lower() == title.lower():
            return summary
        return f"{title} — {summary}"
    return summary or title


def clean_dataset(
    df: pd.DataFrame,
    deduplicate: bool = True,
    remove_stopwords: bool = True,
    strict_optional_fields: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean raw review data while preserving original display text and creating cleaned_text."""
    if df is None or df.empty:
        raise ValueError("Cannot clean an empty dataset.")

    original_count = int(len(df))
    mapping = infer_column_mapping(df)

    work = pd.DataFrame(index=df.index)

    # 1. Product metadata (deduplicate string normalization across repeated group names)
    prod_col = mapping.get("product_name")
    if prod_col:
        prod_series = df[prod_col]
        prod_map = {val: _clean_display_string(val, strip_artifacts=True) for val in prod_series.unique()}
        work["product_name"] = prod_series.map(prod_map).replace("", "Unknown Product")
    else:
        work["product_name"] = "Unknown Product"

    cat_col = mapping.get("product_category")
    if cat_col:
        cat_series = df[cat_col]
        cat_map = {val: _clean_display_string(val, strip_artifacts=True) for val in cat_series.unique()}
        work["product_category"] = cat_series.map(cat_map).replace("", "Uncategorized")

    price_col = mapping.get("product_price")
    invalid_prices_coerced = 0
    if price_col:
        parsed_price = pd.to_numeric(df[price_col].astype(str).str.strip(), errors="coerce")
        invalid_prices_coerced = int(parsed_price.isna().sum())
        work["product_price"] = parsed_price

    date_col = mapping.get("date")
    if date_col:
        work["date"] = df[date_col]

    # 2. Rating validation
    rate_col = mapping.get("rating")
    invalid_rating_removed = 0
    if rate_col:
        parsed_rate = pd.to_numeric(df[rate_col].astype(str).str.strip(), errors="coerce")
        if strict_optional_fields:
            valid_rate_mask = parsed_rate.isin(VALID_RATINGS)
            invalid_rating_removed = int((~valid_rate_mask).sum())
            work["rating"] = parsed_rate
        else:
            rounded_rate = parsed_rate.round()
            work["rating"] = rounded_rate.where(rounded_rate.isin(VALID_RATINGS))
            valid_rate_mask = pd.Series(True, index=df.index)
    else:
        valid_rate_mask = pd.Series(True, index=df.index)

    # 3. Sentiment label normalization
    sent_col = mapping.get("sentiment")
    invalid_sentiment_removed = 0
    if sent_col:
        norm_sent = df[sent_col].map(normalize_sentiment_value)
        if strict_optional_fields:
            valid_sent_mask = norm_sent.notna()
            # Only count rows not already dropped by rating validation
            invalid_sentiment_removed = int((valid_rate_mask & ~valid_sent_mask).sum())
            work["sentiment"] = norm_sent
        else:
            valid_sent_mask = pd.Series(True, index=df.index)
            if norm_sent.notna().any():
                work["sentiment"] = norm_sent
    else:
        valid_sent_mask = pd.Series(True, index=df.index)

    # 4. Original review title, summary, and display review_text
    title_col = mapping.get("review_title")
    summary_col = mapping.get("review_summary")
    text_col = mapping.get("review_text")

    missing_title_handled = 0
    missing_summary_handled = 0

    if title_col:
        missing_title_handled = int(df[title_col].isna().sum())
        work["review_title"] = df[title_col].map(_clean_display_string)
    else:
        work["review_title"] = ""

    if summary_col:
        missing_summary_handled = int(df[summary_col].isna().sum())
        work["review_summary"] = df[summary_col].map(_clean_display_string)
    elif text_col:
        missing_summary_handled = int(df[text_col].isna().sum())
        work["review_summary"] = df[text_col].map(_clean_display_string)
    else:
        work["review_summary"] = ""

    work["review_text"] = [
        _compose_review_text(t, s) for t, s in zip(work["review_title"], work["review_summary"])
    ]

    empty_review_mask = work["review_text"].str.strip() == ""
    empty_reviews_removed = int((valid_rate_mask & valid_sent_mask & empty_review_mask).sum())

    # Apply structural validity filters
    keep_mask = valid_rate_mask & valid_sent_mask & (~empty_review_mask)
    work = work.loc[keep_mask].copy()

    if "rating" in work.columns:
        if work["rating"].isna().any():
            work["rating"] = work["rating"].astype("Int64")
        else:
            work["rating"] = work["rating"].astype(int)

    # 5. Deduplication using record identity
    duplicates_removed = 0
    if deduplicate and not work.empty:
        dedup_cols = [c for c in ["product_name", "review_title", "review_summary", "rating", "sentiment"] if c in work.columns]
        before_dedup = len(work)
        work = work.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
        duplicates_removed = int(before_dedup - len(work))
    else:
        work = work.reset_index(drop=True)

    # 6. Preprocessed text column for ML/NLP (preserving negations)
    # Use review_text (headline + summary) so short titles like 'worst experience ever!' add signal.
    work["cleaned_text"] = preprocess_reviews(
        work["review_text"],
        remove_stopwords=remove_stopwords,
        preserve_punctuation=False,
    )

    empty_cleaned_mask = work["cleaned_text"].str.strip() == ""
    empty_cleaned_removed = int(empty_cleaned_mask.sum())
    if empty_cleaned_removed > 0:
        work = work.loc[~empty_cleaned_mask].reset_index(drop=True)

    final_count = int(len(work))
    total_removed = original_count - final_count

    summary: Dict[str, Any] = {
        "original_record_count": original_count,
        "records_removed_total": total_removed,
        "breakdown_removed": {
            "invalid_rating_rows": invalid_rating_removed,
            "missing_or_invalid_sentiment_rows": invalid_sentiment_removed,
            "empty_review_rows": empty_reviews_removed,
            "duplicate_rows": duplicates_removed,
            "empty_after_preprocessing_rows": empty_cleaned_removed,
        },
        "missing_values_handled": {
            "missing_review_title_filled": missing_title_handled,
            "missing_review_summary_filled_or_fallback": missing_summary_handled,
            "invalid_or_missing_price_coerced_nan": invalid_prices_coerced,
        },
        "final_record_count": final_count,
        "retention_pct": round((final_count / original_count) * 100, 2) if original_count else 0.0,
        "sentiment_distribution": (
            {str(k): int(v) for k, v in work["sentiment"].value_counts().to_dict().items()}
            if "sentiment" in work.columns
            else {}
        ),
        "rating_distribution": (
            {str(k): int(v) for k, v in work["rating"].value_counts().sort_index().to_dict().items()}
            if "rating" in work.columns
            else {}
        ),
    }

    return work, summary


def run_cleaning_pipeline(
    output_csv_path: Path = CLEANED_DATA_PATH,
    summary_json_path: Path = CLEANING_SUMMARY_PATH,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load the raw dataset, clean and preprocess it, and save to data/processed/."""
    raw_df, metadata = load_raw_dataset()
    cleaned_df, summary = clean_dataset(raw_df)
    summary["source_file"] = metadata["file_path"]
    summary["output_file"] = str(output_csv_path)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_csv_path, index=False, encoding="utf-8")
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return cleaned_df, summary


if __name__ == "__main__":
    df_clean, clean_summary = run_cleaning_pipeline()
    print("=== MILESTONE 2 CLEANING COMPLETE ===")
    print(json.dumps(clean_summary, indent=2))
    print("\nSample cleaned rows:")
    print(df_clean[["rating", "sentiment", "review_text", "cleaned_text"]].head(8).to_string())
