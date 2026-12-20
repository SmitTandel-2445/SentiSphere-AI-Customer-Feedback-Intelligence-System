"""Dataset schema validation and column mapping utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

VALID_RATINGS = {1, 2, 3, 4, 5}
SENTIMENT_NORMALIZATION_MAP: Dict[str, str] = {
    "positive": "Positive",
    "pos": "Positive",
    "negative": "Negative",
    "neg": "Negative",
    "neutral": "Neutral",
    "neu": "Neutral",
}

_COLUMN_CANDIDATES: Dict[str, List[str]] = {
    "review_id": ["review_id", "id"],
    "product_name": ["product_name", "product name", "product", "item_name", "product title", "item"],
    "product_category": [
        "product_category",
        "category",
        "product category",
        "department",
        "department name",
        "class name",
        "division name",
        "sub_category",
        "subcategory",
    ],
    "product_price": ["product_price", "product price", "price"],
    "rating": ["rate", "rating", "stars", "score", "star_rating", "star rating", "overall"],
    "review_title": ["review", "review_title", "title", "headline", "review headline"],
    "review_summary": ["summary", "review_summary", "body"],
    "review_text": [
        "review_text",
        "review text",
        "text",
        "feedback",
        "comment",
        "comments",
        "customer_review",
        "customer review",
        "review_body",
        "review body",
        "content",
        "message",
        "description",
    ],
    "sentiment": ["sentiment", "label", "sentiment_label", "polarity", "sentiment_polarity"],
    "date": ["date", "review_date", "created_at", "timestamp"],
}


@dataclass
class ValidationResult:
    """Structured dataset validation report."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    column_mapping: Dict[str, Optional[str]] = field(default_factory=dict)
    stats: Dict[str, Any] = field(default_factory=dict)


def infer_column_mapping(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Map actual DataFrame column names (case-insensitively) to internal standard names."""
    lower_lookup = {str(col).strip().lower(): str(col) for col in df.columns}
    mapping: Dict[str, Optional[str]] = {}
    for canonical, candidates in _COLUMN_CANDIDATES.items():
        found: Optional[str] = None
        for cand in candidates:
            if cand in lower_lookup:
                found = lower_lookup[cand]
                break
        mapping[canonical] = found
    return mapping


def normalize_sentiment_value(value: Any) -> Optional[str]:
    """Normalize a raw sentiment label into Positive, Negative, Neutral, or None."""
    if pd.isna(value):
        return None
    key = str(value).strip().lower()
    return SENTIMENT_NORMALIZATION_MAP.get(key)


def validate_dataset(
    df: pd.DataFrame,
    require_sentiment: bool = False,
    require_rating: bool = False,
) -> ValidationResult:
    """Validate an input DataFrame for required text columns, duplicates, and value integrity."""
    errors: List[str] = []
    warnings: List[str] = []

    if df is None or not isinstance(df, pd.DataFrame):
        return ValidationResult(is_valid=False, errors=["Input is not a valid DataFrame."])

    if df.empty or len(df.columns) == 0:
        return ValidationResult(is_valid=False, errors=["Dataset is empty or contains no columns."])

    mapping = infer_column_mapping(df)
    has_text = any(
        mapping.get(k) is not None for k in ("review_text", "review_summary", "review_title")
    )
    if not has_text:
        errors.append(
            "No review text column found. Expected a column such as 'Summary', 'Review', or 'review_text'."
        )

    if require_sentiment and mapping.get("sentiment") is None:
        errors.append("Required sentiment column ('Sentiment' or 'sentiment') is missing.")

    if require_rating and mapping.get("rating") is None:
        errors.append("Required rating column ('Rate' or 'rating') is missing.")

    total_rows = int(len(df))
    exact_dups = int(df.duplicated().sum())
    missing_per_col = {
        str(col): int(df[col].isna().sum() + (df[col].dropna().astype(str).str.strip() == "").sum())
        for col in df.columns
    }

    if exact_dups > 0:
        warnings.append(f"Detected {exact_dups:,} exact duplicate rows.")

    invalid_ratings = 0
    rate_col = mapping.get("rating")
    if rate_col is not None:
        rate_num = pd.to_numeric(df[rate_col].astype(str).str.strip(), errors="coerce")
        invalid_ratings = int((~rate_num.isin(VALID_RATINGS)).sum())
        if invalid_ratings > 0:
            warnings.append(f"Detected {invalid_ratings:,} missing or non-1..5 rating values.")

    invalid_sentiments = 0
    sent_col = mapping.get("sentiment")
    if sent_col is not None:
        normed = df[sent_col].map(normalize_sentiment_value)
        invalid_sentiments = int(normed.isna().sum())
        if invalid_sentiments > 0:
            warnings.append(f"Detected {invalid_sentiments:,} missing or unrecognized sentiment values.")

    stats: Dict[str, Any] = {
        "rows": total_rows,
        "columns": int(len(df.columns)),
        "exact_duplicates": exact_dups,
        "invalid_ratings": invalid_ratings,
        "invalid_sentiments": invalid_sentiments,
        "missing_per_column": missing_per_col,
    }

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        column_mapping=mapping,
        stats=stats,
    )
