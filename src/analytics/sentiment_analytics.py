"""Sentiment distribution, rating correlation, category breakdown, and valid-date trends."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

from src.analytics.keyword_extractor import resolve_category_column


def compute_sentiment_summary(
    df: pd.DataFrame,
    sentiment_col: str = "sentiment",
    rating_col: str = "rating",
) -> Dict[str, Any]:
    """Compute core sentiment counts, shares, and average rating from actual data."""
    if df is None or df.empty:
        return {
            "total": 0,
            "positive": 0,
            "negative": 0,
            "neutral": 0,
            "positive_pct": 0.0,
            "negative_pct": 0.0,
            "neutral_pct": 0.0,
            "avg_rating": None,
        }

    total = int(len(df))
    if sentiment_col in df.columns:
        counts = df[sentiment_col].astype(str).str.strip().str.lower().value_counts()
        pos = int(counts.get("positive", 0))
        neg = int(counts.get("negative", 0))
        neu = int(counts.get("neutral", 0))
    else:
        pos = neg = neu = 0

    avg_rating: Optional[float] = None
    if rating_col in df.columns:
        nums = pd.to_numeric(df[rating_col], errors="coerce").dropna()
        if not nums.empty:
            avg_rating = round(float(nums.mean()), 2)

    return {
        "total": total,
        "positive": pos,
        "negative": neg,
        "neutral": neu,
        "positive_pct": round((pos / total) * 100, 1) if total else 0.0,
        "negative_pct": round((neg / total) * 100, 1) if total else 0.0,
        "neutral_pct": round((neu / total) * 100, 1) if total else 0.0,
        "avg_rating": avg_rating,
    }


def get_sentiment_by_rating(
    df: pd.DataFrame,
    rating_col: str = "rating",
    sentiment_col: str = "sentiment",
) -> pd.DataFrame:
    """Return sentiment counts and percentages grouped by star rating."""
    if df is None or df.empty or rating_col not in df.columns or sentiment_col not in df.columns:
        return pd.DataFrame(columns=["rating", "Positive", "Neutral", "Negative", "total"])

    work = df[[rating_col, sentiment_col]].copy()
    work[rating_col] = pd.to_numeric(work[rating_col], errors="coerce")
    work = work.dropna(subset=[rating_col, sentiment_col])
    if work.empty:
        return pd.DataFrame(columns=["rating", "Positive", "Neutral", "Negative", "total"])

    work[rating_col] = work[rating_col].astype(int)
    work[sentiment_col] = work[sentiment_col].astype(str).str.strip()

    ct = pd.crosstab(work[rating_col], work[sentiment_col])
    for col in ("Positive", "Neutral", "Negative"):
        if col not in ct.columns:
            ct[col] = 0
    ct = ct[["Positive", "Neutral", "Negative"]].copy()
    ct["total"] = ct.sum(axis=1)
    return ct.reset_index().rename(columns={rating_col: "rating"})


def get_sentiment_by_category(
    df: pd.DataFrame,
    category_col: Optional[str] = None,
    sentiment_col: str = "sentiment",
    top_n: int = 15,
) -> pd.DataFrame:
    """Return sentiment counts and percentages grouped by category or product."""
    col = category_col or resolve_category_column(df)
    if col is None or df.empty or sentiment_col not in df.columns:
        return pd.DataFrame(columns=["group", "total", "Positive", "Neutral", "Negative", "positive_pct", "negative_pct"])

    top_groups = df[col].dropna().astype(str).str.strip().value_counts().head(top_n).index.tolist()
    sub = df[df[col].astype(str).str.strip().isin(top_groups)].copy()
    sub["_group"] = sub[col].astype(str).str.strip()
    sub["_sent"] = sub[sentiment_col].astype(str).str.strip()

    ct = pd.crosstab(sub["_group"], sub["_sent"])
    for c in ("Positive", "Neutral", "Negative"):
        if c not in ct.columns:
            ct[c] = 0
    ct = ct[["Positive", "Neutral", "Negative"]].copy()
    ct["total"] = ct.sum(axis=1)
    ct["positive_pct"] = (ct["Positive"] / ct["total"] * 100).round(1)
    ct["negative_pct"] = (ct["Negative"] / ct["total"] * 100).round(1)
    return (
        ct.sort_values("total", ascending=False)
        .reset_index()
        .rename(columns={"_group": "group"})
    )


def get_sentiment_trends(
    df: pd.DataFrame,
    sentiment_col: str = "sentiment",
    date_col: Optional[str] = None,
    freq: str = "W",
) -> Dict[str, Any]:
    """Compute review sentiment trends ONLY when a valid date column exists."""
    if df is None or df.empty or sentiment_col not in df.columns:
        return {
            "available": False,
            "reason": "No dataset available for trend calculation.",
            "data": pd.DataFrame(),
        }

    resolved_date = date_col
    if resolved_date is None:
        for cand in ("date", "review_date", "created_at", "timestamp", "Date"):
            if cand in df.columns:
                resolved_date = cand
                break

    if resolved_date is None or resolved_date not in df.columns:
        return {
            "available": False,
            "reason": "No date/timestamp column exists in the active dataset; time-series trend skipped.",
            "data": pd.DataFrame(),
        }

    parsed_dates = pd.to_datetime(df[resolved_date], errors="coerce")
    valid_mask = parsed_dates.notna()
    if int(valid_mask.sum()) < 2:
        return {
            "available": False,
            "reason": f"Column '{resolved_date}' contains insufficient valid timestamps for trend analysis.",
            "data": pd.DataFrame(),
        }

    work = pd.DataFrame(
        {
            "period": parsed_dates[valid_mask].dt.to_period(freq).astype(str),
            "sentiment": df.loc[valid_mask, sentiment_col].astype(str).str.strip(),
        }
    )
    ct = pd.crosstab(work["period"], work["sentiment"])
    for c in ("Positive", "Neutral", "Negative"):
        if c not in ct.columns:
            ct[c] = 0
    ct = ct[["Positive", "Neutral", "Negative"]].sort_index().reset_index()
    return {"available": True, "reason": "", "date_column": resolved_date, "data": ct}


def compute_sentiment_analytics(df: pd.DataFrame) -> Dict[str, Any]:
    """Run all sentiment analytics modules and return structured outputs."""
    return {
        "summary": compute_sentiment_summary(df),
        "by_rating": get_sentiment_by_rating(df),
        "by_category": get_sentiment_by_category(df),
        "trends": get_sentiment_trends(df),
    }
