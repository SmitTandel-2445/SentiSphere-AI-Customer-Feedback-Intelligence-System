"""Category and product-level feedback analytics (ratings, sentiment, complaints, strengths)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from src.analytics.keyword_extractor import extract_keywords, resolve_category_column


def compute_category_summary(
    df: pd.DataFrame,
    group_col: Optional[str] = None,
    sentiment_col: str = "sentiment",
    rating_col: str = "rating",
    top_n: int = 15,
) -> pd.DataFrame:
    """Summarize review volume, average rating, and sentiment split per category or product."""
    col = group_col or resolve_category_column(df)
    empty_cols = [
        "category", "total_reviews", "avg_rating",
        "positive", "neutral", "negative", "positive_pct", "negative_pct",
    ]
    if col is None or df is None or df.empty:
        return pd.DataFrame(columns=empty_cols)

    work = df.copy()
    work["_cat"] = work[col].fillna("Uncategorized").astype(str).str.strip()
    work["_cat"] = work["_cat"].replace("", "Uncategorized")

    top_cats = work["_cat"].value_counts().head(top_n).index.tolist()
    work = work[work["_cat"].isin(top_cats)]

    rows: List[Dict[str, Any]] = []
    for cat_name, group in work.groupby("_cat"):
        total = int(len(group))
        avg_rating: Optional[float] = None
        if rating_col in group.columns:
            nums = pd.to_numeric(group[rating_col], errors="coerce").dropna()
            if not nums.empty:
                avg_rating = round(float(nums.mean()), 2)

        if sentiment_col in group.columns:
            vc = group[sentiment_col].astype(str).str.strip().str.lower().value_counts()
            pos = int(vc.get("positive", 0))
            neu = int(vc.get("neutral", 0))
            neg = int(vc.get("negative", 0))
        else:
            pos = neu = neg = 0

        rows.append(
            {
                "category": str(cat_name),
                "total_reviews": total,
                "avg_rating": avg_rating,
                "positive": pos,
                "neutral": neu,
                "negative": neg,
                "positive_pct": round((pos / total) * 100, 1) if total else 0.0,
                "negative_pct": round((neg / total) * 100, 1) if total else 0.0,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("total_reviews", ascending=False).reset_index(drop=True)
    return out


def get_category_feedback_highlights(
    df: pd.DataFrame,
    group_col: Optional[str] = None,
    sentiment_col: str = "sentiment",
    text_col: str = "cleaned_text",
    top_n_groups: int = 8,
    top_n_terms: int = 5,
) -> List[Dict[str, Any]]:
    """Extract common positive terms and complaint terms for each top category or product."""
    col = group_col or resolve_category_column(df)
    if col is None or df is None or df.empty or sentiment_col not in df.columns:
        return []

    summary = compute_category_summary(df, group_col=col, top_n=top_n_groups)
    highlights: List[Dict[str, Any]] = []

    work = df.copy()
    work["_cat"] = work[col].fillna("Uncategorized").astype(str).str.strip()
    work["_sent"] = work[sentiment_col].astype(str).str.strip().str.lower()

    for _, row in summary.iterrows():
        cat = row["category"]
        sub = work[work["_cat"] == cat]
        pos_sub = sub[sub["_sent"] == "positive"]
        neg_sub = sub[sub["_sent"] == "negative"]

        pos_kws = extract_keywords(pos_sub, text_col=text_col, top_n=top_n_terms, min_df=2)
        neg_kws = extract_keywords(neg_sub, text_col=text_col, top_n=top_n_terms, min_df=2)

        highlights.append(
            {
                "category": cat,
                "total_reviews": int(row["total_reviews"]),
                "avg_rating": row["avg_rating"],
                "positive_pct": float(row["positive_pct"]),
                "negative_pct": float(row["negative_pct"]),
                "top_positive_terms": pos_kws["keyword"].tolist() if not pos_kws.empty else [],
                "top_complaint_terms": neg_kws["keyword"].tolist() if not neg_kws.empty else [],
            }
        )

    return highlights


def analyze_categories(df: pd.DataFrame, top_n: int = 15) -> Dict[str, Any]:
    """Run complete category/product-level analytics and return structured results."""
    group_col = resolve_category_column(df)
    summary_df = compute_category_summary(df, group_col=group_col, top_n=top_n)
    highlights = get_category_feedback_highlights(df, group_col=group_col, top_n_groups=min(8, top_n))
    return {
        "grouping_column": group_col,
        "is_explicit_category": group_col in ("product_category", "category"),
        "summary": summary_df,
        "highlights": highlights,
    }
