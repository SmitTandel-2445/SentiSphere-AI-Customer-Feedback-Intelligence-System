"""Statistical and TF-IDF keyword extraction across sentiment classes and categories."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.preprocessing.text_preprocessor import preprocess_reviews

# Generic filler words excluded so extracted keywords highlight meaningful product/feedback terms.
_NOISE_TOKENS = {
    "product", "products", "item", "items", "flipkart", "purchase", "buy",
    "one", "also", "get", "got", "use", "used", "using", "really", "just",
    "very", "much", "even", "still", "well", "thing", "things",
}


def _resolve_text_series(df: pd.DataFrame, text_col: str) -> pd.Series:
    """Return cleaned text Series from cleaned_text or preprocessed review_text."""
    if text_col in df.columns:
        raw = df[text_col].fillna("").astype(str).str.strip()
        if text_col == "cleaned_text":
            return raw
        return pd.Series(
            preprocess_reviews(raw, remove_stopwords=True, preserve_punctuation=False),
            index=df.index,
        )
    fallback_col = "review_text" if "review_text" in df.columns else df.columns[0]
    return pd.Series(
        preprocess_reviews(df[fallback_col], remove_stopwords=True, preserve_punctuation=False),
        index=df.index,
    )


def extract_keywords(
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    top_n: int = 15,
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 2,
    exclude_noise: bool = True,
) -> pd.DataFrame:
    """Extract top keywords ranked by document frequency and mean TF-IDF importance."""
    empty_cols = ["keyword", "frequency", "tfidf_score"]
    if df is None or df.empty:
        return pd.DataFrame(columns=empty_cols)

    texts = _resolve_text_series(df, text_col)
    texts = texts[texts != ""]
    if texts.empty:
        return pd.DataFrame(columns=empty_cols)

    effective_min_df = min(min_df, max(1, len(texts) // 10)) if len(texts) < 20 else min_df
    if len(texts) < effective_min_df:
        effective_min_df = 1

    stop_words = sorted(_NOISE_TOKENS) if exclude_noise else None

    try:
        count_vec = CountVectorizer(
            ngram_range=ngram_range,
            min_df=effective_min_df,
            max_features=5000,
            stop_words=stop_words,
            lowercase=False,
            token_pattern=r"(?u)\b[a-z0-9]{2,}\b",
        )
        counts_mat = count_vec.fit_transform(texts)
    except ValueError:
        return pd.DataFrame(columns=empty_cols)

    vocab = count_vec.get_feature_names_out()
    if len(vocab) == 0:
        return pd.DataFrame(columns=empty_cols)

    tfidf_vec = TfidfVectorizer(
        vocabulary=count_vec.vocabulary_,
        ngram_range=ngram_range,
        sublinear_tf=True,
        lowercase=False,
        token_pattern=r"(?u)\b[a-z0-9]{2,}\b",
    )
    tfidf_mat = tfidf_vec.fit_transform(texts)

    doc_freq = np.asarray((counts_mat > 0).sum(axis=0)).ravel()
    mean_tfidf = np.asarray(tfidf_mat.mean(axis=0)).ravel()

    kw_df = pd.DataFrame(
        {
            "keyword": vocab,
            "frequency": doc_freq.astype(int),
            "tfidf_score": np.round(mean_tfidf, 4),
        }
    )

    # Filter standalone conjunctions/negation words while preserving bigrams like 'not good'.
    kw_df = kw_df[~kw_df["keyword"].isin({"not", "but", "however", "though", "although", "yet"})]
    kw_df = kw_df.sort_values(
        by=["frequency", "tfidf_score"],
        ascending=[False, False],
    ).head(top_n).reset_index(drop=True)
    return kw_df


def extract_sentiment_keywords(
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    sentiment_col: str = "sentiment",
    top_n: int = 15,
    min_df: int = 5,
) -> Dict[str, pd.DataFrame]:
    """Extract overall, Positive, Negative, and Neutral keyword DataFrames."""
    if df is None or df.empty:
        empty = pd.DataFrame(columns=["keyword", "frequency", "tfidf_score", "sentiment"])
        return {"overall": empty, "positive": empty, "negative": empty, "neutral": empty}

    overall_df = extract_keywords(df, text_col=text_col, top_n=top_n, min_df=min_df)
    overall_df["sentiment"] = "All"

    results: Dict[str, pd.DataFrame] = {"overall": overall_df}
    if sentiment_col not in df.columns:
        for label in ("positive", "negative", "neutral"):
            results[label] = pd.DataFrame(columns=["keyword", "frequency", "tfidf_score", "sentiment"])
        return results

    sent_series = df[sentiment_col].astype(str).str.strip().str.lower()
    for label, title_label in [("positive", "Positive"), ("negative", "Negative"), ("neutral", "Neutral")]:
        subset = df[sent_series == label]
        sub_min_df = max(2, min(min_df, max(1, len(subset) // 50)))
        sub_kw = extract_keywords(subset, text_col=text_col, top_n=top_n, min_df=sub_min_df)
        sub_kw["sentiment"] = title_label
        results[label] = sub_kw

    return results


def resolve_category_column(df: pd.DataFrame) -> Optional[str]:
    """Return 'product_category' if available, else fall back to 'product_name'."""
    for candidate in ("product_category", "category", "product_name"):
        if candidate in df.columns and df[candidate].dropna().astype(str).str.strip().ne("").any():
            return candidate
    return None


def extract_category_keywords(
    df: pd.DataFrame,
    category_col: Optional[str] = None,
    text_col: str = "cleaned_text",
    sentiment_col: str = "sentiment",
    top_categories: int = 10,
    top_n: int = 10,
) -> Dict[str, pd.DataFrame]:
    """Extract top keywords per category/product for the most reviewed groups."""
    col = category_col or resolve_category_column(df)
    if col is None or df.empty:
        return {}

    top_groups = (
        df[col].dropna().astype(str).str.strip().value_counts().head(top_categories).index.tolist()
    )
    out: Dict[str, pd.DataFrame] = {}
    for group_name in top_groups:
        sub = df[df[col].astype(str).str.strip() == group_name]
        kw_df = extract_keywords(sub, text_col=text_col, top_n=top_n, min_df=2)
        if sentiment_col in sub.columns and not kw_df.empty:
            kw_df["category"] = group_name
        out[group_name] = kw_df
    return out
