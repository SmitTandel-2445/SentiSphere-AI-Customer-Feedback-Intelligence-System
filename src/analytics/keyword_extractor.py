"""Statistical and TF-IDF keyword extraction across sentiment classes and categories."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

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


def _rank_keywords_from_counts(
    counts_mat,
    vocab: np.ndarray,
    top_n: int,
    min_slice_df: int = 1,
) -> pd.DataFrame:
    """Rank top keywords from an existing sparse count matrix using TfidfTransformer."""
    empty_cols = ["keyword", "frequency", "tfidf_score"]
    if counts_mat.shape[0] == 0 or len(vocab) == 0:
        return pd.DataFrame(columns=empty_cols)

    doc_freq = np.asarray(counts_mat.getnnz(axis=0)).ravel()
    active_mask = doc_freq >= min_slice_df
    if not np.any(active_mask) and np.any(doc_freq > 0):
        active_mask = doc_freq > 0
    if not np.any(active_mask):
        return pd.DataFrame(columns=empty_cols)

    sub_counts = counts_mat[:, active_mask]
    sub_vocab = vocab[active_mask]
    sub_df = doc_freq[active_mask]

    tfidf_mat = TfidfTransformer(sublinear_tf=True).fit_transform(sub_counts)
    mean_tfidf = np.asarray(tfidf_mat.mean(axis=0)).ravel()

    kw_df = pd.DataFrame(
        {
            "keyword": sub_vocab,
            "frequency": sub_df.astype(int),
            "tfidf_score": np.round(mean_tfidf, 4),
        }
    )

    # Filter standalone conjunctions/negation words while preserving bigrams like 'not good'.
    kw_df = kw_df[~kw_df["keyword"].isin({"not", "but", "however", "though", "although", "yet"})]
    return kw_df.sort_values(
        by=["frequency", "tfidf_score"],
        ascending=[False, False],
    ).head(top_n).reset_index(drop=True)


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
    return _rank_keywords_from_counts(counts_mat, vocab, top_n=top_n, min_slice_df=1)


def extract_sentiment_keywords(
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    sentiment_col: str = "sentiment",
    top_n: int = 15,
    min_df: int = 5,
) -> Dict[str, pd.DataFrame]:
    """Extract overall, Positive, Negative, and Neutral keyword DataFrames in a single pass."""
    empty_with_sent = pd.DataFrame(columns=["keyword", "frequency", "tfidf_score", "sentiment"])
    if df is None or df.empty:
        return {
            "overall": empty_with_sent.copy(),
            "positive": empty_with_sent.copy(),
            "negative": empty_with_sent.copy(),
            "neutral": empty_with_sent.copy(),
        }

    texts = _resolve_text_series(df, text_col)
    texts = texts[texts != ""]
    if texts.empty:
        return {
            "overall": empty_with_sent.copy(),
            "positive": empty_with_sent.copy(),
            "negative": empty_with_sent.copy(),
            "neutral": empty_with_sent.copy(),
        }

    effective_min_df = min(min_df, max(1, len(texts) // 10)) if len(texts) < 20 else min_df
    if len(texts) < effective_min_df:
        effective_min_df = 1

    try:
        count_vec = CountVectorizer(
            ngram_range=(1, 2),
            min_df=effective_min_df,
            max_features=5000,
            stop_words=sorted(_NOISE_TOKENS),
            lowercase=False,
            token_pattern=r"(?u)\b[a-z0-9]{2,}\b",
        )
        counts_mat = count_vec.fit_transform(texts)
    except ValueError:
        return {
            "overall": empty_with_sent.copy(),
            "positive": empty_with_sent.copy(),
            "negative": empty_with_sent.copy(),
            "neutral": empty_with_sent.copy(),
        }

    vocab = count_vec.get_feature_names_out()
    overall_df = _rank_keywords_from_counts(counts_mat, vocab, top_n=top_n, min_slice_df=1)
    overall_df["sentiment"] = "All"

    results: Dict[str, pd.DataFrame] = {"overall": overall_df}
    if sentiment_col not in df.columns:
        for label in ("positive", "negative", "neutral"):
            results[label] = empty_with_sent.copy()
        return results

    sent_series = df.loc[texts.index, sentiment_col].astype(str).str.strip().str.lower()
    for label, title_label in [("positive", "Positive"), ("negative", "Negative"), ("neutral", "Neutral")]:
        mask = (sent_series == label).to_numpy()
        n_rows = int(mask.sum())
        if n_rows == 0:
            sub_kw = pd.DataFrame(columns=["keyword", "frequency", "tfidf_score"])
        else:
            sub_min_df = max(2, min(min_df, max(1, n_rows // 50))) if n_rows >= 20 else 1
            sub_kw = _rank_keywords_from_counts(counts_mat[mask], vocab, top_n=top_n, min_slice_df=sub_min_df)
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
