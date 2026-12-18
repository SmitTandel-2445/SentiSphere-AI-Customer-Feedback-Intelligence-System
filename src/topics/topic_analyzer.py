"""Topic inspection, keyword extraction, representative review matching, and distribution analytics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.topics.clustering import (
    load_kmeans_model,
    load_topic_vectorizer,
    predict_topics,
)


def extract_topic_keywords(
    vectorizer: Optional[TfidfVectorizer] = None,
    kmeans: Optional[KMeans] = None,
    top_n: int = 8,
) -> Dict[int, List[str]]:
    """Extract the highest-weighted TF-IDF terms from each K-Means cluster centroid."""
    vec = vectorizer or load_topic_vectorizer()
    km = kmeans or load_kmeans_model()

    feature_names = vec.get_feature_names_out()
    centers = km.cluster_centers_

    topic_keywords: Dict[int, List[str]] = {}
    for cluster_id in range(km.n_clusters):
        centroid = centers[cluster_id]
        top_indices = np.argsort(centroid)[::-1][:top_n]
        topic_keywords[int(cluster_id)] = [str(feature_names[idx]) for idx in top_indices]

    return topic_keywords


def build_readable_topic_label(cluster_id: int, keywords: List[str]) -> str:
    """Create a transparent, evidence-based label from a cluster's actual top keywords."""
    if not keywords:
        return f"Topic {cluster_id + 1}"

    # Pick up to 3 distinct non-overlapping unigram/bigram keywords for a concise label.
    chosen: List[str] = []
    seen_tokens = set()
    for kw in keywords:
        tokens = set(kw.lower().split())
        if tokens & seen_tokens:
            continue
        chosen.append(kw.title())
        seen_tokens.update(tokens)
        if len(chosen) >= 3:
            break

    if not chosen:
        chosen = [kw.title() for kw in keywords[:2]]
    return f"Topic {cluster_id + 1}: {' / '.join(chosen)}"


def get_representative_reviews(
    df: pd.DataFrame,
    tfidf_matrix: Any,
    kmeans: Optional[KMeans] = None,
    cluster_labels: Optional[Dict[int, str]] = None,
    top_n: int = 3,
    text_col: str = "review_text",
) -> Dict[int, List[Dict[str, Any]]]:
    """Select the most representative reviews per cluster using cosine similarity to centroids."""
    km = kmeans or load_kmeans_model()
    if "topic_id" not in df.columns:
        raise ValueError("DataFrame must include 'topic_id' column.")

    centers = km.cluster_centers_
    reps: Dict[int, List[Dict[str, Any]]] = {}

    for cluster_id in range(km.n_clusters):
        mask = (df["topic_id"] == cluster_id).to_numpy()
        indices = np.where(mask)[0]
        if len(indices) == 0:
            reps[int(cluster_id)] = []
            continue

        cluster_vecs = tfidf_matrix[indices]
        centroid = centers[cluster_id].reshape(1, -1)
        sims = cosine_similarity(cluster_vecs, centroid).ravel()

        best_order = np.argsort(sims)[::-1][:top_n]
        items: List[Dict[str, Any]] = []
        for pos in best_order:
            row_idx = int(indices[pos])
            row = df.iloc[row_idx]
            items.append(
                {
                    "review_text": str(row.get(text_col, "")),
                    "sentiment": str(row.get("sentiment", "")) if "sentiment" in df.columns else "",
                    "rating": int(row["rating"]) if "rating" in df.columns and pd.notna(row["rating"]) else None,
                    "product_name": str(row.get("product_name", "")) if "product_name" in df.columns else "",
                    "similarity": round(float(sims[pos]), 4),
                    "topic_label": (
                        cluster_labels.get(cluster_id, f"Topic {cluster_id + 1}")
                        if cluster_labels
                        else f"Topic {cluster_id + 1}"
                    ),
                }
            )
        reps[int(cluster_id)] = items

    return reps


def get_topic_sentiment_distribution(
    df: pd.DataFrame,
    cluster_labels: Optional[Dict[int, str]] = None,
    sentiment_col: str = "sentiment",
) -> pd.DataFrame:
    """Compute review counts and Positive/Neutral/Negative breakdown per cluster."""
    if "topic_id" not in df.columns:
        raise ValueError("DataFrame must include 'topic_id' column.")

    rows: List[Dict[str, Any]] = []
    for cluster_id, group in df.groupby("topic_id", sort=True):
        cid = int(cluster_id)
        total = int(len(group))
        if sentiment_col in group.columns:
            vc = group[sentiment_col].astype(str).str.strip().value_counts()
            pos = int(vc.get("Positive", 0))
            neu = int(vc.get("Neutral", 0))
            neg = int(vc.get("Negative", 0))
        else:
            pos = neu = neg = 0

        label = (
            cluster_labels.get(cid, f"Topic {cid + 1}")
            if cluster_labels
            else str(group["topic_label"].iloc[0]) if "topic_label" in group.columns else f"Topic {cid + 1}"
        )
        rows.append(
            {
                "topic_id": cid,
                "topic_label": label,
                "reviews": total,
                "share_pct": round((total / len(df)) * 100, 2) if len(df) else 0.0,
                "positive": pos,
                "neutral": neu,
                "negative": neg,
                "positive_pct": round((pos / total) * 100, 1) if total else 0.0,
                "neutral_pct": round((neu / total) * 100, 1) if total else 0.0,
                "negative_pct": round((neg / total) * 100, 1) if total else 0.0,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("reviews", ascending=False).reset_index(drop=True)
    return out


def discover_topics(
    df: pd.DataFrame,
    text_col: str = "review_text",
    sentiment_col: str = "sentiment",
    top_keywords_n: int = 8,
    top_reviews_n: int = 3,
    already_cleaned: bool = False,
) -> Dict[str, Any]:
    """Run saved TF-IDF + K-Means topic assignment and analysis on a DataFrame."""
    if df is None or df.empty:
        return {
            "df": df,
            "topics_summary": pd.DataFrame(),
            "keywords": {},
            "representative_reviews": {},
        }

    vectorizer = load_topic_vectorizer()
    kmeans = load_kmeans_model()

    input_col = "cleaned_text" if (already_cleaned and "cleaned_text" in df.columns) else text_col
    cluster_ids, tfidf_matrix = predict_topics(
        df[input_col],
        vectorizer=vectorizer,
        kmeans=kmeans,
        already_cleaned=(input_col == "cleaned_text"),
    )

    keywords_map = extract_topic_keywords(vectorizer, kmeans, top_n=top_keywords_n)
    label_map = {cid: build_readable_topic_label(cid, kws) for cid, kws in keywords_map.items()}

    out_df = df.copy().reset_index(drop=True)
    out_df["topic_id"] = cluster_ids
    out_df["topic"] = out_df["topic_id"].map(label_map)

    summary_df = get_topic_sentiment_distribution(
        out_df,
        cluster_labels=label_map,
        sentiment_col=sentiment_col,
    )
    rep_reviews = get_representative_reviews(
        df=out_df,
        tfidf_matrix=tfidf_matrix,
        kmeans=kmeans,
        cluster_labels=label_map,
        top_n=top_reviews_n,
        text_col=text_col if text_col in out_df.columns else input_col,
    )

    return {
        "df": out_df,
        "topics_summary": summary_df,
        "keywords": keywords_map,
        "labels": label_map,
        "representative_reviews": rep_reviews,
    }
