"""TF-IDF + K-Means topic clustering training, evaluation, and model persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import silhouette_score

from config.settings import (
    CLEANED_DATA_PATH,
    KMEANS_MODEL_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TOPIC_METADATA_PATH,
    TOPIC_VECTORIZER_PATH,
)
from src.preprocessing.text_preprocessor import preprocess_reviews

# Generic Flipkart 1-click headline templates & filler modifiers that obscure topical themes.
_TOPIC_TEMPLATE_STOPWORDS = frozenset(
    {
        "good", "very", "nice", "best", "awesome", "super", "great", "amazing",
        "wonderful", "excellent", "fantastic", "fabulous", "brilliant", "terrific",
        "mind", "blowing", "simply", "must", "buy", "highly", "recommended",
        "recommend", "classy", "wow", "perfect", "really", "just", "ok", "okay",
        "product", "products", "item", "purchase", "flipkart", "thanks", "thank",
        "loving", "loved", "love", "like", "liked", "happy", "satisfied",
        "pretty", "choice", "fair", "decent", "moderate", "useless", "worst",
        "pathetic", "rubbish", "horrible", "bad", "poor", "ever", "one", "also",
        "got", "received", "using", "used", "use", "looking", "looks", "look",
    }
)
TOPIC_STOP_WORDS = sorted(set(ENGLISH_STOP_WORDS).union(_TOPIC_TEMPLATE_STOPWORDS) - {"not", "no"})


@lru_cache(maxsize=2)
def load_topic_vectorizer(path_str: str = str(TOPIC_VECTORIZER_PATH)) -> TfidfVectorizer:
    """Load and cache the saved topic TF-IDF vectorizer."""
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Topic vectorizer not found at {path}. Run src.topics.clustering first.")
    return joblib.load(path)


@lru_cache(maxsize=2)
def load_kmeans_model(path_str: str = str(KMEANS_MODEL_PATH)) -> KMeans:
    """Load and cache the saved K-Means clustering model."""
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"K-Means model not found at {path}. Run src.topics.clustering first.")
    return joblib.load(path)


def clear_topic_cache() -> None:
    """Clear cached topic vectorizer and K-Means model."""
    load_topic_vectorizer.cache_clear()
    load_kmeans_model.cache_clear()


def load_topic_metadata(path: Path = TOPIC_METADATA_PATH) -> Optional[Dict[str, Any]]:
    """Load persisted topic metadata JSON if present."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_cluster_counts(
    tfidf_matrix: Any,
    k_range: Sequence[int] = (4, 5, 6, 7, 8),
    sample_size: int = 10000,
    random_state: int = RANDOM_STATE,
) -> List[Dict[str, Any]]:
    """Fit K-Means across candidate cluster counts and compute cosine silhouette & inertia."""
    n_rows = tfidf_matrix.shape[0]
    effective_sample = min(sample_size, n_rows)
    results: List[Dict[str, Any]] = []

    for k in k_range:
        if k < 2 or k >= n_rows:
            continue
        model = KMeans(n_clusters=int(k), n_init=5, max_iter=300, random_state=random_state)
        labels = model.fit_predict(tfidf_matrix)

        # Guard against degenerate single-cluster edge case
        unique_labels = len(set(labels))
        if unique_labels < 2:
            sil = -1.0
        else:
            sil = float(
                silhouette_score(
                    tfidf_matrix,
                    labels,
                    metric="cosine",
                    sample_size=effective_sample,
                    random_state=random_state,
                )
            )

        results.append(
            {
                "k": int(k),
                "silhouette_cosine": round(sil, 4),
                "inertia": round(float(model.inertia_), 2),
                "model": model,
            }
        )

    return results


def predict_topics(
    texts: Iterable[object],
    vectorizer: Optional[TfidfVectorizer] = None,
    kmeans: Optional[KMeans] = None,
    already_cleaned: bool = False,
) -> Tuple[np.ndarray, Any]:
    """Assign K-Means cluster IDs to input review texts without retraining."""
    vec = vectorizer or load_topic_vectorizer()
    km = kmeans or load_kmeans_model()

    if already_cleaned:
        cleaned = ["" if (t is None or (isinstance(t, float) and pd.isna(t))) else str(t) for t in texts]
    else:
        cleaned = list(preprocess_reviews(texts, remove_stopwords=True, preserve_punctuation=False))

    tfidf_matrix = vec.transform(cleaned)
    cluster_ids = km.predict(tfidf_matrix)
    return cluster_ids, tfidf_matrix


def train_topic_model(
    cleaned_csv_path: Path = CLEANED_DATA_PATH,
    vectorizer_path: Path = TOPIC_VECTORIZER_PATH,
    kmeans_path: Path = KMEANS_MODEL_PATH,
    metadata_path: Path = TOPIC_METADATA_PATH,
    k_range: Sequence[int] = (4, 5, 6, 7, 8),
    max_features: int = 8000,
    min_df: int = 10,
    max_df: float = 0.60,
    random_state: int = RANDOM_STATE,
) -> Tuple[TfidfVectorizer, KMeans, Dict[str, Any]]:
    """Train topic-specific TF-IDF + K-Means, select k via silhouette, and save artifacts."""
    if not cleaned_csv_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {cleaned_csv_path}. Run Milestone 2 cleaner first."
        )

    df = pd.read_csv(cleaned_csv_path, low_memory=False)
    if "cleaned_text" not in df.columns:
        raise ValueError("Cleaned dataset must contain 'cleaned_text' column.")

    df = df.dropna(subset=["cleaned_text"]).copy()
    df["cleaned_text"] = df["cleaned_text"].astype(str).str.strip()
    df = df[df["cleaned_text"] != ""].reset_index(drop=True)

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,
        stop_words=TOPIC_STOP_WORDS,
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
    )
    # Cluster on detailed review_summary (falling back to cleaned_text) when available to reduce headline bias.
    topic_source = (
        df["review_summary"].fillna("").astype(str).map(
            lambda x: x.strip()
        )
        if "review_summary" in df.columns
        else df["cleaned_text"]
    )
    cleaned_for_topics = list(preprocess_reviews(topic_source, remove_stopwords=True, preserve_punctuation=False))
    df["topic_input"] = cleaned_for_topics
    df = df[df["topic_input"] != ""].reset_index(drop=True)
    tfidf_matrix = vectorizer.fit_transform(df["topic_input"])

    # Drop rows with zero active TF-IDF terms (e.g., reviews containing only generic template words)
    non_empty_mask = np.asarray(tfidf_matrix.sum(axis=1)).ravel() > 0
    zero_term_count = int((~non_empty_mask).sum())
    if zero_term_count > 0:
        df = df.loc[non_empty_mask].reset_index(drop=True)
        tfidf_matrix = tfidf_matrix[non_empty_mask]

    eval_runs = evaluate_cluster_counts(
        tfidf_matrix,
        k_range=k_range,
        sample_size=10000,
        random_state=random_state,
    )
    if not eval_runs:
        raise RuntimeError("No valid cluster counts could be evaluated.")

    # Select k with highest cosine silhouette score; refit final model with n_init=10 for stability.
    best_run = max(eval_runs, key=lambda r: r["silhouette_cosine"])
    best_k = int(best_run["k"])

    kmeans = KMeans(n_clusters=best_k, n_init=10, max_iter=300, random_state=random_state)
    cluster_ids = kmeans.fit_predict(tfidf_matrix)

    final_sil = float(
        silhouette_score(
            tfidf_matrix,
            cluster_ids,
            metric="cosine",
            sample_size=min(10000, tfidf_matrix.shape[0]),
            random_state=random_state,
        )
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, vectorizer_path, compress=3)
    joblib.dump(kmeans, kmeans_path, compress=3)

    # Import analyzer lazily to build rich topic metadata from actual fitted artifacts.
    from src.topics.topic_analyzer import (
        build_readable_topic_label,
        extract_topic_keywords,
        get_representative_reviews,
        get_topic_sentiment_distribution,
    )

    keywords_map = extract_topic_keywords(vectorizer, kmeans, top_n=8)
    label_map = {
        cid: build_readable_topic_label(cid, kws) for cid, kws in keywords_map.items()
    }

    df["topic_id"] = cluster_ids
    df["topic_label"] = df["topic_id"].map(label_map)

    rep_reviews = get_representative_reviews(
        df=df,
        tfidf_matrix=tfidf_matrix,
        kmeans=kmeans,
        cluster_labels=label_map,
        top_n=3,
    )
    sentiment_dist_df = get_topic_sentiment_distribution(
        df=df,
        cluster_labels=label_map,
    )

    metadata: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": "TF-IDF + K-Means Clustering",
        "total_clustered_reviews": int(len(df)),
        "skipped_generic_only_reviews": zero_term_count,
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "selected_k": best_k,
        "final_silhouette_cosine": round(final_sil, 4),
        "final_inertia": round(float(kmeans.inertia_), 2),
        "k_experiments": [
            {"k": r["k"], "silhouette_cosine": r["silhouette_cosine"], "inertia": r["inertia"]}
            for r in eval_runs
        ],
        "cluster_labels": {str(k): v for k, v in label_map.items()},
        "cluster_keywords": {str(k): v for k, v in keywords_map.items()},
        "topic_summary": sentiment_dist_df.to_dict(orient="records"),
        "representative_reviews": {str(k): v for k, v in rep_reviews.items()},
        "artifacts": {
            "vectorizer": str(vectorizer_path),
            "kmeans_model": str(kmeans_path),
        },
        "note": (
            "K-Means groups lexically similar reviews mathematically via TF-IDF centroids; "
            "topic labels are descriptive keyword summaries rather than semantic comprehension."
        ),
    }

    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    clear_topic_cache()
    return vectorizer, kmeans, metadata


if __name__ == "__main__":
    _, _, meta = train_topic_model()
    print("=== MILESTONE 4 TOPIC MODEL TRAINING COMPLETE ===")
    print("Total clustered reviews:", meta["total_clustered_reviews"])
    print("Vocabulary size:", meta["vocabulary_size"])
    print("K experiments (cosine silhouette & inertia):")
    for exp in meta["k_experiments"]:
        print(" ", exp)
    print(f"\nSelected k={meta['selected_k']} | Silhouette={meta['final_silhouette_cosine']}")
    print("\nDiscovered Topic Clusters:")
    for row in meta["topic_summary"]:
        cid = str(row["topic_id"])
        print(
            f"  [{cid}] {row['topic_label']} -> {row['reviews']} reviews "
            f"(Pos={row['positive']}, Neu={row['neutral']}, Neg={row['negative']}) | "
            f"Keywords: {meta['cluster_keywords'][cid][:6]}"
        )
