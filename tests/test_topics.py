"""Topic clustering, keyword extraction, and representative review extraction tests."""

from __future__ import annotations

import pandas as pd

from config.settings import KMEANS_MODEL_PATH, TOPIC_VECTORIZER_PATH
from src.topics.clustering import (
    clear_topic_cache,
    load_kmeans_model,
    load_topic_vectorizer,
    predict_topics,
    train_topic_model,
)
from src.topics.topic_analyzer import discover_topics, extract_topic_keywords


def test_topic_training_prediction_keywords_and_representatives(tmp_path) -> None:
    rows = []
    for _ in range(12):
        rows.append(
            {
                "product_name": "Speaker A",
                "rating": 5,
                "sentiment": "Positive",
                "review_summary": "crystal clear sound bass speaker bluetooth audio",
                "review_text": "crystal clear sound bass speaker bluetooth audio",
                "cleaned_text": "crystal clear sound bass speaker bluetooth audio",
            }
        )
        rows.append(
            {
                "product_name": "Kettle B",
                "rating": 1,
                "sentiment": "Negative",
                "review_summary": "delivery packaging broken damaged box late shipping",
                "review_text": "delivery packaging broken damaged box late shipping",
                "cleaned_text": "delivery packaging broken damaged box late shipping",
            }
        )
        rows.append(
            {
                "product_name": "Shoes C",
                "rating": 3,
                "sentiment": "Neutral",
                "review_summary": "sizing fit tight narrow comfortable sole shoes",
                "review_text": "sizing fit tight narrow comfortable sole shoes",
                "cleaned_text": "sizing fit tight narrow comfortable sole shoes",
            }
        )
    df = pd.DataFrame(rows)
    cleaned_csv = tmp_path / "cleaned_topics.csv"
    vec_path = tmp_path / "topic_vec.joblib"
    km_path = tmp_path / "kmeans.joblib"
    meta_path = tmp_path / "topic_meta.json"
    df.to_csv(cleaned_csv, index=False)

    clear_topic_cache()
    vec, km, meta = train_topic_model(
        cleaned_csv_path=cleaned_csv,
        vectorizer_path=vec_path,
        kmeans_path=km_path,
        metadata_path=meta_path,
        k_range=(2, 3),
        min_df=2,
        max_df=0.95,
    )
    assert vec_path.exists() and km_path.exists() and meta_path.exists()
    assert meta["selected_k"] in {2, 3}

    loaded_vec = load_topic_vectorizer(str(vec_path))
    loaded_km = load_kmeans_model(str(km_path))
    cids, _ = predict_topics(["bluetooth speaker audio quality"], vectorizer=loaded_vec, kmeans=loaded_km)
    assert len(cids) == 1
    assert 0 <= int(cids[0]) < loaded_km.n_clusters

    kws = extract_topic_keywords(loaded_vec, loaded_km, top_n=5)
    assert len(kws) == loaded_km.n_clusters
    assert all(len(v) > 0 for v in kws.values())
    clear_topic_cache()


def test_production_topic_discovery_inference() -> None:
    if not (TOPIC_VECTORIZER_PATH.exists() and KMEANS_MODEL_PATH.exists()):
        return
    sample_df = pd.DataFrame(
        {
            "review_text": [
                "Great camera quality for beginners and DSLR photography.",
                "Value for money, worth every penny!",
                "Not working properly after two weeks.",
            ],
            "sentiment": ["Positive", "Positive", "Negative"],
            "rating": [5, 5, 1],
        }
    )
    result = discover_topics(sample_df, text_col="review_text", sentiment_col="sentiment")
    assert len(result["df"]) == 3
    assert "topic" in result["df"].columns
    assert not result["topics_summary"].empty
    assert len(result["representative_reviews"]) > 0
