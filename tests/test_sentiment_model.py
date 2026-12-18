"""Sentiment model training, saving/loading, leakage prevention, and prediction tests."""

from __future__ import annotations

import pandas as pd

from config.settings import SENTIMENT_PIPELINE_PATH
from src.sentiment.model import build_sentiment_pipeline
from src.sentiment.predict import clear_model_cache, load_sentiment_pipeline, predict_batch, predict_sentiment
from src.sentiment.train import train_sentiment_model


def _make_synthetic_cleaned_df() -> pd.DataFrame:
    pos_texts = [
        "super awesome great product value for money",
        "excellent quality and fast delivery loved it",
        "best purchase ever works great and very reliable",
        "amazing sound quality and good battery life",
        "fantastic build quality highly recommended",
        "very happy with this wonderful product",
        "good quality nice design worth buying",
        "brilliant performance smooth experience",
        "nice product works perfectly well",
        "terrific quality and fast shipping",
    ]
    neg_texts = [
        "worst product ever stopped working not good",
        "very bad quality total waste of money",
        "not working properly defective item returned",
        "poor build quality broken on arrival disappointed",
        "useless product never buy this bad item",
        "terrible experience not worth the price",
        "horrible quality damaged packaging and bad service",
        "cheap plastic broke in two days not recommended",
        "pathetic performance wasted my money",
        "defective piece does not charge at all",
    ]
    neu_texts = [
        "okay product average quality for price",
        "just okay nothing extraordinary works fine",
        "average performance decent but could be better",
        "ok build quality moderate experience",
        "fair product neither good nor bad",
        "acceptable quality delivery took five days",
        "average sound quality okay for daily use",
        "moderate product works as expected",
        "decent item bit pricey for average quality",
        "normal performance fine for basic usage",
    ]
    rows = []
    for text in pos_texts:
        rows.append({"review_text": text, "sentiment": "Positive"})
    for text in neg_texts:
        rows.append({"review_text": text, "sentiment": "Negative"})
    for text in neu_texts:
        rows.append({"review_text": text, "sentiment": "Neutral"})
    return pd.DataFrame(rows)


def test_train_save_load_and_predict(tmp_path) -> None:
    df = _make_synthetic_cleaned_df()
    cleaned_csv = tmp_path / "cleaned_reviews.csv"
    model_path = tmp_path / "sentiment_pipeline.joblib"
    report_path = tmp_path / "eval_report.json"
    df.to_csv(cleaned_csv, index=False)

    clear_model_cache()
    pipeline, report = train_sentiment_model(
        cleaned_csv_path=cleaned_csv,
        model_output_path=model_path,
        report_output_path=report_path,
        test_size=0.2,
        random_state=42,
    )
    assert model_path.exists()
    assert report_path.exists()
    assert report["training_metadata"]["train_records"] == 24
    assert report["training_metadata"]["test_records"] == 6
    assert "f1_macro" in report["metrics"]

    loaded = load_sentiment_pipeline(str(model_path))
    assert hasattr(loaded, "predict")
    assert hasattr(loaded, "predict_proba")

    single = predict_sentiment("Awesome quality and great performance!", model_path=model_path)
    assert single["sentiment"] in {"Positive", "Negative", "Neutral"}
    assert abs(sum(single["probabilities"].values()) - 1.0) < 0.01

    empty_pred = predict_sentiment("", model_path=model_path)
    assert empty_pred["sentiment"] == "Neutral"
    assert empty_pred["confidence"] == 0.0

    batch_df = predict_batch(
        ["Great value for money!", "Not working, worst waste of money"],
        model_path=model_path,
    )
    assert len(batch_df) == 2
    assert list(batch_df.columns) == [
        "predicted_sentiment",
        "confidence",
        "prob_positive",
        "prob_neutral",
        "prob_negative",
    ]
    clear_model_cache()


def test_no_train_test_vocabulary_leakage() -> None:
    # Ensure fitting pipeline on X_train does not learn tokens that exist solely in X_test.
    pipe = build_sentiment_pipeline(min_df=1, max_features=500)
    X_train = pd.Series(["good quality product", "bad broken item", "okay average item"])
    y_train = pd.Series(["Positive", "Negative", "Neutral"])
    X_test = pd.Series(["unseenxyztoken999 bad item"])

    pipe.fit(X_train, y_train)
    vocab = pipe.named_steps["tfidf"].vocabulary_
    assert "unseenxyztoken999" not in vocab
    pred = pipe.predict(X_test)
    assert pred[0] in {"Positive", "Negative", "Neutral"}


def test_production_sentiment_artifact_inference() -> None:
    if not SENTIMENT_PIPELINE_PATH.exists():
        return
    pos = predict_sentiment("Excellent product and super fast delivery!")
    neg = predict_sentiment("Not good at all, total waste of money!")
    assert pos["sentiment"] == "Positive"
    assert neg["sentiment"] == "Negative"
    assert pos["confidence"] > 0.5
    assert neg["confidence"] > 0.5
