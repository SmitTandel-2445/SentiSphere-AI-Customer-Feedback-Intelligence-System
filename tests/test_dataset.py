"""Dataset loading, validation, cleaning, and text preprocessing tests."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.cleaner import clean_dataset
from src.data.loader import load_raw_dataset
from src.data.validator import normalize_sentiment_value, validate_dataset
from src.preprocessing.text_preprocessor import (
    clean_text,
    normalize_text,
    preprocess_reviews,
    remove_noise,
)


def test_valid_csv_loading(tmp_path) -> None:
    csv_path = tmp_path / "reviews.csv"
    df_in = pd.DataFrame(
        {
            "product_name": ["Widget A", "Widget B"],
            "product_price": [499, 799],
            "Rate": [5, 1],
            "Review": ["awesome", "bad"],
            "Summary": ["great build quality", "stopped working"],
            "Sentiment": ["positive", "negative"],
        }
    )
    df_in.to_csv(csv_path, index=False, encoding="utf-8")

    loaded_df, meta = load_raw_dataset(csv_path)
    assert len(loaded_df) == 2
    assert meta["rows"] == 2
    assert meta["columns"] == 6
    assert meta["encoding"] == "utf-8"


def test_missing_column_and_empty_dataset_validation() -> None:
    empty_res = validate_dataset(pd.DataFrame())
    assert not empty_res.is_valid
    assert empty_res.errors

    bad_cols_res = validate_dataset(pd.DataFrame({"price": [100, 200], "id": [1, 2]}))
    assert not bad_cols_res.is_valid
    assert any("No review text column" in err for err in bad_cols_res.errors)

    missing_sent = validate_dataset(pd.DataFrame({"Summary": ["good"]}), require_sentiment=True)
    assert not missing_sent.is_valid


def test_duplicate_detection_and_removal() -> None:
    raw_df = pd.DataFrame(
        {
            "product_name": ["Phone X", "Phone X", "Phone Y"],
            "product_price": [9999, 9999, 4999],
            "Rate": [5, 5, 4],
            "Review": ["great", "great", "good"],
            "Summary": ["fast battery", "fast battery", "nice screen"],
            "Sentiment": ["positive", "positive", "positive"],
        }
    )
    val_res = validate_dataset(raw_df)
    assert val_res.is_valid
    assert val_res.stats["exact_duplicates"] == 1

    cleaned_df, summary = clean_dataset(raw_df, deduplicate=True)
    assert len(cleaned_df) == 2
    assert summary["breakdown_removed"]["duplicate_rows"] == 1


def test_missing_text_invalid_sentiment_and_invalid_ratings() -> None:
    raw_df = pd.DataFrame(
        {
            "product_name": ["P1", "P2", "P3", "P4", "P5"],
            "product_price": ["100", "bad_price", "200", "300", "400"],
            "Rate": ["5", "P2_corrupted", "1", "4", "3"],
            "Review": ["great", "bad", "", "good choice", "ok"],
            "Summary": ["good product", "bad", "", None, "average quality"],
            "Sentiment": ["positive", "positive", "positive", "positive", "unknown_label"],
        }
    )
    val_res = validate_dataset(raw_df, require_sentiment=True, require_rating=True)
    assert val_res.stats["invalid_ratings"] == 1
    assert val_res.stats["invalid_sentiments"] == 1

    cleaned_df, summary = clean_dataset(raw_df)
    # P1 kept; P2 dropped (invalid rating); P3 dropped (empty review); P4 kept via Review fallback; P5 dropped (invalid sentiment)
    assert len(cleaned_df) == 2
    assert summary["breakdown_removed"]["invalid_rating_rows"] == 1
    assert summary["breakdown_removed"]["missing_or_invalid_sentiment_rows"] == 1
    assert summary["breakdown_removed"]["empty_review_rows"] == 1
    assert cleaned_df.iloc[1]["review_text"] == "good choice"


def test_sentiment_normalization_and_negation_preserving_preprocessing() -> None:
    assert normalize_sentiment_value(" positive ") == "Positive"
    assert normalize_sentiment_value("NEG") == "Negative"
    assert normalize_sentiment_value("Neutral") == "Neutral"
    assert normalize_sentiment_value("invalid") is None

    assert remove_noise("Visit https://flipkart.com <b>now</b> ???") == "Visit now"
    normed = normalize_text("I don't like this, can't work at all!")
    assert "not" in normed

    cleaned = clean_text("This is NOT worth it and I will NEVER buy again, no way!")
    assert "not" in cleaned.split()
    assert "never" in cleaned.split()
    assert "no" in cleaned.split()

    punct = clean_text("Awesome!", preserve_punctuation=True)
    assert punct == "awesome !"

    series_out = preprocess_reviews(pd.Series(["Don't buy", "Great battery life!"]))
    assert isinstance(series_out, pd.Series)
    assert "not" in series_out.iloc[0]


def test_clean_dataset_rejects_empty() -> None:
    with pytest.raises(ValueError):
        clean_dataset(pd.DataFrame())
