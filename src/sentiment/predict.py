"""Reusable inference module for single and batch sentiment predictions."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List

import joblib
import numpy as np
import pandas as pd

from config.settings import SENTIMENT_PIPELINE_PATH
from src.preprocessing.text_preprocessor import clean_text


@lru_cache(maxsize=2)
def load_sentiment_pipeline(model_path: str = str(SENTIMENT_PIPELINE_PATH)) -> Any:
    """Load and cache the trained sentiment pipeline without retraining."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained sentiment pipeline not found at {path}. Run src.sentiment.train first."
        )
    return joblib.load(path)


def clear_model_cache() -> None:
    """Clear the cached sentiment pipeline (useful in tests or after retraining)."""
    load_sentiment_pipeline.cache_clear()


def predict_sentiment(
    text: str,
    model_path: Path = SENTIMENT_PIPELINE_PATH,
) -> Dict[str, Any]:
    """Predict sentiment label and class probabilities for a single review string."""
    raw_text = "" if text is None else str(text).strip()
    if not raw_text:
        return {
            "sentiment": "Neutral",
            "confidence": 0.0,
            "probabilities": {"Positive": 0.0, "Neutral": 0.0, "Negative": 0.0},
            "cleaned_text": "",
        }

    pipeline = load_sentiment_pipeline(str(model_path))
    pred = str(pipeline.predict([raw_text])[0])

    probs_dict: Dict[str, float] = {}
    confidence = 0.0
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba([raw_text])[0]
        classes = [str(c) for c in pipeline.classes_]
        probs_dict = {cls: round(float(p), 4) for cls, p in zip(classes, proba)}
        confidence = round(float(np.max(proba)), 4)

    return {
        "sentiment": pred,
        "confidence": confidence,
        "probabilities": probs_dict,
        "cleaned_text": clean_text(raw_text),
    }


def predict_batch(
    texts: Iterable[object],
    model_path: Path = SENTIMENT_PIPELINE_PATH,
    batch_size: int = 10000,
    already_cleaned: bool = False,
) -> pd.DataFrame:
    """Predict sentiments and probabilities for a collection of reviews in a single pass."""
    text_list: List[str] = [
        "" if (t is None or (isinstance(t, float) and pd.isna(t))) else str(t).strip()
        for t in texts
    ]
    if not text_list:
        return pd.DataFrame(
            columns=["predicted_sentiment", "confidence", "prob_positive", "prob_neutral", "prob_negative"]
        )

    pipeline = load_sentiment_pipeline(str(model_path))
    classes = [str(c) for c in getattr(pipeline, "classes_", [])]
    has_proba = hasattr(pipeline, "predict_proba")

    # Skip redundant NLP preprocessing if caller already passes cleaned_text and pipeline exposes steps.
    named_steps = getattr(pipeline, "named_steps", {})
    use_fast_steps = bool(
        already_cleaned and "tfidf" in named_steps and "classifier" in named_steps
    )
    feature_step = (
        named_steps["tfidf"]
        if use_fast_steps
        else (pipeline[:-1] if hasattr(pipeline, "__getitem__") and len(pipeline) > 1 else None)
    )
    clf_step = named_steps["classifier"] if use_fast_steps else (pipeline[-1] if feature_step is not None else pipeline)

    idx_pos = classes.index("Positive") if "Positive" in classes else None
    idx_neu = classes.index("Neutral") if "Neutral" in classes else None
    idx_neg = classes.index("Negative") if "Negative" in classes else None

    preds_all: List[str] = []
    conf_all: List[float] = []
    pos_all: List[float] = []
    neu_all: List[float] = []
    neg_all: List[float] = []

    for start in range(0, len(text_list), batch_size):
        chunk = text_list[start : start + batch_size]
        features = feature_step.transform(chunk) if feature_step is not None else chunk

        if has_proba and hasattr(clf_step, "predict_proba"):
            probs = clf_step.predict_proba(features)
            pred_indices = np.argmax(probs, axis=1)
            preds_all.extend(classes[i] for i in pred_indices)
            conf_all.extend(np.round(np.max(probs, axis=1), 4).tolist())
            pos_all.extend(np.round(probs[:, idx_pos], 4).tolist() if idx_pos is not None else [0.0] * len(chunk))
            neu_all.extend(np.round(probs[:, idx_neu], 4).tolist() if idx_neu is not None else [0.0] * len(chunk))
            neg_all.extend(np.round(probs[:, idx_neg], 4).tolist() if idx_neg is not None else [0.0] * len(chunk))
        else:
            preds = clf_step.predict(features)
            preds_all.extend(str(p) for p in preds)
            zeros = [0.0] * len(chunk)
            conf_all.extend(zeros)
            pos_all.extend(zeros)
            neu_all.extend(zeros)
            neg_all.extend(zeros)

    return pd.DataFrame(
        {
            "predicted_sentiment": preds_all,
            "confidence": conf_all,
            "prob_positive": pos_all,
            "prob_neutral": neu_all,
            "prob_negative": neg_all,
        }
    )
