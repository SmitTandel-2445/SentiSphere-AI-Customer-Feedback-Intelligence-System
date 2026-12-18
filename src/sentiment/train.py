"""Milestone 3: Train and evaluate the TF-IDF + Logistic Regression sentiment pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from config.settings import (
    CLEANED_DATA_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    SENTIMENT_EVAL_REPORT_PATH,
    SENTIMENT_PIPELINE_PATH,
    TEST_SIZE,
)
from src.preprocessing.text_preprocessor import preprocess_reviews
from src.sentiment.evaluate import evaluate_sentiment_predictions, save_evaluation_report
from src.sentiment.model import build_sentiment_pipeline


def load_training_data(cleaned_csv_path: Path = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load cleaned reviews dataset and validate required training columns."""
    if not cleaned_csv_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {cleaned_csv_path}. Run Milestone 2 cleaner first."
        )
    df = pd.read_csv(cleaned_csv_path, low_memory=False)
    required = {"review_text", "sentiment"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Cleaned dataset is missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["review_text", "sentiment"]).copy()
    df["review_text"] = df["review_text"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip()
    df = df[
        (df["review_text"] != "")
        & (df["sentiment"].isin(["Positive", "Negative", "Neutral"]))
    ].reset_index(drop=True)
    return df


def train_sentiment_model(
    cleaned_csv_path: Path = CLEANED_DATA_PATH,
    model_output_path: Path = SENTIMENT_PIPELINE_PATH,
    report_output_path: Path = SENTIMENT_EVAL_REPORT_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[Any, Dict[str, Any]]:
    """Train, evaluate on unseen stratified split, and persist the sentiment pipeline."""
    df = load_training_data(cleaned_csv_path)

    X = df["review_text"]
    y = df["sentiment"]

    class_dist = {str(k): int(v) for k, v in y.value_counts().to_dict().items()}

    # Stratified 80/20 split BEFORE fitting TF-IDF to strictly prevent data leakage.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Compare unweighted vs class_weight='balanced' via 3-fold CV on training split ONLY
    # to select the imbalance strategy using Macro F1 without touching test data.
    X_train_clean = preprocess_reviews(X_train, remove_stopwords=True, preserve_punctuation=False)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    candidate_configs = [
        {"name": "balanced_C1.5", "class_weight": "balanced", "C": 1.5},
        {"name": "unweighted_C1.5", "class_weight": None, "C": 1.5},
    ]

    cv_comparison: Dict[str, float] = {}
    best_cfg = candidate_configs[0]
    best_cv_score = -1.0

    for cfg in candidate_configs:
        cv_pipe = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=35000,
                        ngram_range=(1, 2),
                        min_df=3,
                        max_df=0.95,
                        sublinear_tf=True,
                        lowercase=False,
                        token_pattern=r"(?u)\b\w+\b",
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=cfg["C"],
                        class_weight=cfg["class_weight"],
                        max_iter=1000,
                        solver="lbfgs",
                        random_state=random_state,
                    ),
                ),
            ]
        )
        scores = cross_val_score(
            cv_pipe,
            X_train_clean,
            y_train,
            cv=cv,
            scoring="f1_macro",
            n_jobs=1,
        )
        mean_macro_f1 = round(float(scores.mean()), 4)
        cv_comparison[cfg["name"]] = mean_macro_f1
        if mean_macro_f1 > best_cv_score:
            best_cv_score = mean_macro_f1
            best_cfg = cfg

    pipeline = build_sentiment_pipeline(
        class_weight=best_cfg["class_weight"],
        C=best_cfg["C"],
        random_state=random_state,
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    eval_results = evaluate_sentiment_predictions(y_test.tolist(), y_pred.tolist())

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_output_path, compress=3)

    tfidf_step = pipeline.named_steps["tfidf"]
    clf_step = pipeline.named_steps["classifier"]

    training_metadata: Dict[str, Any] = {
        "architecture": "TextPreprocessor + TF-IDF Vectorizer + Logistic Regression",
        "dataset_source": str(cleaned_csv_path.name),
        "total_records": int(len(df)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "split_strategy": f"Stratified {int((1 - test_size) * 100)}/{int(test_size * 100)}",
        "random_state": random_state,
        "class_distribution_full": class_dist,
        "class_distribution_train": {str(k): int(v) for k, v in y_train.value_counts().to_dict().items()},
        "class_distribution_test": {str(k): int(v) for k, v in y_test.value_counts().to_dict().items()},
        "cv_macro_f1_train_comparison": cv_comparison,
        "selected_config": best_cfg,
        "vocabulary_size": int(len(tfidf_step.vocabulary_)),
        "hyperparameters": {
            "max_features": tfidf_step.max_features,
            "ngram_range": list(tfidf_step.ngram_range),
            "min_df": tfidf_step.min_df,
            "max_df": tfidf_step.max_df,
            "sublinear_tf": tfidf_step.sublinear_tf,
            "C": clf_step.C,
            "class_weight": clf_step.class_weight,
            "max_iter": clf_step.max_iter,
        },
        "model_artifact": str(model_output_path),
    }

    report_payload = save_evaluation_report(
        eval_results=eval_results,
        training_metadata=training_metadata,
        output_path=report_output_path,
    )
    return pipeline, report_payload


if __name__ == "__main__":
    _, report = train_sentiment_model()
    print("=== MILESTONE 3 SENTIMENT TRAINING COMPLETE ===")
    print("CV Macro F1 comparison (train-only):", report["training_metadata"]["cv_macro_f1_train_comparison"])
    print("Selected config:", report["training_metadata"]["selected_config"])
    print("Vocabulary size:", report["training_metadata"]["vocabulary_size"])
    print("\nTest Set Metrics:")
    print(json.dumps(report["metrics"], indent=2))
    print("\nClassification Report:")
    for row in report["classification_report"]:
        print(row)
    print("\nConfusion Matrix (Positive, Neutral, Negative):")
    print(report["confusion_matrix"])
