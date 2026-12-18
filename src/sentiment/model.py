"""Scikit-learn pipeline definition for three-class sentiment classification."""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config.settings import RANDOM_STATE
from src.preprocessing.text_preprocessor import preprocess_reviews


class TextPreprocessorTransformer(BaseEstimator, TransformerMixin):
    """Picklable scikit-learn transformer wrapping the project's NLP preprocessor."""

    def __init__(
        self,
        remove_stopwords: bool = True,
        preserve_punctuation: bool = False,
    ) -> None:
        self.remove_stopwords = remove_stopwords
        self.preserve_punctuation = preserve_punctuation

    def fit(self, X: Iterable[object], y: Optional[object] = None) -> "TextPreprocessorTransformer":
        return self

    def transform(self, X: Iterable[object]) -> List[str]:
        result = preprocess_reviews(
            X,
            remove_stopwords=self.remove_stopwords,
            preserve_punctuation=self.preserve_punctuation,
        )
        return list(result)


def build_sentiment_pipeline(
    max_features: int = 35000,
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 3,
    max_df: float = 0.95,
    sublinear_tf: bool = True,
    C: float = 1.5,
    class_weight: Optional[str] = "balanced",
    max_iter: int = 1000,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Create the preprocessing + TF-IDF + Logistic Regression sklearn Pipeline."""
    return Pipeline(
        steps=[
            (
                "preprocessor",
                TextPreprocessorTransformer(remove_stopwords=True, preserve_punctuation=False),
            ),
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_df=max_df,
                    sublinear_tf=sublinear_tf,
                    lowercase=False,  # TextPreprocessorTransformer already normalizes case
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=C,
                    class_weight=class_weight,
                    max_iter=max_iter,
                    solver="lbfgs",
                    random_state=random_state,
                ),
            ),
        ]
    )
