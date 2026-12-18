"""Evaluation metrics and reporting for the sentiment classification model."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config.settings import PROCESSED_DATA_DIR, SENTIMENT_EVAL_REPORT_PATH

DEFAULT_LABEL_ORDER: List[str] = ["Positive", "Neutral", "Negative"]


def evaluate_sentiment_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute comprehensive multi-class sentiment evaluation metrics."""
    label_order = labels or DEFAULT_LABEL_ORDER

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    prec_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_order,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_order)

    per_class_rows: List[Dict[str, Any]] = []
    for lbl in label_order:
        stats = report_dict.get(lbl, {})
        per_class_rows.append(
            {
                "Class": lbl,
                "Precision": round(float(stats.get("precision", 0.0)), 4),
                "Recall": round(float(stats.get("recall", 0.0)), 4),
                "F1-Score": round(float(stats.get("f1-score", 0.0)), 4),
                "Support": int(stats.get("support", 0)),
            }
        )
    for avg_key, avg_name in [("macro avg", "Macro Avg"), ("weighted avg", "Weighted Avg")]:
        stats = report_dict.get(avg_key, {})
        per_class_rows.append(
            {
                "Class": avg_name,
                "Precision": round(float(stats.get("precision", 0.0)), 4),
                "Recall": round(float(stats.get("recall", 0.0)), 4),
                "F1-Score": round(float(stats.get("f1-score", 0.0)), 4),
                "Support": int(stats.get("support", 0)),
            }
        )

    return {
        "metrics": {
            "accuracy": round(acc, 4),
            "precision_macro": round(prec_macro, 4),
            "recall_macro": round(rec_macro, 4),
            "f1_macro": round(f1_macro, 4),
            "precision_weighted": round(prec_weighted, 4),
            "recall_weighted": round(rec_weighted, 4),
            "f1_weighted": round(f1_weighted, 4),
        },
        "confusion_matrix": {
            "labels": label_order,
            "matrix": np.asarray(cm, dtype=int).tolist(),
        },
        "classification_report": per_class_rows,
        "raw_classification_report": report_dict,
    }


def save_evaluation_report(
    eval_results: Dict[str, Any],
    training_metadata: Dict[str, Any],
    output_path: Path = SENTIMENT_EVAL_REPORT_PATH,
) -> Dict[str, Any]:
    """Persist evaluation metrics and training metadata to JSON."""
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        **eval_results,
        "training_metadata": training_metadata,
    }
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_evaluation_report(report_path: Path = SENTIMENT_EVAL_REPORT_PATH) -> Optional[Dict[str, Any]]:
    """Load persisted sentiment evaluation metrics if available."""
    if not report_path.exists():
        return None
    return json.loads(report_path.read_text(encoding="utf-8"))
