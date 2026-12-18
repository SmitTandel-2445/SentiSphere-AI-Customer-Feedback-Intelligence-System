"""Page 7: Model Performance — Actual unseen test-set evaluation metrics and confusion matrix."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from app.backend_service import get_cached_eval_report
from app.charts import build_confusion_matrix_heatmap
from app.components import (
    card_container,
    render_chart_card_header,
    render_empty_state,
    render_html_block,
    render_kpi_card,
    render_page_header,
    render_section_header,
    render_styled_table,
)
from app.navigation import render_top_bar

_PLOTLY_CONFIG = {"displayModeBar": False}


def render_page() -> None:
    """Render the Model Performance page from persisted evaluation artifacts."""
    render_top_bar("performance")

    report = get_cached_eval_report()
    badges = [
        ("Actual Test-Set Evaluation" if report else "Evaluation Report Missing", "positive" if report else "negative", "check-circle"),
        ("Stratified 80/20 Split", "accent", "settings"),
    ]

    render_page_header(
        title="Model Performance",
        subtitle="Real unseen test-set evaluation metrics, confusion matrix, classification report, and training configuration.",
        icon_name="chart-no-axes-combined",
        badges=badges,
    )

    if not report:
        render_empty_state(
            "Model Evaluation Report Not Found",
            "Run `python -m src.sentiment.train` to train the sentiment pipeline and generate actual test-set metrics.",
            icon_name="alert-circle",
        )
        return

    metrics = report["metrics"]
    meta = report.get("training_metadata", {})

    render_section_header(
        "Unseen Test-Set Evaluation Metrics",
        subtitle=f"Evaluated on {meta.get('test_records', 0):,} held-out reviews ({meta.get('split_strategy', '80/20')}).",
        icon_name="chart-no-axes-combined",
        badge_text=f"n = {meta.get('test_records', 0):,}",
        badge_tone="positive",
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card(
            "Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%",
            delta_text="Overall test accuracy",
            icon_name="check-circle",
            tone="accent",
        )
    with m2:
        render_kpi_card(
            "Macro F1-Score",
            f"{metrics['f1_macro']:.4f}",
            delta_text=f"Weighted F1: {metrics['f1_weighted']:.4f}",
            icon_name="sparkles",
            tone="positive",
        )
    with m3:
        render_kpi_card(
            "Macro Precision",
            f"{metrics['precision_macro']:.4f}",
            delta_text=f"Weighted: {metrics['precision_weighted']:.4f}",
            icon_name="trending-up",
            tone="accent",
        )
    with m4:
        render_kpi_card(
            "Macro Recall",
            f"{metrics['recall_macro']:.4f}",
            delta_text=f"Weighted: {metrics['recall_weighted']:.4f}",
            icon_name="bar-chart-3",
            tone="neutral",
        )

    c_cm, c_rep = st.columns([1.0, 1.15])
    with c_cm:
        with card_container("perf_cm"):
            render_chart_card_header(
                "Confusion Matrix (Unseen Test Set)",
                "Actual vs. predicted sentiment counts across held-out records.",
            )
            cm = report["confusion_matrix"]
            st.plotly_chart(
                build_confusion_matrix_heatmap(cm["labels"], cm["matrix"]),
                width="stretch",
                theme=None,
                config=_PLOTLY_CONFIG,
            )

    with c_rep:
        render_section_header(
            "Classification Report",
            subtitle="Per-class Precision, Recall, F1-Score, and Support on the test set.",
            icon_name="file-text",
        )
        rep_df = pd.DataFrame(report["classification_report"])
        render_styled_table(rep_df, max_rows=10, badge_columns=("Class",))

    render_section_header(
        "Model & Training Configuration",
        subtitle="Actual hyperparameters, vocabulary size, and train-only cross-validation comparison.",
        icon_name="settings",
    )

    hp = meta.get("hyperparameters", {})
    cv_scores = meta.get("cv_macro_f1_train_comparison", {})
    cv_text = ", ".join(f"{k}: {v}" for k, v in cv_scores.items()) if cv_scores else "N/A"

    model_info = {
        "Architecture": str(meta.get("architecture", "TF-IDF + Logistic Regression")),
        "Vocabulary Size": f"{meta.get('vocabulary_size', 0):,} features",
        "N-Gram Range": str(hp.get("ngram_range", [1, 2])),
        "Regularization (C) / Class Weight": f"C={hp.get('C')} | class_weight={hp.get('class_weight')}",
    }
    training_info = {
        "Source Dataset": str(meta.get("dataset_source", "cleaned_reviews.csv")),
        "Train / Test Split": f"{meta.get('train_records', 0):,} / {meta.get('test_records', 0):,} ({meta.get('split_strategy', '80/20')})",
        "Train-Only 3-Fold CV Macro F1": cv_text,
        "Random State": str(meta.get("random_state", 42)),
    }

    info_l, info_r = st.columns(2)
    with info_l:
        rows_html = "".join(
            f"""
            <div style="display:flex;justify-content:space-between;gap:1rem;padding:0.55rem 0;border-bottom:1px solid var(--border);font-size:0.85rem;">
                <span style="color:var(--text-secondary);">{html.escape(k)}</span>
                <strong style="color:var(--text-primary);text-align:right;">{html.escape(v)}</strong>
            </div>
            """
            for k, v in model_info.items()
        )
        render_html_block(
            f"""
            <div class="fi-card">
                <h4 style="margin:0 0 0.6rem 0;color:var(--text-primary);font-size:0.98rem;">Model Information</h4>
                {rows_html}
            </div>
            """
        )

    with info_r:
        rows_html = "".join(
            f"""
            <div style="display:flex;justify-content:space-between;gap:1rem;padding:0.55rem 0;border-bottom:1px solid var(--border);font-size:0.85rem;">
                <span style="color:var(--text-secondary);">{html.escape(k)}</span>
                <strong style="color:var(--text-primary);text-align:right;">{html.escape(v)}</strong>
            </div>
            """
            for k, v in training_info.items()
        )
        render_html_block(
            f"""
            <div class="fi-card">
                <h4 style="margin:0 0 0.6rem 0;color:var(--text-primary);font-size:0.98rem;">Training Information</h4>
                {rows_html}
            </div>
            """
        )


render_page()
