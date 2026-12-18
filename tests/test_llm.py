"""Local LLM loading, failure handling, evidence prompts, and grounded inference tests."""

from __future__ import annotations

import pandas as pd

from src.genai.insight_generator import build_evidence_bundle, generate_business_insights
from src.genai.llm_loader import load_local_llm
from src.genai.prompts import (
    build_complaints_prompt,
    build_executive_summary_prompt,
    build_recommendations_prompt,
)


def test_missing_local_llm_graceful_fallback() -> None:
    tok, model, status = load_local_llm(model_id="nonexistent/invalid-model-xyz", allow_download=False)
    assert tok is None
    assert model is None
    assert status.available is False
    assert status.error is not None


def test_insufficient_evidence_handling() -> None:
    empty_insights = generate_business_insights(pd.DataFrame(), allow_llm_download=False)
    assert empty_insights["has_sufficient_evidence"] is False
    assert "Insufficient" in empty_insights["executive_summary"]


def test_evidence_based_prompts_contain_only_supplied_facts() -> None:
    df = pd.DataFrame(
        {
            "product_name": ["Cooler X", "Cooler X", "Earbuds Y"],
            "review_text": [
                "Excellent cooling and fast delivery.",
                "Motor stopped working after three days, very disappointed.",
                "Crisp sound quality and long battery life.",
            ],
            "cleaned_text": [
                "excellent cooling fast delivery",
                "motor stopped working three days disappointed",
                "crisp sound quality long battery life",
            ],
            "sentiment": ["Positive", "Negative", "Positive"],
            "rating": [5, 1, 5],
        }
    )
    evidence = build_evidence_bundle(df)
    assert evidence["has_sufficient_evidence"] is True

    exec_prompt = build_executive_summary_prompt(evidence)
    comp_prompt = build_complaints_prompt(evidence)
    rec_prompt = build_recommendations_prompt(evidence)

    assert "3" in exec_prompt
    assert "66.7%" in exec_prompt
    assert "only" in exec_prompt.lower()
    assert "stopped working" in comp_prompt or "disappointed" in comp_prompt
    assert "cooler x" in rec_prompt.lower()
    assert "disappointed" in rec_prompt.lower()


def test_cached_flan_t5_inference_if_present() -> None:
    _, _, status = load_local_llm(allow_download=False)
    if not status.available:
        return
    df = pd.DataFrame(
        {
            "product_name": ["Headphones A", "Headphones A"],
            "review_text": [
                "Great noise cancellation and battery backup for travel.",
                "Plastic hinge broke after one week of normal use.",
            ],
            "cleaned_text": [
                "great noise cancellation battery backup travel",
                "plastic hinge broke one week normal use",
            ],
            "sentiment": ["Positive", "Negative"],
            "rating": [5, 1],
        }
    )
    res = generate_business_insights(df=df, allow_llm_download=False)
    assert res["has_sufficient_evidence"] is True
    assert res["llm_used"] is True
    assert len(res["executive_summary"]) > 15
