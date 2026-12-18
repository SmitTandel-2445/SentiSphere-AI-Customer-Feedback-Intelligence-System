"""Milestone 1: Comprehensive dataset exploration and quality audit."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import AUDIT_REPORT_JSON_PATH, AUDIT_REPORT_MD_PATH, PROCESSED_DATA_DIR
from src.data.loader import load_raw_dataset


def _text_length_stats(series: pd.Series) -> Dict[str, Any]:
    """Compute character and word length distribution metrics for a text series."""
    cleaned = series.dropna().astype(str).str.strip()
    non_empty = cleaned[cleaned != ""]
    if non_empty.empty:
        return {"non_empty_count": 0}
    char_lens = non_empty.str.len()
    word_lens = non_empty.str.split().str.len()
    return {
        "non_empty_count": int(len(non_empty)),
        "char_min": int(char_lens.min()),
        "char_median": float(char_lens.median()),
        "char_mean": round(float(char_lens.mean()), 2),
        "char_p95": float(np.percentile(char_lens, 95)),
        "char_max": int(char_lens.max()),
        "word_min": int(word_lens.min()),
        "word_median": float(word_lens.median()),
        "word_mean": round(float(word_lens.mean()), 2),
        "word_p95": float(np.percentile(word_lens, 95)),
        "word_max": int(word_lens.max()),
    }


def _find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Case-insensitive lookup for an expected column name."""
    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def audit_dataset(df: pd.DataFrame, metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Run all Milestone 1 data-quality checks and return a structured audit dictionary."""
    product_col = _find_column(df, ["product_name", "Product Name", "product"])
    price_col = _find_column(df, ["product_price", "Product Price", "price"])
    rate_col = _find_column(df, ["Rate", "rating", "stars"])
    review_col = _find_column(df, ["Review", "review_title", "title"])
    summary_col = _find_column(df, ["Summary", "review_text", "text", "body"])
    sentiment_col = _find_column(df, ["Sentiment", "sentiment", "label"])
    category_col = _find_column(df, ["product_category", "category", "Category"])

    column_mapping = {
        "product_name": product_col,
        "product_price": price_col,
        "rating": rate_col,
        "review_title": review_col,
        "review_text_or_summary": summary_col,
        "sentiment": sentiment_col,
        "product_category": category_col,
    }

    # 1. Missing values & whitespace-only blanks
    missing_summary: Dict[str, Dict[str, Any]] = {}
    for col in df.columns:
        null_cnt = int(df[col].isna().sum())
        blank_cnt = int((df[col].dropna().astype(str).str.strip() == "").sum())
        missing_summary[str(col)] = {
            "dtype": str(df[col].dtype),
            "null_count": null_cnt,
            "blank_only_count": blank_cnt,
            "total_missing_or_blank": null_cnt + blank_cnt,
            "missing_pct": round(((null_cnt + blank_cnt) / len(df)) * 100, 3),
        }

    # 2. Duplicates
    exact_duplicates = int(df.duplicated().sum())
    content_cols = [c for c in [product_col, review_col, summary_col] if c is not None]
    content_duplicates = int(df.duplicated(subset=content_cols).sum()) if content_cols else 0
    text_only_cols = [c for c in [review_col, summary_col] if c is not None]
    text_only_duplicates = int(df.duplicated(subset=text_only_cols).sum()) if text_only_cols else 0

    # 3. Empty reviews / summaries & encoding noise checks
    both_text_empty = 0
    if review_col and summary_col:
        rev_empty = df[review_col].isna() | (df[review_col].astype(str).str.strip() == "")
        sum_empty = df[summary_col].isna() | (df[summary_col].astype(str).str.strip() == "")
        both_text_empty = int((rev_empty & sum_empty).sum())

    encoding_artifact_products = 0
    if product_col:
        encoding_artifact_products = int(
            df[product_col].dropna().astype(str).str.contains(r"\?\?\?", regex=True).sum()
        )

    # 4. Rating analysis
    rating_info: Dict[str, Any] = {}
    if rate_col:
        rate_str = df[rate_col].astype(str).str.strip()
        rate_num = pd.to_numeric(rate_str, errors="coerce")
        valid_mask = rate_num.isin([1, 2, 3, 4, 5])
        invalid_mask = ~valid_mask & df[rate_col].notna()
        invalid_values = rate_str[invalid_mask].value_counts().head(20).to_dict()
        valid_dist = rate_num[valid_mask].astype(int).value_counts().sort_index().to_dict()
        rating_info = {
            "valid_rating_counts": {str(k): int(v) for k, v in valid_dist.items()},
            "invalid_or_non_standard_count": int(invalid_mask.sum()),
            "invalid_value_examples": {str(k): int(v) for k, v in invalid_values.items()},
            "null_rating_count": int(df[rate_col].isna().sum()),
        }

    # 5. Price analysis
    price_info: Dict[str, Any] = {}
    if price_col:
        price_str = df[price_col].astype(str).str.strip()
        price_num = pd.to_numeric(price_str, errors="coerce")
        invalid_price = price_num.isna() & df[price_col].notna()
        price_info = {
            "numeric_count": int(price_num.notna().sum()),
            "non_numeric_count": int(invalid_price.sum()),
            "non_numeric_examples": {
                str(k): int(v) for k, v in price_str[invalid_price].value_counts().head(10).to_dict().items()
            },
        }

    # 6. Sentiment analysis
    sentiment_info: Dict[str, Any] = {}
    if sentiment_col:
        raw_counts = df[sentiment_col].fillna("<MISSING>").astype(str).value_counts().to_dict()
        norm_sent = df[sentiment_col].dropna().astype(str).str.strip().str.lower()
        norm_counts = norm_sent.value_counts().to_dict()
        sentiment_info = {
            "raw_value_counts": {str(k): int(v) for k, v in raw_counts.items()},
            "normalized_counts": {str(k): int(v) for k, v in norm_counts.items()},
        }

    # 7. Product & category coverage
    product_info: Dict[str, Any] = {
        "has_explicit_category_column": category_col is not None,
        "unique_product_names": int(df[product_col].nunique(dropna=True)) if product_col else 0,
        "top_10_products": (
            {str(k): int(v) for k, v in df[product_col].value_counts().head(10).to_dict().items()}
            if product_col
            else {}
        ),
    }

    # 8. Text length stats
    length_stats = {
        "review_title": _text_length_stats(df[review_col]) if review_col else {},
        "summary_body": _text_length_stats(df[summary_col]) if summary_col else {},
    }

    # 9. Rating vs Sentiment cross-tabulation & mismatch investigation
    mismatch_info: Dict[str, Any] = {}
    if rate_col and sentiment_col:
        rate_num = pd.to_numeric(df[rate_col].astype(str).str.strip(), errors="coerce")
        sent_norm = df[sentiment_col].astype(str).str.strip().str.lower()
        valid_rs = rate_num.isin([1, 2, 3, 4, 5]) & sent_norm.isin(["positive", "negative", "neutral"])
        sub = pd.DataFrame({"rate": rate_num[valid_rs].astype(int), "sentiment": sent_norm[valid_rs]})
        crosstab = pd.crosstab(sub["rate"], sub["sentiment"])
        crosstab_dict = {str(r): {str(c): int(crosstab.loc[r, c]) for c in crosstab.columns} for r in crosstab.index}

        low_rate_pos_mask = valid_rs & rate_num.isin([1, 2]) & (sent_norm == "positive")
        high_rate_neg_mask = valid_rs & rate_num.isin([4, 5]) & (sent_norm == "negative")
        mid_rate_all = valid_rs & (rate_num == 3)

        def _sample_rows(mask: pd.Series, n: int = 8) -> List[Dict[str, Any]]:
            cols = [c for c in [rate_col, review_col, summary_col, sentiment_col] if c is not None]
            sample = df.loc[mask, cols]
            if len(sample) > n:
                sample = sample.sample(n=n, random_state=42)
            return sample.fillna("").to_dict(orient="records")

        mismatch_info = {
            "valid_rate_and_sentiment_rows": int(valid_rs.sum()),
            "crosstab_rate_by_sentiment": crosstab_dict,
            "low_rating_1_2_labeled_positive": int(low_rate_pos_mask.sum()),
            "high_rating_4_5_labeled_negative": int(high_rate_neg_mask.sum()),
            "rating_3_total": int(mid_rate_all.sum()),
            "low_rating_positive_samples": _sample_rows(low_rate_pos_mask, 6),
            "high_rating_negative_samples": _sample_rows(high_rate_neg_mask, 6),
        }

    # 10. Random review samples across the dataset
    sample_cols = [c for c in [product_col, rate_col, review_col, summary_col, sentiment_col] if c is not None]
    random_samples = (
        df[sample_cols].sample(n=min(10, len(df)), random_state=42).fillna("").to_dict(orient="records")
    )

    # 11. Identified data quality issues & cleaning recommendations
    issues: List[str] = []
    if exact_duplicates > 0:
        issues.append(f"Found {exact_duplicates:,} exact duplicate rows across all 6 columns.")
    if content_duplicates > exact_duplicates:
        issues.append(
            f"Found {content_duplicates:,} duplicate (product_name, Review, Summary) records."
        )
    if summary_col and missing_summary[summary_col]["total_missing_or_blank"] > 0:
        issues.append(
            f"'{summary_col}' has {missing_summary[summary_col]['total_missing_or_blank']:,} missing/blank values."
        )
    if review_col and missing_summary[review_col]["total_missing_or_blank"] > 0:
        issues.append(
            f"'{review_col}' has {missing_summary[review_col]['total_missing_or_blank']:,} missing/blank values."
        )
    if rating_info.get("invalid_or_non_standard_count", 0) > 0:
        issues.append(
            f"'{rate_col}' contains {rating_info['invalid_or_non_standard_count']:,} non-1..5 / corrupted entries "
            f"(examples: {list(rating_info['invalid_value_examples'].keys())[:5]})."
        )
    if price_info.get("non_numeric_count", 0) > 0:
        issues.append(
            f"'{price_col}' contains {price_info['non_numeric_count']:,} non-numeric entries "
            f"(examples: {list(price_info['non_numeric_examples'].keys())[:5]})."
        )
    if not category_col:
        issues.append(
            "No explicit 'product_category' column exists; only 'product_name' is present "
            f"({product_info['unique_product_names']} unique products). Category analytics should derive or group cleanly from product_name or optional uploaded categories."
        )
    if encoding_artifact_products > 0:
        issues.append(
            f"{encoding_artifact_products:,} rows contain '???' replacement characters inside 'product_name'."
        )
    if mismatch_info:
        issues.append(
            f"Rating-vs-sentiment contradictions exist: {mismatch_info['low_rating_1_2_labeled_positive']:,} "
            f"low-rating (1-2) rows labeled 'positive' and {mismatch_info['high_rating_4_5_labeled_negative']:,} "
            f"high-rating (4-5) rows labeled 'negative' — consistent with automated VADER scoring on Summary/Review."
        )

    recommendations = [
        "Preserve the raw CSV untouched; write all cleaned outputs to data/processed/cleaned_reviews.csv.",
        "Normalize internal column names (product_name, product_price, rating, review_title, review_text, sentiment).",
        "Remove rows with corrupted/shifted header-like Rate or Sentiment values, and coerce valid ratings (1-5) and prices cleanly.",
        "Combine or fall back cleanly between 'Summary' (primary detailed text) and 'Review' (short headline) when Summary is missing; drop only records where both are empty.",
        "Deduplicate exact and near-identical (product_name, Review, Summary) records rather than dropping all identical short phrases like 'good' across different products — or document the exact deduplication key transparently.",
        "Normalize Sentiment labels to Positive / Negative / Neutral; investigate rating-vs-sentiment mismatches without blindly discarding valid nuanced reviews (e.g., '3-star good quality but decent air').",
        "Preserve negation tokens ('not', 'no', 'never', 'don't') during NLP preprocessing for Milestone 2/3.",
    ]

    return {
        "metadata": metadata,
        "column_mapping": column_mapping,
        "missing_values": missing_summary,
        "duplicates": {
            "exact_full_row_duplicates": exact_duplicates,
            "content_duplicates_product_review_summary": content_duplicates,
            "text_only_duplicates_review_summary": text_only_duplicates,
            "both_review_and_summary_empty": both_text_empty,
            "product_name_question_mark_artifacts": encoding_artifact_products,
        },
        "rating_distribution": rating_info,
        "price_audit": price_info,
        "sentiment_distribution": sentiment_info,
        "product_coverage": product_info,
        "text_length_stats": length_stats,
        "rating_vs_sentiment": mismatch_info,
        "random_samples": random_samples,
        "identified_issues": issues,
        "recommended_cleaning_strategy": recommendations,
    }


def format_audit_markdown(report: Dict[str, Any]) -> str:
    """Format the dataset audit report dictionary as readable Markdown."""
    meta = report["metadata"]
    dups = report["duplicates"]
    lines = [
        "# Dataset Quality Audit Report",
        "",
        "## 1. Dataset Overview",
        f"- **Source File:** `{meta['file_path']}`",
        f"- **File Size:** {meta['file_size_mb']} MB ({meta['file_size_bytes']:,} bytes)",
        f"- **Detected Encoding:** `{meta['encoding']}`",
        f"- **Total Records:** {meta['rows']:,}",
        f"- **Total Columns:** {meta['columns']}",
        "",
        "## 2. Column Mapping & Missing Values",
        "| Column | Dtype | Nulls | Blank-Only | Total Missing/Blank | Missing % |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for col, info in report["missing_values"].items():
        lines.append(
            f"| `{col}` | `{info['dtype']}` | {info['null_count']:,} | {info['blank_only_count']:,} | "
            f"{info['total_missing_or_blank']:,} | {info['missing_pct']}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Duplicates & Empty Text Records",
            f"- **Exact full-row duplicates:** {dups['exact_full_row_duplicates']:,}",
            f"- **Content duplicates `(product_name, Review, Summary)`:** {dups['content_duplicates_product_review_summary']:,}",
            f"- **Text-only duplicates `(Review, Summary)`:** {dups['text_only_duplicates_review_summary']:,}",
            f"- **Both Review and Summary empty:** {dups['both_review_and_summary_empty']:,}",
            f"- **Products containing `???` artifacts:** {dups['product_name_question_mark_artifacts']:,}",
            "",
            "## 4. Rating Distribution",
        ]
    )
    for k, v in report["rating_distribution"].get("valid_rating_counts", {}).items():
        lines.append(f"- **Rating {k}:** {v:,}")
    lines.append(
        f"- **Invalid/Non-standard Rating Rows:** {report['rating_distribution'].get('invalid_or_non_standard_count', 0):,} "
        f"`{report['rating_distribution'].get('invalid_value_examples', {})}`"
    )

    lines.extend(["", "## 5. Sentiment Distribution"])
    for k, v in report["sentiment_distribution"].get("raw_value_counts", {}).items():
        lines.append(f"- **`{k}`:** {v:,}")

    lines.extend(["", "## 6. Rating vs. Sentiment Cross-Tabulation"])
    rvs = report["rating_vs_sentiment"]
    if rvs:
        lines.append("| Rate | Negative | Neutral | Positive |")
        lines.append("|---:|---:|---:|---:|")
        for r, counts in rvs["crosstab_rate_by_sentiment"].items():
            lines.append(
                f"| {r} | {counts.get('negative', 0):,} | {counts.get('neutral', 0):,} | {counts.get('positive', 0):,} |"
            )
        lines.append("")
        lines.append(
            f"- **Low ratings (1-2) labeled Positive:** {rvs['low_rating_1_2_labeled_positive']:,}"
        )
        lines.append(
            f"- **High ratings (4-5) labeled Negative:** {rvs['high_rating_4_5_labeled_negative']:,}"
        )

    lines.extend(["", "## 7. Identified Data Quality Issues"])
    for issue in report["identified_issues"]:
        lines.append(f"- {issue}")

    lines.extend(["", "## 8. Recommended Cleaning Strategy"])
    for rec in report["recommended_cleaning_strategy"]:
        lines.append(f"- {rec}")

    return "\n".join(lines) + "\n"


def run_audit(
    save_json_path: Path = AUDIT_REPORT_JSON_PATH,
    save_md_path: Path = AUDIT_REPORT_MD_PATH,
) -> Dict[str, Any]:
    """Load the raw dataset, execute the audit, and persist JSON + Markdown reports."""
    df, metadata = load_raw_dataset()
    report = audit_dataset(df, metadata)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    save_json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    save_md_path.write_text(format_audit_markdown(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run_audit()
    print("=== MILESTONE 1 AUDIT COMPLETE ===")
    print("Rows:", result["metadata"]["rows"], "| Cols:", result["metadata"]["columns"])
    print("Columns:", list(result["missing_values"].keys()))
    print("Unique products:", result["product_coverage"]["unique_product_names"])
    print("Rating dist:", result["rating_distribution"]["valid_rating_counts"])
    print("Invalid ratings:", result["rating_distribution"]["invalid_or_non_standard_count"], result["rating_distribution"]["invalid_value_examples"])
    print("Sentiment dist:", result["sentiment_distribution"]["raw_value_counts"])
    print("Exact duplicates:", result["duplicates"]["exact_full_row_duplicates"])
    print("Content duplicates:", result["duplicates"]["content_duplicates_product_review_summary"])
    print("Rating vs Sentiment:", result["rating_vs_sentiment"]["crosstab_rate_by_sentiment"])
    print("Low rate (1-2) labeled positive:", result["rating_vs_sentiment"]["low_rating_1_2_labeled_positive"])
    print("High rate (4-5) labeled negative:", result["rating_vs_sentiment"]["high_rating_4_5_labeled_negative"])
    print("Text length stats:", result["text_length_stats"])
    print("\nSaved reports to:", AUDIT_REPORT_JSON_PATH, "and", AUDIT_REPORT_MD_PATH)
