"""Basic configuration settings for the AI Customer Feedback Intelligence System."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_NAME = "AI Customer Feedback Intelligence System"
APP_SHORT_NAME = "SentiSphere"
APP_TAGLINE = "Customer Review Analytics, Topic Discovery & Insight Generation"

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_PATH = DATA_DIR / "sample_reviews.csv"
CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "cleaned_reviews.csv"
CLEANED_DATA_GZ_PATH = PROCESSED_DATA_DIR / "cleaned_reviews.csv.gz"
AUDIT_REPORT_JSON_PATH = PROCESSED_DATA_DIR / "dataset_audit_report.json"
AUDIT_REPORT_MD_PATH = PROCESSED_DATA_DIR / "dataset_audit_report.md"

MODELS_DIR = BASE_DIR / "models"
SENTIMENT_PIPELINE_PATH = MODELS_DIR / "sentiment_pipeline.joblib"
TOPIC_VECTORIZER_PATH = MODELS_DIR / "topic_vectorizer.joblib"
KMEANS_MODEL_PATH = MODELS_DIR / "kmeans_model.joblib"
SENTIMENT_EVAL_REPORT_PATH = PROCESSED_DATA_DIR / "sentiment_evaluation_report.json"
TOPIC_METADATA_PATH = PROCESSED_DATA_DIR / "topic_metadata.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2

LOCAL_LLM_MODEL_ID = "google/flan-t5-small"
LLM_MAX_INPUT_TOKENS = 512
LLM_MAX_NEW_TOKENS = 140

ASSETS_DIR = BASE_DIR / "assets"
ICONS_DIR = ASSETS_DIR / "icons"
LOGO_PATH = ASSETS_DIR / "logo" / "feedback_intelligence_logo.svg"
STYLES_PATH = ASSETS_DIR / "styles" / "main.css"
