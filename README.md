# SentiSphere — AI Customer Feedback Intelligence System

An end-to-end customer review analytics platform combining **Data Auditing & Cleaning**, **NLP Preprocessing**, **Machine Learning Sentiment Classification**, **Unsupervised K-Means Topic Discovery**, **Statistical Keyword & Product Analytics**, and **Local Generative AI (`google/flan-t5-small`)** inside a responsive Streamlit dashboard.

**Live Application:** https://sentisphere-ai-customer-feedback-intelligence-system.streamlit.app/

---

## 1. Project Overview

**AI Customer Feedback Intelligence System** helps businesses turn large volumes of unstructured customer reviews into structured, measurable intelligence:

- Identify **Positive**, **Negative**, and **Neutral** customer sentiment with class probabilities.
- Discover recurring review clusters and representative customer feedback via TF-IDF + K-Means.
- Extract high-impact positive and negative keywords overall and per product/category.
- Inspect product-level ratings, sentiment shares, and complaint highlights.
- Synthesize evidence-grounded executive summaries and recommendations locally using `google/flan-t5-small` (CPU-compatible, zero paid APIs).

---

## 2. Features

- **8-Page Interactive Streamlit Dashboard:**
  1. **Overview:** KPI metrics, sentiment donut & breakdown charts, K-Means topic distribution, searchable/filterable reviews explorer, and statistical evidence preview.
  2. **Upload Dataset:** Drag-and-drop `.csv`, `.zip`, or `.gz` upload (`50 MB` / `100,000`-row cap) with automatic schema mapping, optional `25,000`-row Fast Mode sampling, `0%–100%` processing progress bar, validation errors/warnings, safe in-memory cleaning, batch ML sentiment scoring, and K-Means topic assignment.
  3. **Sentiment Analysis:** Live single-review sentiment predictor with class probabilities, dataset polarity breakdown, valid-date-only time trends, product/category breakdown, and review-level prediction table.
  4. **Topic Discovery:** K-Means cluster distribution, cosine silhouette score, top centroid keywords, sentiment split per topic, and closest cosine-similarity representative reviews.
  5. **Keyword Analysis:** Overall, Positive, Negative, and Neutral horizontal keyword frequency charts, keyword search, and product/category feedback highlights.
  6. **Business Insights:** Clearly separates deterministic **Observed Statistical Findings** from on-demand **Local `google/flan-t5-small`** executive summaries, complaint/strength syntheses, recommendations, and topic findings.
  7. **Model Performance:** Real unseen test-set evaluation metrics, confusion matrix heatmap, per-class classification report, and training hyperparameters.
  8. **About Project:** Platform introduction, animated hero SVG (`assets/icons/about.svg`), capabilities, end-to-end pipeline diagram, and purpose.
- **SentiSphere UI Design System & Experience:**
  - **Sticky Header & Collapsible Navigation:** Anchored top bar housing a leftmost slide-in/out **Menu** toggle (`st.navigation` sidebar), the custom **SentiSphere** geometric SVG brand logo (`assets/logo/feedback_intelligence_logo.svg`, also configured as the browser favicon), a one-click Dark/Light theme switcher, and a sidebar **Workspace Status** panel.
  - **Dual-Theme SaaS Palette:** Centralized CSS-variable theme engine (`app/theme.py`, `assets/styles/main.css`) delivering persisted **Dark Mode** (deep `#111315` canvas, `#171A1D` navigation surface, `#1C2024` elevated cards, `#30363B` borders) and high-contrast **Light Mode** (`#EDF1F6` slate canvas, `#FFFFFF` cards, `#CBD5E1` borders) synchronized across all widgets and Plotly charts.
  - **Editorial Typography & Local Iconography:** Hierarchical Google Fonts pairing `Alfa Slab One` (brand display), `Instrument Serif` (page headings and KPI values), and `Inter` (body copy, filters, and data tables), complemented by locally rendered outline Lucide SVG icons (`assets/icons/`).
  - **Motion & Responsive Components:** Smooth slide-from-left page-load transitions across multipage routes (`prefers-reduced-motion` aware), a floating animated hero illustration (`assets/icons/about.svg`) on `Overview` and `About Project`, reusable card/badge/table/empty-state components (`app/components.py`), and responsive layout breakpoints without horizontal overflow.

---

## 3. Architecture

The codebase strictly separates frontend presentation (`app/`), configuration (`config/`), and ML/NLP/GenAI pipelines (`src/`):

- `app/backend_service.py`: Cached Streamlit service bridge connecting `src/` modules to the UI without retraining on reruns.
- `src/data/`: Raw CSV discovery (`loader.py`), schema validation (`validator.py`), upload/PII/rate-limit safeguards (`upload_security.py`), quality auditing (`audit_dataset.py`), and cleaning (`cleaner.py`).
- `src/preprocessing/`: Negation-preserving text normalization & stopword filtering (`text_preprocessor.py`).
- `src/sentiment/`: Picklable sklearn pipeline (`model.py`), leak-free training (`train.py`), evaluation reporting (`evaluate.py`), and cached inference (`predict.py`).
- `src/topics/`: TF-IDF + K-Means training & silhouette selection (`clustering.py`) and cluster analysis (`topic_analyzer.py`).
- `src/analytics/`: Keyword extraction (`keyword_extractor.py`), sentiment analytics (`sentiment_analytics.py`), and product/category analytics (`category_analytics.py`).
- `src/genai/`: Evidence-grounded prompt templates (`prompts.py`), cached CPU loader (`llm_loader.py`), and insight synthesis with statistical fallback (`insight_generator.py`).

---

## 4. Technology Stack

- **Frontend & Visualization:** Streamlit (`st.navigation` / `st.Page`), Plotly, custom CSS (`assets/styles/main.css`), local Lucide SVGs, Google Fonts
- **Data & IO:** Pandas, NumPy, PyArrow
- **Machine Learning & NLP:** Scikit-learn (`TfidfVectorizer`, `LogisticRegression`, `KMeans`, `silhouette_score`), NLTK (`stopwords`), Joblib
- **Local Generative AI:** Hugging Face `transformers`, CPU `torch`, `sentencepiece`, `accelerate` (`google/flan-t5-small`)
- **Testing & Configuration:** Pytest, `pathlib`

---

## 5. Dataset Source & Audit Findings

- **Source:** Kaggle Flipkart Product Customer Reviews dataset located at `data/raw/Dataset-SA.csv/Dataset-SA.csv` (`31.81 MB`, UTF-8, `205,052` rows × `6` columns: `product_name`, `product_price`, `Rate`, `Review`, `Summary`, `Sentiment`).
- **Key Audit Findings:**
  - `34,375` exact full-row duplicates (`37,811` `(product_name, Review, Summary)` duplicates).
  - `24,664` missing `Review` titles (`12.028%`), `11` missing `Summary` entries (`2` rows missing both `Review` and `Summary`), and `3` corrupted shifted rows containing product names inside `Rate` and `product_price`.
  - No explicit `product_category` or `date` column (`958` unique `product_name` values).
  - Strong sentiment imbalance (`positive`: `166,581` / `81.24%`, `negative`: `28,232` / `13.77%`, `neutral`: `10,239` / `4.99%`), with rating-vs-sentiment contradictions (`2,008` 1–2★ rows labeled `positive`; `1,708` 4–5★ rows labeled `negative`) consistent with VADER-style labeling on `Summary`.

---

## 6. Dataset Preprocessing

Implemented in `src/data/cleaner.py` and `src/preprocessing/text_preprocessor.py`:

- Raw CSV is never modified; cleaned output is saved to `data/processed/cleaned_reviews.csv` (and tracked as compressed `data/processed/cleaned_reviews.csv.gz`, `5.72 MB`, for fast Streamlit Cloud deployment).
- **Cleaning Summary:** `205,052` raw records → `168,961` cleaned records (`82.4%` retained; `3` corrupted rating rows, `2` empty review rows, `36,082` duplicate rows, and `4` empty-after-preprocessing rows removed).
- **Cleaned Sentiment Distribution:** `Positive`: `133,291` (`78.89%`), `Negative`: `26,252` (`15.54%`), `Neutral`: `9,418` (`5.57%`).
- **Negation-Preserving NLP Pipeline:** Strips URLs/HTML/noise, expands contractions (`don't` → `do not`, `can't` → `can not`), preserves original `review_text` for display, and generates `cleaned_text` using NLTK English stopwords while explicitly keeping negations and contrast words (`not`, `never`, `no`, `nor`, `neither`, `but`, `however`, `without`, etc.).

---

## 7. Machine Learning Methodology

Implemented in `src/sentiment/`:

- **Pipeline:** `TextPreprocessorTransformer` → `TfidfVectorizer(max_features=35000, ngram_range=(1, 2), min_df=3, max_df=0.95, sublinear_tf=True)` → `LogisticRegression(C=1.5, max_iter=1000)`.
- **Leakage Prevention:** Stratified 80/20 split (`135,168` train / `33,793` test, `random_state=42`) performed **before** fitting TF-IDF.
- **Imbalance Strategy Check:** Train-only 3-fold stratified CV compared `class_weight="balanced"` (Macro F1: `0.7644`) against unweighted `class_weight=None` (Macro F1: `0.7879`); unweighted was selected for higher Macro F1 and better precision on the 5.57% `Neutral` minority class.
- **Saved Artifact:** `models/sentiment_pipeline.joblib` (`1.15 MB`).

---

## 8. Model Evaluation Results

Evaluated on `33,793` unseen stratified test records (`data/processed/sentiment_evaluation_report.json`):

| Metric | Score |
|---|---:|
| **Accuracy** | **93.72%** (`0.9372`) |
| **Macro Precision** | **0.8489** |
| **Macro Recall** | **0.7639** |
| **Macro F1-Score** | **0.7929** |
| **Weighted Precision** | **0.9316** |
| **Weighted Recall** | **0.9372** |
| **Weighted F1-Score** | **0.9320** |

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| **Positive** | 0.9574 | 0.9815 | 0.9693 | 26,659 |
| **Neutral** | 0.7090 | 0.4087 | 0.5185 | 1,884 |
| **Negative** | 0.8804 | 0.9015 | 0.8908 | 5,250 |

---

## 9. Topic Discovery Methodology

Implemented in `src/topics/`:

- Uses a topic-specific `TfidfVectorizer` (`max_features=8000`, `ngram_range=(1, 2)`, `min_df=10`, `max_df=0.60`, filtering Flipkart 1-click headline boilerplate) + `KMeans` on `112,260` substantive reviews.
- Evaluated `k = 4..8` via cosine silhouette score (10,000-review sample): `k=4` (`0.0294`), `k=5` (`0.0363`), `k=6` (`0.0416`), `k=7` (`0.0430`), **`k=8` (`0.0536`, selected)**.
- Saved artifacts: `models/topic_vectorizer.joblib`, `models/kmeans_model.joblib`, and `data/processed/topic_metadata.json`.

---

## 10. Local LLM Integration

Implemented in `src/genai/`:

- Runs **`google/flan-t5-small`** (~77M parameters) locally on CPU via `transformers` + `torch` (`local_files_only=True` cache check first, with automatic download only when missing).
- **Grounded Prompting:** Analytics (`src/analytics/`) compute exact counts, keywords, and representative review snippets first; FLAN-T5 is prompted strictly with compact factual context to prevent hallucinations.
- **Graceful Fallback:** If the local LLM is unavailable or memory-constrained, `insight_generator.py` falls back cleanly to deterministic statistical summaries without blocking any dashboard feature.

---

## 11. Security & Public Demo Safeguards

Implemented in `.streamlit/config.toml`, `src/data/upload_security.py`, and the Streamlit pages:

- **Server & Upload Protections:** `.streamlit/config.toml` sets `maxUploadSize = 50` (MB) and `enableXsrfProtection = true`. [`read_uploaded_table_safely`](src/data/upload_security.py) enforces the `50 MB` upload cap, validates `.zip` entries require a `.csv` member, stream-caps `.zip`/`.gz` decompression at `100 MB` to prevent zip/gzip bombs, and caps parsed rows at `100,000` (`Fast Mode` samples `25,000` rows by default for responsive Cloud execution).
- **XSS, Input & PII Safeguards:** Custom UI cards, badges, and tables escape dynamic content with `html.escape(...)`; search and single-review predictor inputs enforce `max_chars` limits (`120` and `2,000`); and `redact_pii()` masks email addresses and phone-like sequences in uploaded display reviews.
- **Session Isolation & Rate Limiting:** Uploaded datasets stay strictly in per-user `st.session_state` memory without touching disk, and forced regeneration of local `google/flan-t5-small` insights on `Business Insights` is protected by a **15-second** per-session cooldown (`check_rate_limit`).

---

## 12. Installation

1. Activate the existing Python virtual environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

---

## 13. How to Run

### Live Deployment

Open the hosted Streamlit Community Cloud app: https://sentisphere-ai-customer-feedback-intelligence-system.streamlit.app/

### Run the Streamlit Dashboard Locally

```powershell
streamlit run app/dashboard.py
```

### Run Backend Pipelines (Optional Re-run)

```powershell
python -m src.data.audit_dataset
python -m src.data.cleaner
python -m src.sentiment.train
python -m src.topics.clustering
```

### Run Automated Tests (`21 tests`)

```powershell
pytest -v
```

---

## 14. Folder Structure

```text
AI-Customer-Feedback-Intelligence/
├── .streamlit/
│   └── config.toml
├── app/
│   ├── backend_service.py
│   ├── charts.py
│   ├── components.py
│   ├── dashboard.py
│   ├── navigation.py
│   ├── theme.py
│   └── pages/
│       ├── 01_Upload_Dataset.py
│       ├── 02_Sentiment_Analysis.py
│       ├── 03_Topic_Discovery.py
│       ├── 04_Keyword_Analysis.py
│       ├── 05_Business_Insights.py
│       ├── 06_Model_Performance.py
│       └── 07_About_Project.py
├── assets/
│   ├── icons/
│   ├── logo/feedback_intelligence_logo.svg
│   └── styles/main.css
├── config/settings.py
├── data/
│   ├── raw/
│   ├── processed/
│   │   ├── cleaned_reviews.csv.gz
│   │   ├── sentiment_evaluation_report.json
│   │   └── topic_metadata.json
│   └── sample_reviews.csv
├── models/
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   └── 02_model_experimentation.ipynb
├── src/
│   ├── analytics/
│   ├── data/
│   │   ├── audit_dataset.py
│   │   ├── cleaner.py
│   │   ├── loader.py
│   │   ├── upload_security.py
│   │   └── validator.py
│   ├── genai/
│   ├── preprocessing/
│   ├── sentiment/
│   └── topics/
├── tests/
│   ├── test_dataset.py
│   ├── test_llm.py
│   ├── test_security.py
│   ├── test_sentiment_model.py
│   ├── test_topics.py
│   └── test_ui.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 15. Limitations & Future Improvements

- **Neutral Class Recall (`0.4087`):** The `Neutral` class is a `5.57%` minority derived from VADER-style source labels and overlaps lexically with mild `Positive`/`Negative` reviews.
- **No Explicit Category or Timestamp Columns in Raw CSV:** `Dataset-SA.csv` provides `product_name` (`958` products) without `product_category` or `date`, so category analytics group by `product_name` and time-series trends appear only when an uploaded CSV includes valid timestamps.
- **K-Means Silhouette (`0.0536`):** Sparse TF-IDF vectors on short e-commerce reviews produce one large general cluster alongside specialized keyword clusters.
- **Compact Local LLM (`google/flan-t5-small`):** Chosen for CPU RAM compatibility (~11.7 GB system RAM); its concise phrasing works best alongside the UI's explicit statistical evidence cards.
- **Future Work:** Larger quantized local LLMs (e.g., `flan-t5-base` or `Phi-3-mini` when hardware permits), BERTopic/embedding-based topic modeling, and human-annotated neutral review calibration.
