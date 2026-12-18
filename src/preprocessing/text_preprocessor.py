"""Reusable text preprocessing functions preserving sentiment-bearing negations."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable, List, Set, Union

import pandas as pd

# Fallback English stopwords in case NLTK corpus is unavailable offline.
_FALLBACK_STOPWORDS: Set[str] = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "if", "or", "because", "as", "until", "while", "of", "at",
    "by", "for", "with", "about", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "own", "same",
    "so", "than", "s", "t", "can", "will", "just", "now", "d", "ll", "m",
    "o", "re", "ve", "y",
}

# Negation and contrast words MUST be preserved because they flip sentiment polarity.
PRESERVED_SENTIMENT_WORDS: Set[str] = {
    "no", "not", "nor", "never", "neither", "none", "nothing", "nowhere",
    "hardly", "barely", "scarcely", "without", "lack", "lacking",
    "but", "however", "though", "although", "yet", "against", "too", "very",
    "only", "more", "most", "less", "least",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_REPEATED_Q_RE = re.compile(r"\?{2,}")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_NON_WORD_NO_PUNCT_RE = re.compile(r"[^a-z0-9\s]+")
_NON_WORD_KEEP_PUNCT_RE = re.compile(r"[^a-z0-9!?\s]+")
_PUNCT_SPACE_RE = re.compile(r"([!?])")

_CONTRACTION_PATTERNS = [
    (re.compile(r"\bwon['’]?t\b"), "will not"),
    (re.compile(r"\bcan['’]?t\b"), "can not"),
    (re.compile(r"\bcannot\b"), "can not"),
    (re.compile(r"\bshan['’]?t\b"), "shall not"),
    (re.compile(r"\bdon['’]?t\b"), "do not"),
    (re.compile(r"\bdoesn['’]?t\b"), "does not"),
    (re.compile(r"\bdidn['’]?t\b"), "did not"),
    (re.compile(r"\bisn['’]?t\b"), "is not"),
    (re.compile(r"\baren['’]?t\b"), "are not"),
    (re.compile(r"\bwasn['’]?t\b"), "was not"),
    (re.compile(r"\bweren['’]?t\b"), "were not"),
    (re.compile(r"\bwouldn['’]?t\b"), "would not"),
    (re.compile(r"\bcouldn['’]?t\b"), "could not"),
    (re.compile(r"\bshouldn['’]?t\b"), "should not"),
    (re.compile(r"\bhaven['’]?t\b"), "have not"),
    (re.compile(r"\bhasn['’]?t\b"), "has not"),
    (re.compile(r"\bhadn['’]?t\b"), "had not"),
    (re.compile(r"\bmustn['’]?t\b"), "must not"),
    (re.compile(r"([a-z]+)n['’]t\b"), r"\1 not"),
    (re.compile(r"['’]s\b"), ""),
    (re.compile(r"['’]re\b"), " are"),
    (re.compile(r"['’]ve\b"), " have"),
    (re.compile(r"['’]ll\b"), " will"),
    (re.compile(r"['’]d\b"), " would"),
    (re.compile(r"['’]m\b"), " am"),
]


@lru_cache(maxsize=1)
def get_stopwords() -> Set[str]:
    """Load English stopwords via NLTK (with fallback) while preserving negations."""
    base_words: Set[str]
    try:
        from nltk.corpus import stopwords

        try:
            base_words = set(stopwords.words("english"))
        except LookupError:
            import nltk

            nltk.download("stopwords", quiet=True)
            base_words = set(stopwords.words("english"))
    except Exception:
        base_words = set(_FALLBACK_STOPWORDS)

    # Ensure negation and sentiment-modifier tokens are never stripped.
    negated_variants = {w for w in base_words if w.endswith("n't") or w.endswith("nt")}
    return base_words - PRESERVED_SENTIMENT_WORDS - negated_variants


def remove_noise(text: object) -> str:
    """Remove URLs, HTML tags, emails, control characters, and repeated question-mark noise."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    value = str(text)
    if not value or value.lower() == "nan":
        return ""
    value = _URL_RE.sub(" ", value)
    value = _HTML_TAG_RE.sub(" ", value)
    value = _EMAIL_RE.sub(" ", value)
    value = _REPEATED_Q_RE.sub(" ", value)
    value = _CONTROL_RE.sub(" ", value)
    return _MULTI_SPACE_RE.sub(" ", value).strip()


def normalize_text(text: object, preserve_punctuation: bool = False) -> str:
    """Lowercase text, expand negation contractions, normalize elongation, and clean symbols."""
    cleaned = remove_noise(text).lower()
    if not cleaned:
        return ""

    for pattern, replacement in _CONTRACTION_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)

    # Reduce elongated characters like 'goooood' -> 'good' (max 2 repeats).
    cleaned = _REPEAT_CHAR_RE.sub(r"\1\1", cleaned)

    if preserve_punctuation:
        cleaned = _NON_WORD_KEEP_PUNCT_RE.sub(" ", cleaned)
        cleaned = _PUNCT_SPACE_RE.sub(r" \1 ", cleaned)
    else:
        cleaned = _NON_WORD_NO_PUNCT_RE.sub(" ", cleaned)

    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def clean_text(
    text: object,
    remove_stopwords: bool = True,
    preserve_punctuation: bool = False,
) -> str:
    """Full preprocessing pipeline for a single review string."""
    normalized = normalize_text(text, preserve_punctuation=preserve_punctuation)
    if not normalized:
        return ""
    if not remove_stopwords:
        return normalized

    stops = get_stopwords()
    tokens = [tok for tok in normalized.split() if tok not in stops and (len(tok) > 1 or tok in {"!", "?"})]
    return " ".join(tokens)


def preprocess_reviews(
    texts: Union[pd.Series, Iterable[object]],
    remove_stopwords: bool = True,
    preserve_punctuation: bool = False,
) -> Union[pd.Series, List[str]]:
    """Preprocess an iterable or Series of reviews into cleaned text strings."""
    stops = get_stopwords() if remove_stopwords else set()

    def _fast_clean(val: object) -> str:
        norm = normalize_text(val, preserve_punctuation=preserve_punctuation)
        if not norm:
            return ""
        if not remove_stopwords:
            return norm
        return " ".join(
            tok for tok in norm.split() if tok not in stops and (len(tok) > 1 or tok in {"!", "?"})
        )

    if isinstance(texts, pd.Series):
        return texts.map(_fast_clean)
    return [_fast_clean(item) for item in texts]
