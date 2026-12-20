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

_CONTRACTION_MAP = {
    "won't": "will not",
    "wont": "will not",
    "can't": "can not",
    "cant": "can not",
    "cannot": "can not",
    "shan't": "shall not",
    "shant": "shall not",
    "don't": "do not",
    "dont": "do not",
    "doesn't": "does not",
    "doesnt": "does not",
    "didn't": "did not",
    "didnt": "did not",
    "isn't": "is not",
    "isnt": "is not",
    "aren't": "are not",
    "arent": "are not",
    "wasn't": "was not",
    "wasnt": "was not",
    "weren't": "were not",
    "werent": "were not",
    "wouldn't": "would not",
    "wouldnt": "would not",
    "couldn't": "could not",
    "couldnt": "could not",
    "shouldn't": "should not",
    "shouldnt": "should not",
    "haven't": "have not",
    "havent": "have not",
    "hasn't": "has not",
    "hasnt": "has not",
    "hadn't": "had not",
    "hadnt": "had not",
    "mustn't": "must not",
    "mustnt": "must not",
    "'s": "",
    "'re": " are",
    "'ve": " have",
    "'ll": " will",
    "'d": " would",
    "'m": " am",
}

_COMBINED_CONTRACTION_RE = re.compile(
    r"\b(?:won'?t|can'?t|cannot|shan'?t|don'?t|doesn'?t|didn'?t|isn'?t|aren'?t|wasn'?t|"
    r"weren'?t|wouldn'?t|couldn'?t|shouldn'?t|haven'?t|hasn'?t|hadn'?t|mustn'?t)\b"
    r"|(?P<stem>[a-z]+)n't\b"
    r"|'(?:s|re|ve|ll|d|m)\b"
)


def _replace_contraction(match: re.Match) -> str:
    stem = match.group("stem")
    if stem is not None:
        return f"{stem} not"
    return _CONTRACTION_MAP[match.group(0)]


@lru_cache(maxsize=1)
def get_stopwords() -> Set[str]:
    """Load English stopwords via NLTK (with fallback) while preserving negations."""
    base_words: Set[str]
    try:
        from nltk.corpus import stopwords

        try:
            base_words = set(stopwords.words("english"))
        except LookupError:
            base_words = set(_FALLBACK_STOPWORDS)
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
    if not value or value == "nan" or value.lower() == "nan":
        return ""
    if "http" in value or "www." in value or "HTTP" in value or "WWW." in value:
        value = _URL_RE.sub(" ", value)
    if "<" in value:
        value = _HTML_TAG_RE.sub(" ", value)
    if "@" in value:
        value = _EMAIL_RE.sub(" ", value)
    if "??" in value:
        value = _REPEATED_Q_RE.sub(" ", value)
    value = _CONTROL_RE.sub(" ", value)
    return _MULTI_SPACE_RE.sub(" ", value).strip()


def normalize_text(text: object, preserve_punctuation: bool = False) -> str:
    """Lowercase text, expand negation contractions, normalize elongation, and clean symbols."""
    cleaned = remove_noise(text).lower()
    if not cleaned:
        return ""

    if "’" in cleaned:
        cleaned = cleaned.replace("’", "'")
    if "'" in cleaned or "nt" in cleaned or "cannot" in cleaned:
        cleaned = _COMBINED_CONTRACTION_RE.sub(_replace_contraction, cleaned)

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
