"""Interpretable text features for univariate drift detection.

Each text maps to a fixed vector of cheap, human-readable features — length, token
count, average word length, type–token ratio, uppercase / digit / punctuation /
non-ASCII ratios, stop-word ratio, and (when a reference vocabulary is supplied)
the out-of-vocabulary rate. These power the KS / PSI per-feature detectors and make
drift *attributable* ("the input got shorter and more emoji-heavy"), which is what
makes a monitoring alert actionable.

Pure stdlib + numpy; no tokenizer needed (a regex word-splitter keeps it
dependency-light and deterministic offline).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_WORD = re.compile(r"[A-Za-z']+")
_TOKEN = re.compile(r"\S+")
_PUNCT = set(".,;:!?-—\"'()[]{}/\\|@#$%^&*+=<>~`")

# a small, dependency-free stop-word list (signal, not linguistic completeness)
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for", "with",
    "at", "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "it", "its", "this", "that", "these", "those", "he", "she", "they", "we", "you",
    "i", "me", "my", "our", "their", "his", "her", "not", "no", "so", "if", "then",
    "than", "too", "very", "can", "will", "just", "do", "does", "did", "has", "have",
    "had", "about", "into", "over", "after", "before", "up", "down", "out", "off",
}

# the ordered feature vector — keep this stable (charts / artifacts rely on order)
FEATURE_NAMES: List[str] = [
    "char_length",
    "word_count",
    "avg_word_length",
    "type_token_ratio",
    "uppercase_ratio",
    "digit_ratio",
    "punct_ratio",
    "non_ascii_ratio",
    "stopword_ratio",
    "oov_rate",
]


def build_vocab(texts: Iterable[str], max_size: int = 20000) -> set:
    """Reference vocabulary (lowercased words) for the OOV-rate feature."""
    counter: Counter = Counter()
    for t in texts:
        counter.update(w.lower() for w in _WORD.findall(t or ""))
    return {w for w, _ in counter.most_common(max_size)}


def text_features(text: str, vocab: Optional[set] = None) -> Dict[str, float]:
    """Compute the fixed feature dict for one text. Empty text -> all zeros."""
    t = text or ""
    n_chars = len(t)
    tokens = _TOKEN.findall(t)
    words = _WORD.findall(t)
    lw = [w.lower() for w in words]
    n_words = len(words)
    letters = [c for c in t if c.isalpha()]
    n_letters = len(letters)

    uppercase = sum(1 for c in t if c.isupper())
    digits = sum(1 for c in t if c.isdigit())
    punct = sum(1 for c in t if c in _PUNCT)
    non_ascii = sum(1 for c in t if ord(c) > 127)
    stop = sum(1 for w in lw if w in _STOPWORDS)
    uniq = len(set(lw))

    if vocab:
        oov = sum(1 for w in lw if w not in vocab)
        oov_rate = oov / n_words if n_words else 0.0
    else:
        oov_rate = 0.0

    return {
        "char_length": float(n_chars),
        "word_count": float(n_words),
        "avg_word_length": float(np.mean([len(w) for w in words])) if words else 0.0,
        "type_token_ratio": (uniq / n_words) if n_words else 0.0,
        "uppercase_ratio": (uppercase / n_letters) if n_letters else 0.0,
        "digit_ratio": (digits / n_chars) if n_chars else 0.0,
        "punct_ratio": (punct / n_chars) if n_chars else 0.0,
        "non_ascii_ratio": (non_ascii / n_chars) if n_chars else 0.0,
        "stopword_ratio": (stop / n_words) if n_words else 0.0,
        "oov_rate": float(oov_rate),
    }


def feature_matrix(texts: Sequence[str], vocab: Optional[set] = None
                   ) -> Tuple[np.ndarray, List[str]]:
    """Stack per-text feature dicts into an ``[n, F]`` matrix (column order = FEATURE_NAMES)."""
    rows = [text_features(t, vocab) for t in texts]
    mat = np.array([[r[name] for name in FEATURE_NAMES] for r in rows], dtype=np.float64) \
        if rows else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64)
    return mat, list(FEATURE_NAMES)


def feature_columns(texts: Sequence[str], vocab: Optional[set] = None) -> Dict[str, np.ndarray]:
    """Return each feature as a 1-D array keyed by name (handy for per-feature KS/PSI)."""
    mat, names = feature_matrix(texts, vocab)
    return {name: mat[:, i] for i, name in enumerate(names)}


__all__ = ["FEATURE_NAMES", "build_vocab", "text_features", "feature_matrix", "feature_columns"]
