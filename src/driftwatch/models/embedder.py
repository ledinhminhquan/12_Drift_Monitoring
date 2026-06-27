"""Text embedder for semantic / embedding-drift detection.

* ``SentenceTransformerEmbedder`` — wraps a sentence-transformers bi-encoder
  (`BAAI/bge-small-en-v1.5` default, 384-dim; `all-MiniLM-L6-v2` fallback). Used to
  turn a window of texts into vectors for the MMD two-sample test.
* ``HashingEmbedder`` — a dependency-light, deterministic fallback (sklearn
  ``HashingVectorizer`` over word n-grams → L2-normalised dense vector). No torch,
  no download — so the embedding detector + the C2ST + the tests run **offline**.

``load_embedder`` returns the best available (sentence-transformer when its libs +
weights are present, else the hashing embedder). Both expose
``encode(texts) -> np.ndarray[n, dim]`` and ``name`` / ``version`` / ``dim``.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from ..config import EmbedderConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class HashingEmbedder:
    """Deterministic offline embedder: hashed word (1,2)-grams -> dense L2 vector."""

    name = "hashing"
    version = "hash-1.0"

    def __init__(self, dim: int = 256):
        self.dim = int(dim)
        self._vec = None

    def _vectorizer(self):
        if self._vec is None:
            from sklearn.feature_extraction.text import HashingVectorizer
            self._vec = HashingVectorizer(n_features=self.dim, ngram_range=(1, 2),
                                          alternate_sign=False, norm=None,
                                          stop_words="english")
        return self._vec

    def encode(self, texts: Sequence[str], batch_size: int = 0) -> np.ndarray:
        texts = list(texts) if texts else [""]
        try:
            X = self._vectorizer().transform([t or "" for t in texts])
            dense = np.asarray(X.todense(), dtype=np.float64)
        except Exception as exc:  # last-ditch: zeros (keeps shapes valid)
            logger.info("hashing embedder failed (%s); zero vectors", exc)
            dense = np.zeros((len(texts), self.dim), dtype=np.float64)
        return _l2_normalize(dense)


class SentenceTransformerEmbedder:
    name = "sentence-transformer"

    def __init__(self, model, cfg: EmbedderConfig, version: str):
        self._model = model
        self.cfg = cfg
        self.version = version
        try:
            self.dim = int(model.get_sentence_embedding_dimension())
        except Exception:
            self.dim = cfg.dim

    @classmethod
    def load(cls, cfg: EmbedderConfig) -> "SentenceTransformerEmbedder":
        from sentence_transformers import SentenceTransformer  # lazy
        try:
            model = SentenceTransformer(cfg.model)
            version = cfg.model.split("/")[-1]
        except Exception as exc:
            logger.info("primary embedder %s failed (%s); trying fallback %s", cfg.model, exc, cfg.fallback)
            model = SentenceTransformer(cfg.fallback)
            version = cfg.fallback.split("/")[-1]
        return cls(model, cfg, version)

    def encode(self, texts: Sequence[str], batch_size: int = 0) -> np.ndarray:
        texts = list(texts) if texts else [""]
        emb = self._model.encode(
            [t or "" for t in texts], batch_size=batch_size or self.cfg.batch_size,
            convert_to_numpy=True, normalize_embeddings=self.cfg.normalize,
            show_progress_bar=False)
        return np.asarray(emb, dtype=np.float64)


def load_embedder(cfg: Optional[EmbedderConfig] = None, *, prefer: str = "st"):
    """Best available embedder: sentence-transformer when possible, else hashing."""
    cfg = cfg or EmbedderConfig()
    if prefer == "st":
        try:
            import sentence_transformers  # noqa: F401
            return SentenceTransformerEmbedder.load(cfg)
        except Exception as exc:
            logger.info("sentence-transformers unavailable (%s); using hashing embedder.", exc)
    return HashingEmbedder(cfg.hashing_dim)


__all__ = ["HashingEmbedder", "SentenceTransformerEmbedder", "load_embedder"]
