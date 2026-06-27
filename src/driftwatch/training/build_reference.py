"""Build + cache the reference-window baseline artifact (the monitor's "normal").

Runs once after the best checkpoint is selected (and offline from the seed). Loads
the reference model + embedder, samples the reference pool, and computes the
:class:`ReferenceWindow` (predicted-label distribution, confidences, vocabulary,
per-feature columns, reference macro-F1), saving it to
``reference_dir()/reference_window.json`` — the single object the API loads at
startup and the continual-learning loop rebuilds on promotion.
"""

from __future__ import annotations

from typing import Dict, Optional

from ..config import AppConfig, ensure_dirs
from ..logging_utils import get_logger
from ..data.dataset import load_reference_pool
from ..drift.windows import build_reference_window

logger = get_logger(__name__)


def build_reference(cfg: AppConfig, limit: Optional[int] = None, save: bool = True,
                    load_model: bool = True) -> Dict:
    ensure_dirs()
    pool = load_reference_pool(cfg, limit=limit or cfg.drift.reference_size)
    texts = [it.text for it in pool]
    labels = [int(it.label) for it in pool]

    from ..models.reference_model import load_reference_model
    from ..models.embedder import load_embedder
    model = load_reference_model(cfg.reference, prefer="transformer" if load_model else "tfidf")
    embedder = load_embedder(cfg.embedder, prefer="st" if load_model else "hash")

    ref = build_reference_window(cfg, texts, labels, model=model, embedder=embedder)
    path = None
    if save:
        path = str(ref.save())
    return {"n_reference": len(ref.texts), "model_version": ref.model_version,
            "embedder": ref.embedder_name, "reference_macro_f1": ref.macro_f1,
            "num_labels": ref.num_labels, "path": path}


__all__ = ["build_reference"]
