"""Train the TF-IDF + LogReg reference-model baseline (sklearn, no GPU).

The dependency-light monitored model: the floor the transformer must beat and the
offline fallback that lets the whole drift pipeline run with no torch. Saves to
``ReferenceModelConfig.baseline_path``.
"""

from __future__ import annotations

import json
from typing import Dict, Optional

from ..config import AppConfig
from ..logging_utils import get_logger
from ..data.dataset import load_items, load_eval_pool, seed_split
from ..models.reference_model import TfidfLogRegClassifier
from . import metrics as M

logger = get_logger(__name__)


def train_baseline(cfg: AppConfig, limit: Optional[int] = None, save: bool = True) -> Dict:
    train_items = load_items(cfg, split="train", limit=limit or cfg.data.max_train_samples)
    eval_items = load_eval_pool(cfg)
    if len(train_items) <= 2:
        train_items, eval_items = seed_split(cfg.data.seed)

    clf = TfidfLogRegClassifier(cfg.reference).fit(
        [it.text for it in train_items], [int(it.label) for it in train_items])

    y_true = [int(it.label) for it in eval_items]
    y_pred = [clf.predict(it.text)[0] for it in eval_items]
    m = M.classification_metrics(y_true, y_pred, cfg.data.num_labels)

    if save:
        clf.save(cfg.reference.baseline_path)
        logger.info("baseline saved -> %s (macro_f1=%s)", cfg.reference.baseline_path, m["macro_f1"])
    return {"model": "tfidf-logreg", "n_train": len(train_items), "n_eval": len(eval_items),
            "metrics": m, "path": str(cfg.reference.baseline_path)}


__all__ = ["train_baseline"]
