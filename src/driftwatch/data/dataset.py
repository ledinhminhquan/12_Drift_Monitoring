"""Reference-task dataset loading + the domain-shift (OOD) corpus, with seed fallback.

Loads the topic-classification dataset (`fancyzhx/ag_news` default; text/label, 4
topics) for the monitored reference model, and a stylistically different corpus
(`cardiffnlp/tweet_eval` default) as the **out-of-distribution** pool used to induce
real semantic/covariate drift. Both fall back to the built-in seed
(:mod:`driftwatch.data.samples`) when HF / the network is unavailable, so the whole
pipeline runs offline. ``datasets`` is imported lazily.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from ..config import AppConfig
from ..logging_utils import get_logger
from . import samples

logger = get_logger(__name__)


@dataclass
class TextItem:
    id: str
    text: str
    label: int

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "text": self.text, "label": self.label}


def _as_items(rows, text_col: str, label_col: str, prefix: str, limit: Optional[int]) -> List[TextItem]:
    out: List[TextItem] = []
    for i, r in enumerate(rows):
        if limit and i >= limit:
            break
        text = str(r.get(text_col, "") or "").strip()
        if not text:
            continue
        try:
            label = int(r.get(label_col))
        except Exception:
            continue
        out.append(TextItem(id=f"{prefix}{i:06d}", text=text[:4000], label=label))
    return out


def load_items(cfg: AppConfig, split: str = "train", limit: Optional[int] = None) -> List[TextItem]:
    """Load the reference-task dataset split; fall back to the seed corpus."""
    dc = cfg.data
    if dc.use_hf:
        try:
            from datasets import load_dataset  # lazy
            ds = load_dataset(dc.dataset, dc.dataset_config or None, split=split)
            cap = limit or (dc.max_train_samples if split == "train" else dc.max_eval_samples)
            if cap and len(ds) > cap:
                ds = ds.select(range(cap))
            items = _as_items(ds, dc.text_col, dc.label_col, split, cap)
            if items:
                logger.info("Loaded %d %s items from %s", len(items), split, dc.dataset)
                return items
        except Exception as exc:
            logger.warning("Could not load %s (%s); using seed.", dc.dataset, exc)
    return load_seed_items()


def load_seed_items() -> List[TextItem]:
    return [TextItem(id=r["id"], text=r["text"], label=int(r["label"])) for r in samples.reference()]


def seed_split(seed: int = 42, eval_frac: float = 0.35) -> Tuple[List[TextItem], List[TextItem]]:
    """Deterministic train/eval split of the seed corpus."""
    import random
    items = load_seed_items()
    rng = random.Random(seed)
    rng.shuffle(items)
    n_eval = max(2, int(len(items) * eval_frac))
    return items[n_eval:], items[:n_eval]


def load_reference_pool(cfg: AppConfig, limit: Optional[int] = None) -> List[TextItem]:
    """The pool that defines the reference distribution (train split, or seed)."""
    items = load_items(cfg, split="train", limit=limit or cfg.drift.reference_size)
    if len(items) <= 2:
        items, _ = seed_split(cfg.data.seed)
    return items


def load_eval_pool(cfg: AppConfig, limit: Optional[int] = None) -> List[TextItem]:
    """Held-out pool for drift-window induction.

    On real data this is the test split. **Offline (the seed), it returns the SAME
    full seed corpus the reference window is built from**, so that a "no-drift" control
    window (an i.i.d. resample of the pool) genuinely matches the reference — otherwise
    a tiny train/eval split mismatch makes KS over-fire and inflates the false-alarm rate.
    """
    if cfg.data.use_hf:
        try:
            items = load_items(cfg, split="test", limit=limit or cfg.data.max_eval_samples)
            if len(items) > 2:
                return items
        except Exception:
            pass
    return load_seed_items()


def load_ood_texts(cfg: AppConfig, limit: int = 2000) -> List[str]:
    """Stylistically different corpus (domain shift) for semantic-drift induction."""
    dc = cfg.data
    if dc.use_hf and dc.domain_shift_dataset:
        try:
            from datasets import load_dataset  # lazy
            ds = load_dataset(dc.domain_shift_dataset, dc.domain_shift_config or None, split="train")
            if len(ds) > limit:
                ds = ds.select(range(limit))
            col = "text" if "text" in ds.column_names else ds.column_names[0]
            texts = [str(r.get(col, "") or "").strip() for r in ds]
            texts = [t[:4000] for t in texts if t]
            if texts:
                logger.info("Loaded %d OOD texts from %s", len(texts), dc.domain_shift_dataset)
                return texts
        except Exception as exc:
            logger.warning("Could not load OOD %s (%s); using seed OOD.", dc.domain_shift_dataset, exc)
    return samples.ood_texts()


def items_to_pool(items: List[TextItem]) -> List[Dict[str, Any]]:
    """Convert TextItems to the {text,label} dicts the injectors consume."""
    return [{"text": it.text, "label": int(it.label)} for it in items]


__all__ = ["TextItem", "load_items", "load_seed_items", "seed_split",
           "load_reference_pool", "load_eval_pool", "load_ood_texts", "items_to_pool"]
