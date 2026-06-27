"""Prefetch + sanity-check the datasets (no large files committed).

Streaming probes confirm the reference + domain-shift datasets are reachable and
report their schema WITHOUT downloading them in full (the AG-News / tweet_eval /
amazon_polarity corpora are large — never materialize them just to check). Degrades
gracefully: the built-in seed always works, so this is a convenience.
"""

from __future__ import annotations

from typing import Any, Dict

from ..config import AppConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)


def _probe(loader) -> Dict[str, Any]:
    try:
        return {"ok": True, **loader()}
    except Exception as exc:  # pragma: no cover - network dependent
        return {"ok": False, "error": str(exc)}


def download_all(cfg: AppConfig) -> Dict[str, Any]:
    out: Dict[str, Any] = {"reference": {}, "domain_shift": {}, "seed": {}}

    def ref_probe():
        from datasets import load_dataset
        dc = cfg.data
        ds = load_dataset(dc.dataset, dc.dataset_config or None, split="train", streaming=True)
        first = next(iter(ds))
        return {"dataset": dc.dataset, "reachable": True, "columns": list(first.keys())}

    def ood_probe():
        from datasets import load_dataset
        dc = cfg.data
        ds = load_dataset(dc.domain_shift_dataset, dc.domain_shift_config or None,
                          split="train", streaming=True)
        first = next(iter(ds))
        return {"dataset": dc.domain_shift_dataset, "config": dc.domain_shift_config,
                "reachable": True, "columns": list(first.keys())}

    out["reference"] = _probe(ref_probe)
    out["domain_shift"] = _probe(ood_probe)

    from . import samples
    out["seed"] = {"ok": True, "reference": len(samples.reference()), "ood": len(samples.ood())}
    logger.info("download_all: reference=%s domain_shift=%s seed=%d ref",
                out["reference"].get("ok"), out["domain_shift"].get("ok"), out["seed"]["reference"])
    return out


__all__ = ["download_all"]
