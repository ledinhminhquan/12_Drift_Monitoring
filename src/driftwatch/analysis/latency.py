"""Latency benchmark: end-to-end drift-monitor agent throughput.

Builds a single ``DriftMonitorAgent`` (offline: TF-IDF model + hashing embedder +
numpy detectors) and times ``.run(window)`` over induced windows. Reports
p50/p95/p99/mean of the per-window ``latency_ms``, throughput, how often each decision
(D1..D5) fires, and the status mix — a cheap, reproducible performance profile.
"""

from __future__ import annotations

import json
import time
from typing import Dict, List

import numpy as np

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_stamp

logger = get_logger(__name__)


def _pct(xs: List[float]) -> Dict[str, float]:
    a = np.asarray(xs, dtype=np.float64)
    if a.size == 0:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
    return {"p50": round(float(np.percentile(a, 50)), 2), "p95": round(float(np.percentile(a, 95)), 2),
            "p99": round(float(np.percentile(a, 99)), 2), "mean": round(float(a.mean()), 2)}


def _windows(cfg: AppConfig):
    from ..data.dataset import load_eval_pool, items_to_pool, load_ood_texts, seed_split
    from ..data import drift_inject, samples
    items = load_eval_pool(cfg)
    if len(items) <= 2:
        _, items = seed_split(cfg.data.seed)
    pool = items_to_pool(items)
    ood = (load_ood_texts(cfg) if cfg.data.use_hf else None) or samples.ood_texts()
    wsize = drift_inject.eval_window_size(cfg, len(pool))
    return drift_inject.build_eval_windows(cfg, pool, ood, n_per_type=2, window_size=wsize, seed=cfg.data.seed)


def benchmark(cfg: AppConfig = None, n: int = 20, warmup: int = 2, save: bool = True) -> Dict:
    cfg = cfg or AppConfig()
    device = "cpu"
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        pass

    try:
        from ..agent.drift_agent import DriftMonitorAgent
        agent = DriftMonitorAgent(cfg, load_model=False)
        windows = _windows(cfg)
    except Exception as exc:
        logger.warning("benchmark: could not build agent (%s)", exc)
        out = {"device": device, "n": n, "warmup": warmup, "error": str(exc),
               "latency_ms": _pct([]), "throughput_per_s": 0.0, "decision_presence": {}, "statuses": {}}
        if save:
            _save(out)
        return out

    if not windows:
        windows = [{"texts": ["a sober factual news sentence about the economy"] * 40, "labels": None}]
    total = n + warmup
    workload = (windows * (total // len(windows) + 1))[:total]

    for w in workload[:warmup]:
        try:
            agent.run(w["texts"], w.get("labels"), save=False)
        except Exception:
            pass

    lat: List[float] = []
    decision_counts: Dict[str, int] = {}
    status_counts: Dict[str, int] = {}
    n_ok = 0
    for w in workload[warmup:]:
        t0 = time.perf_counter()
        try:
            job = agent.run(w["texts"], w.get("labels"), save=False)
            wall = (time.perf_counter() - t0) * 1000.0
            ms = job.metrics.get("latency_ms", wall)
            lat.append(float(ms))
            n_ok += 1
            status_counts[job.status.value] = status_counts.get(job.status.value, 0) + 1
            for d in job.decisions:
                decision_counts[d.id] = decision_counts.get(d.id, 0) + 1
        except Exception as exc:
            logger.info("benchmark iteration failed (%s)", exc)

    mean_ms = float(np.mean(lat)) if lat else 0.0
    decision_presence = {d: round(decision_counts[d] / n_ok, 3) for d in sorted(decision_counts)} if n_ok else {}
    out = {
        "device": device, "n": n_ok, "warmup": warmup,
        "model": getattr(agent.battery.model, "name", "?"),
        "embedder": getattr(agent.battery.embedder, "name", "?"),
        "latency_ms": _pct(lat),
        "throughput_per_s": round(1000.0 / max(1e-6, mean_ms), 2) if lat else 0.0,
        "decision_presence": decision_presence, "statuses": status_counts,
    }
    if save:
        _save(out)
    logger.info("benchmark: n=%d p50=%.1fms p95=%.1fms throughput=%.1f/s",
                n_ok, out["latency_ms"]["p50"], out["latency_ms"]["p95"], out["throughput_per_s"])
    return out


def _save(out: Dict) -> None:
    try:
        d = run_dir() / "benchmark"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"benchmark-{utc_stamp()}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        (d / "latest.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.info("benchmark: could not save (%s)", exc)


__all__ = ["benchmark"]
