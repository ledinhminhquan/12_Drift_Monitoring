"""One-button autopilot: data -> train -> build-reference -> evaluate -> analysis ->
report + slides + grade + bundle.

Runs the whole pipeline behind a single call. Each stage is isolated in its own
try/except and never aborts the run: it records a per-stage ok/error/skipped status
with wall-clock seconds, then keeps going. A submission bundle is written to
``artifacts/submission/submission-<stamp>/`` (manifest + report.pdf + slides.pptx) and zipped.

Heavy/optional stages (the transformer reference model, which needs torch +
transformers + datasets) degrade gracefully: when those libraries are unavailable the
training step is *skipped* and the system evaluates the TF-IDF baseline + hashing
embedder + numpy detectors instead. The sklearn baseline is always trained.
"""

from __future__ import annotations

import json
import time
import zipfile
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..config import AppConfig, artifacts_dir, ensure_dirs
from ..logging_utils import get_logger, utc_now_iso, utc_stamp

logger = get_logger(__name__)


def _step(steps: List[Dict], name: str, fn: Callable[[], Any], skip: bool = False) -> Optional[Any]:
    if skip:
        logger.info("autopilot step %s skipped", name)
        steps.append({"step": name, "status": "skipped", "seconds": 0.0})
        return None
    t0 = time.perf_counter()
    try:
        out = fn()
        steps.append({"step": name, "status": "ok", "seconds": round(time.perf_counter() - t0, 2)})
        return out
    except Exception as exc:
        logger.warning("autopilot step %s failed: %s", name, exc)
        steps.append({"step": name, "status": "error", "error": str(exc),
                      "seconds": round(time.perf_counter() - t0, 2)})
        return None


def _training_available() -> bool:
    return all(find_spec(m) is not None for m in ("torch", "transformers", "datasets"))


def _demo_agent(cfg: AppConfig) -> Dict:
    """Run the rules-only agent on a couple of induced windows, capturing D1-D5."""
    from ..agent.drift_agent import DriftMonitorAgent
    from ..data.dataset import load_eval_pool, items_to_pool, load_ood_texts, seed_split
    from ..data import drift_inject, samples
    agent = DriftMonitorAgent(cfg, load_model=False)
    items = load_eval_pool(cfg)
    if len(items) <= 2:
        _, items = seed_split(cfg.data.seed)
    pool = items_to_pool(items)
    ood = (load_ood_texts(cfg) if cfg.data.use_hf else None) or samples.ood_texts()
    wsize = drift_inject.eval_window_size(cfg, len(pool))
    windows = drift_inject.build_eval_windows(cfg, pool, ood, n_per_type=1,
                                              window_size=wsize, seed=cfg.data.seed)
    agent.reset_history()
    out: List[Dict] = []
    for i, w in enumerate([x for x in windows if x["drift_type"] in ("none", "covariate_semantic", "concept")][:4]):
        job = agent.run(w["texts"], w.get("labels"), window_id=f"demo{i}", save=False)
        sd = job.to_dict()
        out.append({"true_type": w["drift_type"], "status": sd["status"], "severity": sd["severity"],
                    "recommendation": sd["recommendation"], "hypothesis": sd["drift_type_hypothesis"],
                    "decisions": [(x["id"], x["branch"]) for x in sd["decisions"]]})
    return {"demos": out}


def run_autopilot(cfg: AppConfig, title: str = None, author: str = None,
                  train: bool = True, limit: Optional[int] = None) -> Dict:
    ensure_dirs()
    title = title or cfg.project_title
    author = author or cfg.author
    steps: List[Dict] = []

    _step(steps, "prepare_data", lambda: __import__(
        "driftwatch.data.download_dataset", fromlist=["download_all"]).download_all(cfg))

    _step(steps, "train_baseline", lambda: __import__(
        "driftwatch.training.train_baseline", fromlist=["train_baseline"]).train_baseline(
        cfg, limit=limit, save=True))

    can_train = train and _training_available()
    if train and not can_train:
        logger.info("training requested but torch/transformers/datasets unavailable — skipping")
    _step(steps, "train_reference", lambda: __import__(
        "driftwatch.training.train_reference", fromlist=["train_reference"]).train_reference(
        cfg, limit=limit), skip=not can_train)

    _step(steps, "build_reference", lambda: __import__(
        "driftwatch.training.build_reference", fromlist=["build_reference"]).build_reference(
        cfg, load_model=can_train))

    _step(steps, "evaluate", lambda: __import__(
        "driftwatch.training.evaluate", fromlist=["evaluate"]).evaluate(cfg, save=True, load_model=can_train))

    _step(steps, "tune", lambda: __import__(
        "driftwatch.training.tune", fromlist=["tune"]).tune(cfg, save=True))

    _step(steps, "error_analysis", lambda: __import__(
        "driftwatch.analysis.error_analysis", fromlist=["error_analysis"]).error_analysis(cfg, save=True))
    _step(steps, "benchmark", lambda: __import__(
        "driftwatch.analysis.latency", fromlist=["benchmark"]).benchmark(cfg, n=10, warmup=2, save=True))

    _step(steps, "demo_agent", lambda: _demo_agent(cfg))

    _step(steps, "monitoring", lambda: __import__(
        "driftwatch.monitoring.drift_report", fromlist=["monitoring_report"]).monitoring_report(cfg))

    stamp = utc_stamp()
    sub = artifacts_dir() / "submission" / f"submission-{stamp}"
    sub.mkdir(parents=True, exist_ok=True)
    report = _step(steps, "report", lambda: __import__(
        "driftwatch.autoreport.report_pdf", fromlist=["generate_report"]).generate_report(
        cfg, title=title, author=author, out_path=sub / "report.pdf"))
    slides = _step(steps, "slides", lambda: __import__(
        "driftwatch.autoreport.slides_pptx", fromlist=["generate_slides"]).generate_slides(
        cfg, title=title, author=author, out_path=sub / "slides.pptx"))

    repo_root = Path(__file__).resolve().parents[3]
    checklist = _step(steps, "grading", lambda: __import__(
        "driftwatch.grading.checklist", fromlist=["build_checklist"]).build_checklist(repo_root))

    manifest = {"generated_at": utc_now_iso(), "title": title, "author": author,
                "student_id": cfg.student_id, "steps": steps, "grading_checklist": checklist}
    try:
        (sub / "submission_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        logger.warning("manifest write failed: %s", exc)

    zip_path = None
    try:
        zip_path = sub / "submission_bundle.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sub.iterdir():
                if f.is_file() and f.name != "submission_bundle.zip":
                    z.write(f, f.name)
    except Exception as exc:
        logger.warning("bundle zip failed: %s", exc)
        zip_path = None

    logger.info("Autopilot done -> %s", sub)
    return {"steps": steps, "submission_dir": str(sub),
            "zip": str(zip_path) if zip_path else None,
            "report": str(report) if report else None,
            "slides": str(slides) if slides else None,
            "grade_summary": (checklist or {}).get("summary")}


__all__ = ["run_autopilot"]
