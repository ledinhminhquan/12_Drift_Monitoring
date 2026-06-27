"""FastAPI service for the driftwatch NLP drift-monitoring system.

Endpoints
---------
* ``GET  /healthz`` / ``GET /readyz`` / ``GET /version``
* ``POST /predict``  – run the monitored reference classifier (label + probs)
* ``POST /monitor``  – full drift report + agent verdict for a current-window batch

The monitor **recommends** review/retrain for a human — it never auto-retrains or
auto-acts. Heavy deps are lazy-imported; it answers in degraded mode (TF-IDF model +
hashing embedder + numpy detectors) even without GPU libraries or a network.
"""

from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException

from .. import __version__
from ..logging_utils import get_logger
from ..models.reference_model import LABELS
from .dependencies import get_agent, get_config
from .schemas import (HealthResponse, MonitorRequest, MonitorResponse,
                      PredictRequest, PredictResponse, Prediction)

logger = get_logger(__name__)
cfg = get_config()
app = FastAPI(title=cfg.serving.api_title, version=cfg.serving.api_version)


@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    agent = get_agent()
    ready = [k for k in ("feature", "embedding", "prediction", "concept")]
    return HealthResponse(status="ok", model_loaded=agent.battery.model is not None,
                          reference_loaded=bool(getattr(agent.reference, "texts", None)),
                          detectors_ready=ready, version=__version__)


@app.get("/readyz")
def readyz() -> dict:
    get_agent()
    return {"status": "ready"}


@app.get("/version")
def version() -> dict:
    agent = get_agent()
    return {"app": __version__, "model_version": getattr(agent.battery.model, "version", "?"),
            "model": getattr(agent.battery.model, "name", "?"),
            "embedder": getattr(agent.battery.embedder, "name", "?"),
            "reference_n": len(getattr(agent.reference, "texts", []) or []),
            "reference_macro_f1": getattr(agent.reference, "macro_f1", None)}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if not req.texts:
        raise HTTPException(status_code=422, detail="provide at least one text")
    agent = get_agent()
    t0 = time.perf_counter()
    labels, conf, probs = agent.battery.model.predict_batch(req.texts)
    preds = []
    for i in range(len(labels)):
        row = [round(float(x), 4) for x in probs[i]] if req.top_k else []
        preds.append(Prediction(label=int(labels[i]), label_name=LABELS.get(int(labels[i]), str(labels[i])),
                                score=round(float(conf[i]), 4), probs=row))
    return PredictResponse(model_version=getattr(agent.battery.model, "version", "?"),
                           predictions=preds, latency_ms=round((time.perf_counter() - t0) * 1000, 2))


@app.post("/monitor", response_model=MonitorResponse)
def monitor(req: MonitorRequest) -> MonitorResponse:
    if not req.texts:
        raise HTTPException(status_code=422, detail="provide a current window of texts")
    agent = get_agent()
    job = agent.run(req.texts, req.labels, window_id=req.window_id, save=True)
    sd = job.to_dict()
    return MonitorResponse(
        window_id=sd["window_id"], status=sd["status"], drift_detected=sd["drift_detected"],
        severity=sd["severity"], recommendation=sd["recommendation"], root_cause=sd["root_cause"],
        drift_type_hypothesis=sd["drift_type_hypothesis"], top_features=sd["top_features"],
        sustained=sd["sustained"], perf_breach=sd["perf_breach"], incident=sd["incident"],
        confidence=sd["confidence"], n_current=sd["n_current"], labels_available=sd["labels_available"],
        report=sd["report"], decisions=sd["decisions"], trace=sd["trace"],
        metrics=sd["metrics"], model_versions=sd["model_versions"])


__all__ = ["app"]
