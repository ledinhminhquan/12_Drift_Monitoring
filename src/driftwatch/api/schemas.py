"""Pydantic request/response schemas for the drift-monitoring API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    texts: List[str] = Field(..., description="Texts to classify with the monitored model")
    top_k: int = Field(0, description="If >0, return the top-k label scores per text")


class Prediction(BaseModel):
    label: int
    label_name: str = ""
    score: float
    probs: List[float] = []


class PredictResponse(BaseModel):
    model_version: str
    predictions: List[Prediction] = []
    latency_ms: float = 0.0


class MonitorRequest(BaseModel):
    texts: List[str] = Field(..., description="The current window of production texts")
    labels: Optional[List[int]] = Field(None, description="Optional gold labels (enables performance/concept drift)")
    window_id: str = Field("w", description="Identifier for this monitoring window")


class MonitorResponse(BaseModel):
    window_id: str
    status: str                    # ok | drift | insufficient_data | failed
    drift_detected: bool = False
    severity: str = "none"         # none | low | moderate | severe
    recommendation: str = "none"   # none | collect_labels | shadow_eval | retrain
    root_cause: str = ""           # insufficient_data | data_bug | real_drift
    drift_type_hypothesis: str = ""
    top_features: List[str] = []
    sustained: bool = False
    perf_breach: bool = False
    incident: str = ""
    confidence: Optional[float] = None
    n_current: int = 0
    labels_available: bool = False
    report: Dict[str, Any] = {}
    decisions: List[Dict[str, Any]] = []
    trace: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    model_versions: Dict[str, str] = {}
    disclaimer: str = "Advisory only — recommends review/retrain for a human. It never auto-retrains or auto-acts."


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    reference_loaded: bool
    detectors_ready: List[str] = []
    version: str


__all__ = ["PredictRequest", "Prediction", "PredictResponse", "MonitorRequest",
           "MonitorResponse", "HealthResponse"]
