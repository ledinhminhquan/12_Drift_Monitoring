"""Typed configuration + YAML loader for the driftwatch NLP drift-monitoring system.

Single source of truth for the reference task/dataset, the trainable reference
classifier (+ TF-IDF baseline), the embedder used for semantic-drift detection, the
**drift-detector battery thresholds**, the monitoring-agent decision thresholds
(D1–D5), and serving. Paths come from environment variables so nothing is
hard-coded.

Reference task label convention (AG News topics):
  0 = World, 1 = Sports, 2 = Business, 3 = Sci/Tech.

Environment overrides
---------------------
* ``DRIFTWATCH_ARTIFACTS_DIR`` – base for data/models/runs (Drive on Colab)
* ``DRIFTWATCH_DATA_DIR``      – dataset cache / processed
* ``DRIFTWATCH_MODEL_DIR``     – trained models (reference classifier + baseline)
* ``DRIFTWATCH_REFERENCE_DIR`` – the cached reference-window baseline artifact
* ``DRIFTWATCH_RUN_DIR``       – eval/benchmark/analysis/monitoring JSON
* ``HF_HOME``                  – HuggingFace cache
* ``DRIFTWATCH_LLM_API_KEY``   – optional key for the LLM incident-summary brain

Verified ids (confirmed on the HF Hub during research — keep exact):
  ref-data  fancyzhx/ag_news (text/label, 4 topics) · stanfordnlp/imdb (sentiment) ·
            cardiffnlp/tweet_eval (domain-shift corpus) — see docs/DESIGN_BRIEF.md
  ref-base  distilbert-base-uncased (Apache, default) · microsoft/deberta-v3-base (MIT) ·
            answerdotai/ModernBERT-base · roberta-base
  embedder  BAAI/bge-small-en-v1.5 (MIT, 384-dim, default) ·
            sentence-transformers/all-MiniLM-L6-v2 (Apache, 384-dim, fallback)
  (alibi-detect / evidently / river are pip libs, not Hub models — optional accelerators.)
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    v = os.environ.get(key)
    return v if v not in (None, "") else default


def artifacts_dir() -> Path:
    return Path(_env("DRIFTWATCH_ARTIFACTS_DIR", "artifacts")).expanduser()


def data_dir() -> Path:
    return Path(_env("DRIFTWATCH_DATA_DIR", str(artifacts_dir() / "data"))).expanduser()


def model_dir() -> Path:
    return Path(_env("DRIFTWATCH_MODEL_DIR", str(artifacts_dir() / "models"))).expanduser()


def reference_dir() -> Path:
    """Where the cached reference-window baseline artifact lives."""
    return Path(_env("DRIFTWATCH_REFERENCE_DIR", str(artifacts_dir() / "reference"))).expanduser()


def run_dir() -> Path:
    return Path(_env("DRIFTWATCH_RUN_DIR", str(artifacts_dir() / "runs"))).expanduser()


# ─────────────────────────────────────────────────────────────────────────────
# Sub-configs
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DataConfig:
    """Reference-task dataset + the domain-shift corpus for real covariate drift."""
    # PRIMARY (VERIFIED): fancyzhx/ag_news (text/label, 4 topics, pre-split train/test).
    dataset: str = "fancyzhx/ag_news"
    dataset_config: str = ""
    text_col: str = "text"
    label_col: str = "label"
    num_labels: int = 4
    label_names: List[str] = field(default_factory=lambda: ["World", "Sports", "Business", "Sci/Tech"])
    use_hf: bool = True
    max_train_samples: int = 24000
    max_eval_samples: int = 4000
    # secondary sentiment alternative (binary) — verified
    sentiment_dataset: str = "stanfordnlp/imdb"
    # domain-shift corpus for REAL covariate drift (different writing style)
    domain_shift_dataset: str = "cardiffnlp/tweet_eval"
    domain_shift_config: str = "emotion"
    seed: int = 42


@dataclass
class ReferenceModelConfig:
    """The trainable REFERENCE classifier (the monitored model) + TF-IDF baseline."""
    base_model: str = "distilbert-base-uncased"   # Apache, T4-light. alt microsoft/deberta-v3-base (MIT)
    max_length: int = 256
    num_labels: int = 4                            # AG News topics
    # training (HF Trainer)
    num_train_epochs: int = 3
    learning_rate: float = 2.0e-5
    per_device_train_batch_size: int = 32
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    bf16: bool = True
    fp16: bool = False
    tf32: bool = True
    eval_steps: int = 200
    save_steps: int = 200
    seed: int = 42
    output_subdir: str = "reference_classifier"
    baseline_filename: str = "tfidf_logreg.joblib"

    @property
    def output_dir(self) -> Path:
        return model_dir() / self.output_subdir

    @property
    def baseline_path(self) -> Path:
        return self.output_dir / self.baseline_filename


@dataclass
class EmbedderConfig:
    """Sentence embedder for EMBEDDING / semantic drift (MMD two-sample test)."""
    model: str = "BAAI/bge-small-en-v1.5"          # MIT, 384-dim
    fallback: str = "sentence-transformers/all-MiniLM-L6-v2"  # Apache, 384-dim
    dim: int = 384
    batch_size: int = 64
    max_seq_length: int = 256
    normalize: bool = True
    # offline fallback: a deterministic hashing embedder (no torch) of this width
    hashing_dim: int = 256


@dataclass
class DriftConfig:
    """Thresholds & params for the drift-detector battery (the core)."""
    # windows
    reference_size: int = 2000          # reference-window sample size cap
    window_size: int = 500              # current-window size
    min_window: int = 30                # below this -> insufficient data (abstain)
    # significance
    alpha: float = 0.05                 # per-test significance level
    correction: str = "fdr_bh"          # fdr_bh | bonferroni | none — BH FDR recommended for "which features drifted"
    # embedding MMD
    mmd_n_permutations: int = 100        # permutation test resamples for the p-value
    mmd_sample: int = 500               # cap embeddings per side for the O(n^2) kernel
    mmd_bandwidth: str = "median"        # median-heuristic RBF bandwidth
    # PSI (population stability index) bands
    psi_bins: int = 10
    psi_moderate: float = 0.10          # 0.10–0.25 = moderate shift
    psi_major: float = 0.25             # > 0.25 = major shift
    # concept drift — Page–Hinkley (one-sided, upward error-rate shift; calibrate lambda per window size)
    ph_delta: float = 0.005             # tolerance / magnitude allowance
    ph_lambda: float = 10.0             # change threshold on the cumulative deviation
    ph_min_instances: int = 30          # warm-up before Page–Hinkley can fire
    # performance degradation (when labels arrive)
    perf_drop_warn: float = 0.05        # macro-F1 drop vs reference -> warn
    perf_drop_alert: float = 0.10       # macro-F1 drop vs reference -> alert
    # which detectors are enabled
    use_embedding_mmd: bool = True
    use_feature_drift: bool = True
    use_prediction_drift: bool = True
    use_concept_drift: bool = True
    use_c2st: bool = False              # classifier two-sample test (heavier; off by default)


@dataclass
class AgentConfig:
    """Monitoring-agent decision thresholds (D1–D5) + optional LLM brain."""
    # D1 — detector routing
    require_labels_for_perf: bool = True   # only run perf/concept detectors when labels present
    # D2 — drift-significance gate
    alpha: float = 0.05
    # D3 — severity routing (number of significant detectors / effect sizes)
    severity_low_frac: float = 0.20        # >= this fraction of detectors firing -> low
    severity_moderate_frac: float = 0.40   # -> moderate
    severity_severe_frac: float = 0.60     # -> severe
    mmd_severe_distance: float = 0.10      # large MMD^2 distance counts toward severe
    # D4 — retrain-recommendation gate
    sustained_windows: int = 3             # drift must persist over K windows before "retrain"
    retrain_on_perf_drop: float = 0.10     # macro-F1 drop alone can trigger retrain
    # D5 — root-cause + insufficient-data abstain
    min_window: int = 30
    # optional cloud brain (off by default; the agent runs fully on rules)
    llm_fallback_enabled: bool = False
    llm_model: str = "claude-haiku-4-5-20251001"
    llm_api_key_env: str = "DRIFTWATCH_LLM_API_KEY"


@dataclass
class ServingConfig:
    model_version: str = "v1"
    api_title: str = "NLP Model Drift Detection & Monitoring API"
    api_version: str = "1.0.0"
    log_requests: bool = True
    request_log_subdir: str = "request_logs"
    max_batch: int = 5000

    @property
    def request_log_path(self) -> Path:
        return run_dir() / self.request_log_subdir / "requests.jsonl"


@dataclass
class AppConfig:
    project_title: str = "NLP Model Drift Detection & Monitoring System"
    author: str = "Le Dinh Minh Quan"
    student_id: str = "23127460"
    data: DataConfig = field(default_factory=DataConfig)
    reference: ReferenceModelConfig = field(default_factory=ReferenceModelConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_SECTIONS = {"data": DataConfig, "reference": ReferenceModelConfig, "embedder": EmbedderConfig,
             "drift": DriftConfig, "agent": AgentConfig, "serving": ServingConfig}


def _build(cls, raw: Optional[Dict[str, Any]]):
    raw = raw or {}
    known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    return cls(**{k: v for k, v in raw.items() if k in known})


def load_config(path: Optional[str | os.PathLike] = None) -> AppConfig:
    raw: Dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config not found: {p}")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    top = {k: raw[k] for k in ("project_title", "author", "student_id") if k in raw}
    sections = {name: _build(cls, raw.get(name)) for name, cls in _SECTIONS.items()}
    return AppConfig(**top, **sections)


def save_config(cfg: AppConfig, path: str | os.PathLike) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")


def ensure_dirs() -> Dict[str, Path]:
    dirs = {"artifacts": artifacts_dir(), "data": data_dir(), "models": model_dir(),
            "reference": reference_dir(), "runs": run_dir()}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


__all__ = ["DataConfig", "ReferenceModelConfig", "EmbedderConfig", "DriftConfig", "AgentConfig",
           "ServingConfig", "AppConfig", "load_config", "save_config", "ensure_dirs",
           "artifacts_dir", "data_dir", "model_dir", "reference_dir", "run_dir"]
