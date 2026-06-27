"""driftwatch — a Model Drift Detection & Monitoring System for NLP.

A production-grade MLOps monitoring system around a **reference NLP model** (a
trainable text classifier). It detects distribution drift between a *reference*
window (the training/baseline distribution) and a *current* window of production
traffic across four axes:

* **input / feature drift** — univariate text-feature shifts (KS, Chi-square, PSI);
* **embedding / semantic drift** — multivariate kernel two-sample test (MMD) over
  sentence embeddings, catching meaning shifts that univariate stats miss;
* **prediction / label drift** — shift in the model's predicted-label distribution
  and its confidence (a calibration / proxy signal);
* **concept drift & performance degradation** — streaming change detection
  (Page–Hinkley) on the error signal when (delayed) labels arrive.

An **agentic monitor** (deterministic FSM, decisions D1–D5) turns the detector
battery into an action: ok / watch / alert / recommend-retrain — with a full audit
trail. Everything degrades gracefully so the package, the agent, and the tests run
on numpy/scikit-learn alone (a hashing embedder + pure-numpy detectors stand in for
torch/sentence-transformers), with optional acceleration from
``alibi-detect`` / ``evidently`` / ``river`` and a trained transformer when present.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
