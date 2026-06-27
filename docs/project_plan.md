# Project Plan & Teamwork

**Project:** P12 — NLP Model Drift Detection & Monitoring (`driftwatch`)
**Author:** Le Dinh Minh Quan (student 23127460) — single-author project
**Course:** NLP in Industry, final assignment

## 1. Objective

Build a production-grade system that monitors a deployed NLP classifier (topic
classification on `fancyzhx/ag_news`) for the three canonical drift families —
covariate shift `P(X)`, prior/label shift `P(Y)`, concept drift `P(Y|X)` — plus
data-schema bugs, and routes findings through a deterministic agent that
**recommends** action to a human and **never auto-retrains or auto-acts**.

## 2. Build Order (dependency-respecting)

The package is built bottom-up so every layer is testable before the next is
written. Each milestone has a verifiable exit criterion.

| # | Milestone | Delivers | Exit criterion |
|---|-----------|----------|----------------|
| 0 | Foundation | config (env-var paths), logging, model/run registry, global seed | `driftwatch version` runs offline; deterministic seed verified |
| 1 | Data + injection | dataset loaders; labelled drift-window inducer (none/control, covariate_lexical, covariate_semantic, prior_shift, concept) at graded intensities | balanced window set materialises to `DATA_DIR` |
| 2 | Baseline + reference model | TF-IDF+LogReg baseline/offline fallback; trainable DistilBERT reference classifier; reference window snapshot | reference reports macro-F1; reference window persisted |
| 3 | Detector battery (core) | MMD permutation test, per-feature KS+PSI (10 features, BH-FDR), Chi-square/JS/confidence-KS, Page-Hinkley + delta-F1, optional C2ST | pure-numpy path passes unit tests |
| 4 | Agent (FSM) | D1 routing -> D2 significance gate -> D3 severity -> D4 retrain gate -> D5 root-cause; optional LLM summary (OFF) | deterministic verdict on every window |
| 5 | API / UI / CLI | FastAPI `/monitor` `/predict` `/healthz` `/version`; Gradio dashboard; ASCII CLI | endpoints return drift report + verdict |
| 6 | Evaluation | balanced labelled window set; metrics harness | `driftwatch evaluate` emits live numbers |
| 7 | Reports / monitoring / grading / autopilot | `requests.jsonl` metadata logging; monitor-log rollup; grading; drift-triggered continual-learning loop | non-regression gate + reference-window rebuild |

## 3. Reproducibility

- **Path discipline:** all I/O routed through env vars `DRIFTWATCH_ARTIFACTS_DIR`,
  `_DATA_DIR`, `_MODEL_DIR`, `_REFERENCE_DIR`, `_RUN_DIR`, and `HF_HOME`. No
  hard-coded paths.
- **Offline-first:** core runs on `numpy`/`scikit-learn`/`pyyaml`/`pydantic`
  only; heavy deps (transformers, sentence-transformers, alibi-detect) are lazy.
  HashingVectorizer embedder + TF-IDF classifier guarantee an offline path.
- **Determinism:** single global seed; numpy permutation tests reproducible.
- **Versioned artifacts:** runs, reference windows, and reports serialised to
  JSON under the run registry for diffable audit trails.
- **CI (no-GPU):** unit tests exercise the pure-numpy detectors and the FSM on
  the offline path so the full agent pipeline is validated without a model
  download or accelerator.

## 4. Teamwork & Risk

As a single-author project, "teamwork" means disciplined self-handoff: each
milestone is a self-contained module with tests, so work can pause and resume
safely (resume-safe candidate training mirrors this at runtime). Primary risk —
no canonical NLP drift benchmark — is mitigated by the labelled drift-window
inducer (Milestone 1), which makes Balanced Accuracy, FPR (controls), per-type
recall, and detection delay measurable. Run `driftwatch evaluate` for live
numbers; the headline win is embedding-MMD catching semantic drift the
single-KS baseline is blind to.
