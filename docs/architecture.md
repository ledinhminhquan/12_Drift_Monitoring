# Architecture

`driftwatch` (project **P12**) is an NLP **model-drift detection and monitoring** system. It watches a trainable reference NLP classifier (topic classification on `fancyzhx/ag_news`; sentiment alt `stanfordnlp/imdb`) and answers one question for every incoming window of traffic: *has the world the model was trained on changed, and if so, what should a human do about it?* The system **recommends** — it never auto-retrains or auto-acts.

## End-to-end data flow

```
new window  ──►  features + embeddings + predictions
                          │
        ┌─────────────────┼──────────────────────────────┐
        ▼                 ▼                ▼               ▼
  embedding/MMD     univariate KS+PSI   prediction/Chi2   concept/Page-Hinkley
        └─────────────────┴───────┬──────┴───────────────┘
                                   ▼
                        DriftReport (per-arm stats, effect sizes)
                                   ▼
                   Agent FSM  D1 ─ D2 ─ D3 ─ D4 ─ D5   (deterministic)
                                   ▼
                 verdict (severity, retrain recommendation, root cause)
                                   ▼
            autoreport / monitoring log / API response / dashboard
```

The **reference window** is a cached baseline (text features, embeddings, predicted-label and confidence distributions) computed once from held-out reference data and stored under `DRIFTWATCH_REFERENCE_DIR`. Every monitored window is compared against it; after a promotion the reference window is **rebuilt** so the monitor stops alarming on the new normal.

## Detector battery

| Arm | Drift type | Test (`stats.py` primitive) | Effect size |
|-----|-----------|------------------------------|-------------|
| Embedding / semantic | covariate P(X) | RBF-MMD permutation, median bandwidth, 100 perms (`mmd_permutation_test`) | MMD distance |
| Univariate feature | covariate P(X) | per-feature KS (`ks_2samp`) + PSI (`psi`), Bonferroni/BH-FDR | PSI |
| Prediction / label | prior P(Y) | Chi-square on labels (`chi_square_test`) + JS + KS on confidence | JS distance |
| Concept / performance | concept P(Y\|X) | Page-Hinkley on error stream (`PageHinkley`) + Δmacro-F1 when labels arrive | ΔF1 |
| C2ST (optional) | any P(X) | classifier two-sample AUC | AUC |

A feature is flagged **only** when *both* the FDR-corrected KS is significant **and** PSI ≥ 0.1 — this controls the false-positive rate at any sample size. `stats.py` holds pure-numpy primitives (KS p-value via Kolmogorov series, Chi-square via incomplete gamma, PSI with banding, biased RBF-MMD with permutation, `PageHinkley`, and `correct_pvalues`); the always-available path needs only `numpy`/`scikit-learn`.

## Agent FSM

A deterministic state machine (`agent/drift_agent.py`, `policy.py`, `state.py`) with five decisions: **D1** detector routing (abstain if window < `min_window`=30); **D2** significance gate (no drift → terminal OK, the alarm-fatigue defence); **D3** severity routing (none/low/moderate/severe from detectors fired + effect sizes, +1 level if the prediction arm fires); **D4** retrain-recommendation gate (severity × sustained drift over K=3 windows × performance impact → none/collect_labels/shadow_eval/retrain); **D5** root-cause attribution (data-bug vs real drift). An optional LLM incident-summary brain (`llm_orchestrator.py`, OFF by default, rule fallback) narrates but **never changes a decision**.

## Repo layout (`src/driftwatch`)

- `data/` — dataset load, drift injection (`drift_inject.py`), offline samples
- `models/` — `reference_model.py`, `embedder.py`, `model_registry.py`
- `drift/` — `stats.py` primitives + per-arm detectors, `windows.py`, `features.py`
- `training/` — build/train reference + baseline, `evaluate.py`, `tune.py`
- `agent/` — FSM, policy, tools, LLM orchestrator
- `api/` — FastAPI (`/monitor`, `/predict`, `/healthz`, `/version`) + Gradio `ui.py`
- `analysis/` · `autoreport/` (PDF/PPTX) · `monitoring/` (rollup log) · `automation/` (drift-triggered continual-learning loop) · `grading/` (rubric checklist)

## Offline vs Colab

Paths resolve from env vars (`DRIFTWATCH_ARTIFACTS_DIR/_DATA_DIR/_MODEL_DIR/_REFERENCE_DIR/_RUN_DIR`, `HF_HOME`). **Offline** uses TF-IDF+LogReg, a deterministic HashingVectorizer embedder, and the numpy detector path — no network, ASCII-only CLI. **Colab/GPU** swaps in `distilbert-base-uncased` (default), a `bge-small-en-v1.5` embedder, and optional accelerators (alibi-detect/evidently/river), all lazily imported. Live numbers come from `driftwatch evaluate`.
