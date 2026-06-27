# P12 — Deployment

> **Project:** P12 — Model Drift Detection & Monitoring System for NLP
> **Course:** NLP in Industry — final assignment
> **Author:** Le Dinh Minh Quan (student 23127460)
> **Doc spec:** Section I.6 — Deployment
> **Package:** `driftwatch` (`src/driftwatch/`)
> **Source of truth:** [`DESIGN_BRIEF.md`](./DESIGN_BRIEF.md) §7 (deployment), §5 (agent FSM D1–D5), §8 (reuse/gotchas)

This document specifies how `driftwatch` is served, packaged, versioned, and operated. Four surfaces sit on top of **one** Python package: a **FastAPI** service, a **Gradio** drift dashboard, a **CLI** (`driftwatch`), and a **Docker image** that doubles as a **Hugging Face Space**.

---

## 0. The one non-negotiable: it *recommends*, it never *auto-acts*

> **`driftwatch` detects drift and recommends an escalation tier for a human. It never auto-retrains, auto-rolls-back, or auto-acts.** The continual-learning loop is *drift-triggered* but *human-gated* at every promotion.

Every deployment surface enforces this: no endpoint, CLI command, or dashboard button retrains a model or swaps a champion. `/monitor` returns a **drift report + a `recommended_action`** (e.g. `investigate_and_retrain`); the action is a recommendation a human enacts, never an automatic side effect.

---

## 1. Architecture overview

```
  clients              driftwatch package
 ───────────
  HTTP  ─────►  ┌──────────────────┐   ┌────────────────────────────┐
  Gradio ────►  │  api/main.py     │──►│  agent/monitor_agent.py    │
  CLI   ─────►  │  FastAPI app     │   │  (FSM: D1..D5 + ABSTAIN)   │
                │  /monitor        │   └─────────────┬──────────────┘
                │  /predict        │                 │ detector battery
                │  /healthz        │   ┌─────────────┴──────────────┐
                │  /version        │   │ MMD(RBF)  KS+PSI  Chi²/JS   │
                └────────┬─────────┘   │ Page-Hinkley  ΔF1  (C2ST)   │
                         │             └─────────────┬──────────────┘
              api/ui.py (Gradio)                     │
                         │            ┌──────────────┴──────────────┐
                         │            │  reference-window artifact  │
                         │            │  (loaded ONCE at startup)   │
                         │            │  • classifier checkpoint    │
                         │            │  • reference embeddings.npy │
                         │            │  • per-feature ref stats    │
                         │            │  • reference pred-dist      │
                         │            └─────────────────────────────┘

 Offline floor: with ONLY numpy/scikit-learn/pyyaml/pydantic (no torch),
 the service boots and serves a TF-IDF+LogReg classifier, a HashingVectorizer
 embedder for the MMD arm, and the pure-numpy KS/PSI/Chi²/Page-Hinkley detectors.
 Heavy deps (torch/transformers/sentence-transformers, alibi-detect/evidently/river)
 are imported lazily and degrade gracefully when absent.
```

**Stateless on request, stateful on artifacts.** Each request carries the *current window*; the *reference* is the single artifact loaded at startup. Drift is always measured relative to that reference.

---

## 2. FastAPI service

### 2.1 Endpoint summary

| Endpoint | Method | Purpose | Cost profile |
|---|---|---|---|
| `/monitor` | POST | Full drift report for a current-window batch (the **core** endpoint) | heavy — embeds + runs the battery |
| `/predict` | POST | Reference-classifier inference (label + probs) — the monitored model | cheap |
| `/monitor/feature` | POST | Optional univariate-only fast path (KS+PSI, no embedding) | light — no encoder |
| `/healthz` | GET | Liveness/readiness probe | trivial |
| `/version` | GET | Pinned model + reference-artifact + detector versions | trivial |

All request/response bodies are **Pydantic** schemas (`driftwatch/api/schemas.py`). All heavy imports are lazy: the service boots on the core deps alone.

---

### 2.2 `POST /monitor` — the drift report

Runs the agent FSM (`agent/monitor_agent.py`): **INGEST → D1 detector routing (abstain if `n < min_window=30`) → run arms → D2 significance gate (no fire → terminal OK) → D3 severity → D4 retrain-recommendation → D5 root-cause attribution → PRESENT**.

**Request** — current window as `texts[]` (canonical) **or** precomputed `embeddings[][]`; optional `labels[]` enables the performance arm:

```json
{
  "texts": ["...", "..."],
  "labels": [0, 3, 1],
  "reference_window_id": "ref_2026-06-20",
  "tests": ["ks", "psi", "mmd", "pred_dist", "performance"],
  "config": { "ks_alpha": 0.05, "psi_threshold": 0.1, "mmd_p_val": 0.05,
              "bonferroni": true, "n_permutations": 100 }
}
```

| Field | Type | Default | Meaning |
|---|---|---|---|
| `texts[]` / `embeddings[][]` | list | — | the current window; `texts` is canonical, `embeddings` skips the encoder |
| `labels[]` | list | `null` | optional gold labels → enables the **performance** arm (ΔF1, the ground-truth signal) |
| `reference_window_id` | str | startup default | override the baseline to compare against |
| `tests[]` | list | all | which arms to run (**D1** routing) |
| `config` | obj | `configs/monitoring.yaml` | per-call overrides for thresholds / permutations |

**Response** — the report the dashboard renders:

```json
{
  "overall": { "is_drift": true, "severity": "high",
               "drift_share": 0.45, "recommended_action": "investigate_and_retrain" },
  "feature_drift": { "method": "ks+psi", "alpha": 0.05, "bonferroni_corrected_alpha": 0.005,
    "n_features": 10, "n_drifted": 4, "drift_share": 0.4,
    "features": [{ "name": "oov_rate", "stat": 0.31, "p_value": 0.001, "drifted": true, "psi": 0.27 }] },
  "embedding_drift": { "method": "mmd_rbf", "is_drift": true, "mmd2": 0.018,
                       "p_value": 0.01, "threshold": 0.004, "distance_normalized": 0.62 },
  "prediction_drift": { "method": "jensen_shannon", "reference_dist": [0.25,0.25,0.25,0.25],
    "current_dist": [0.41,0.18,0.30,0.11], "js_distance": 0.19, "psi": 0.22, "drifted": true,
    "mean_confidence_ref": 0.88, "mean_confidence_cur": 0.71 },
  "performance": { "available": true, "macro_f1": 0.81, "reference_macro_f1": 0.93,
                   "delta_f1": -0.12, "regressed": true },
  "decisions": [
    { "id": "D1", "route": ["ks","psi","mmd","pred_dist","performance"], "n": 200, "abstained": false },
    { "id": "D2", "any_fired": true },
    { "id": "D3", "severity": "high", "escalated_by_pred_arm": true },
    { "id": "D4", "sustained_windows": 3, "performance_impact": true, "recommendation": "investigate_and_retrain" },
    { "id": "D5", "root_cause": "real_drift", "confidence": 0.8 }
  ],
  "latency_ms": 420
}
```

`feature_drift` only flags a feature when **both** the Bonferroni/BH-corrected KS is significant **and** `psi >= 0.1` — this is what controls the false-positive rate at any sample size. `performance{}` appears only when `labels[]` are supplied (it is ground truth; the embedding-MMD and prediction-distribution arms are the label-free leading indicators).

**Severity / action policy (deterministic, server-side):**

| Severity | Trigger | `recommended_action` |
|---|---|---|
| `none` | no test fires (**D2** terminal OK) | continue |
| `low` | drift_share < 0.2 or confidence drop only | watch |
| `medium` | embedding MMD fires or drift_share 0.2–0.4 | alert on-call, queue labeling |
| `high` | MMD fires **and** pred-dist JS > 0.15, or drift_share > 0.4 | investigate_and_retrain |
| `critical` | `delta_f1 < -0.1` (confirmed regression) | trigger continual-learning loop |

This API policy and the agent's **D3/D4** are the same thresholds expressed in two layers: the **agent FSM is the audited decision authority**; the API policy is the fast deterministic surfacing. **D2 is the alarm-fatigue defence** — no fire returns terminal `none` with no escalation.

---

### 2.3 `POST /predict` — the monitored model

```json
// request
{ "texts": ["Markets rallied on strong earnings."], "return_probs": true, "top_k": 1 }
// response
{ "model_version": "driftwatch-clf-v1.0+distilbert",
  "predictions": [{ "label": "Business", "score": 0.92,
                    "probs": { "World": 0.03, "Sports": 0.02, "Business": 0.92, "Sci/Tech": 0.03 } }],
  "latency_ms": 14 }
```

---

### 2.4 `GET /healthz`

Returns **200 only when** the artifact, classifier, and detectors are warm — so a load balancer never routes to a cold replica.

```json
{ "status": "ok", "model_loaded": true, "reference_loaded": true,
  "detectors_ready": ["ks", "psi", "mmd"], "gpu": true }
```

### 2.5 `GET /version`

Pins everything that can change a verdict — **revisions/SHAs, not just repo names** — so a Hub update can never silently change drift output, and every alert is traceable to a model + reference baseline.

```json
{ "model_version": "driftwatch-clf-v1.0",
  "reference_window_id": "ref_2026-06-20",
  "reference_n": 4000,
  "detector_config_hash": "a91f...",
  "embedding_model": "BAAI/bge-small-en-v1.5@<sha>",
  "api_version": "driftwatch-0.1.0",
  "git_sha": "a1b2c3d" }
```

> The monitored classifier is trained on `fancyzhx/ag_news` (**license UNKNOWN — research-only flag** ⚠️); the default base `distilbert-base-uncased` is Apache-2.0 ✅ and the default embedder `BAAI/bge-small-en-v1.5` is MIT ✅. `/version` is the audit anchor for those flags.

---

## 3. Gradio drift dashboard

Five tabs (`driftwatch/api/ui.py`), fed by `/monitor` history persisted to a small store (parquet/SQLite), with `gr.Timer()` auto-refresh and Plotly plots. Shipped on a Hugging Face **Space** (Gradio SDK) under `ledinhminhquan`.

1. **Overview** — status card (`severity`, `drift_share`, `recommended_action`, `model_version`) + the **severity-over-time strip** (the single most important chart — shows onset and sustained-vs-blip).
2. **Feature drift** — per-feature KS bar chart (colored by `drifted`, sorted by statistic) + PSI table with 0.1/0.2 thresholds + ref-vs-current histogram drilldown.
3. **Embedding drift** — **MMD² over windows** with the permutation-threshold band + a 2-D UMAP/PCA scatter of reference (gray) vs current (colored) — the most legible human evidence.
4. **Prediction & performance** — predicted-label distribution (ref vs current) + JS trend; mean confidence over windows (the cheapest early warning, drops before labels arrive); macro-F1 over windows with the reference-F1 line.
5. **Actions / continual-learning** — recent alerts → action taken → candidate model → shadow-eval → promoted?

The dashboard is read-only with respect to model state: it visualizes recommendations; a human acts.

---

## 4. CLI (`driftwatch`)

```bash
driftwatch monitor --window data/window.jsonl --json     # full drift report (mirrors /monitor)
driftwatch predict --text "Markets rallied on earnings." --json
driftwatch serve --host 0.0.0.0 --port 8000              # FastAPI (uvicorn) + Gradio
driftwatch build-reference --split reference --out artifacts/reference_window/
driftwatch evaluate --suite induced                       # detector benchmark — LIVE numbers
```

`monitor --json` emits exactly the `/monitor` schema, so CLI and API are interchangeable in pipelines. **For headline detector metrics, run `driftwatch evaluate`** rather than quoting fixed numbers — the seed offline result (full battery ~0.95 balanced-acc vs single-KS ~0.72, FPR 0.0) is the reference point, not a guarantee.

---

## 5. Packaging & offline degradation

```bash
pip install driftwatch          # CORE: numpy/scikit-learn/pyyaml/pydantic/fastapi/gradio
                                #   -> boots & serves the no-torch path end-to-end
pip install "driftwatch[torch]" # transformer classifier + bge/MiniLM embedder
pip install "driftwatch[accel]" # alibi-detect / evidently / river accelerators
```

**The core install is the offline floor.** With no torch and no network it still runs: TF-IDF+LogReg as the monitored classifier, a deterministic `HashingVectorizer` embedder for the MMD arm, and the **pure-numpy** KS/PSI/Chi²/JS/Page-Hinkley detectors (the always-available path). The `[torch]`/`[accel]` extras switch backends in place — `embedding_model` in `/version` flips from the hashing embedder to `bge-small-en-v1.5`, and the optional accelerators are used only when present. A small in-repo seed corpus + a deterministic per-index drift generator make tests, eval, and the demo run with **no network and no GPU**.

### Docker + HF Space

- **CPU base image** by default (boots the core/no-torch path); an **optional CUDA layer** auto-adapts precision/batch (bf16 on A100/H100, fp16 on T4) and falls back to CPU when no GPU is present.
- The **same image** serves the API and the Hugging Face Space. The Space pins the **same revisions** as `/version` and mounts the reference-window artifact read-only.

---

## 6. Metadata-only request logging

Every drift check is logged to `requests.jsonl` as **metadata only — never raw window text**: `timestamp`, `model_version`, `reference_window_id`, `window_id`, `n`, `severity`, `drift_share`, per-arm fired flags, `recommended_action`, and `latency_ms`. An operational **monitor-log report** rolls these up into drift rate / severity distribution / **meta-drift** (drift in the monitor's own alert rate over time — a signal the reference window itself has gone stale). Keeping text out of the log is a privacy choice and keeps the log cheap enough to retain long windows for trend analysis.

---

## 7. Latency notes

| Path | Component | Typical latency |
|---|---|---|
| `/predict` | TF-IDF+LogReg (CPU) | sub-millisecond |
| `/predict` | transformer (GPU / CPU) | ~10–30 ms / ~100–300 ms per doc |
| `/monitor/feature` | 10 text features → KS+PSI (numpy) | a few ms per window |
| `/monitor` | embed window + RBF-MMD **100-permutation** test | dominant cost |
| `/monitor` | **total** (embed + battery) | ~0.2–1 s per window (window-size dependent) |

The reference side is **precomputed once at startup** (cached `embeddings.npy`, per-feature stats, reference pred-distribution), so each request only embeds and tests the *current* window. `/monitor/feature` skips the encoder entirely for a fast univariate triage. The MMD permutation count (`n_permutations=100`) is the main per-call knob; it is `config`-overridable for latency-sensitive callers.

---

## 8. Versioning & the reference-window artifact

`model_version` and `reference_window_id` are stamped on **every** `/monitor`, `/predict`, and `/version` response, and into every `requests.jsonl` row — an alert is meaningless without knowing *which model* and *which baseline* produced it.

The **reference-window artifact** (`artifacts/reference_window/`) is the single object the API loads at startup and the only thing the continual-learning loop rebuilds on promotion:

```
reference_window/
  meta.json             # ref_id, n, model_version, embedding_model, created_at, label_map
  embeddings.npy        # (N,d) reference embeddings (fp16) for the MMD/KS-on-embeddings arm
  feature_stats.parquet # per-feature hist bins / quantiles / mean / std (KS & PSI baselines)
  pred_distribution.json# reference predicted-label distribution + mean confidence
  classifier/           # best checkpoint (serves /predict and the /monitor performance arm)
  detector_state.pkl    # fitted detectors with the reference baked in
```

Reference stats are computed on the **held-out reference split, not train**, so the baseline reflects the deployed distribution. **Promotion re-baselines this artifact** (§7.5 of the brief): after a human-approved retrain or accepted shift, the loop rebuilds the reference window from recent in-distribution data and `/version` reports the new ids — **otherwise the monitor alarms forever against a stale baseline.** This re-baselining is the most easily missed and most important operational detail in the whole deployment.

---

**Restated commitment.** The deployed service is a *decision-support monitor*. It detects drift, attributes likely root cause (real drift vs ~80%-of-the-time pipeline bug, **D5**), and recommends an escalation tier for a human. It never auto-retrains, auto-rolls-back, or auto-acts; the optional LLM incident-summary brain is OFF by default and **never changes a decision**.
