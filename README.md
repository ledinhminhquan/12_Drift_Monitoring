# driftwatch — NLP Model Drift Detection & Monitoring System

> **P12** of the NLP-in-Industry final assignment · Le Dinh Minh Quan (student 23127460)

A production-grade **MLOps monitoring system** for a deployed NLP model. It watches a
trainable **reference classifier** (topic classification) and, per window of production
traffic, detects distribution drift across four axes — **input/feature drift**,
**semantic/embedding drift**, **prediction/confidence drift**, and **concept drift &
performance degradation** — then an **agentic monitor** (deterministic FSM, decisions
D1–D5) turns the detector battery into an action: *ok / watch / alert / recommend-retrain*,
with a full audit trail. **It recommends for a human — it never auto-retrains or auto-acts.**

Reference: [SeldonIO/alibi-detect](https://github.com/SeldonIO/alibi-detect). Runs fully
offline (TF-IDF reference model + hashing embedder + pure-numpy detectors) and upgrades to
a fine-tuned transformer + sentence embedder + optional `alibi-detect`/`evidently`/`river`
when present.

## Assignment requirements → how delivered

| Requirement | Where |
|---|---|
| Problem definition & business value | [docs/problem_definition.md](docs/problem_definition.md) |
| Data description + data card | [docs/data_description.md](docs/data_description.md), [docs/data_card.md](docs/data_card.md), `src/driftwatch/data/` |
| Model selection + **baseline** | [docs/model_selection.md](docs/model_selection.md); single-KS baseline vs full battery; TF-IDF vs transformer reference model |
| Training + evaluation w/ metrics | `src/driftwatch/training/`, [docs/evaluation.md](docs/evaluation.md) (balanced-acc / FPR / per-type recall + macro-F1) |
| **Agentic AI component** | `src/driftwatch/agent/`, [docs/agent_architecture.md](docs/agent_architecture.md) (D1–D5 FSM) |
| Deployment / serving | `src/driftwatch/api/`, `app/`, `deploy/`, [docs/deployment.md](docs/deployment.md) |
| Continual learning + monitoring | `src/driftwatch/drift/` + `monitoring/` + `automation/`, [docs/continual_learning_monitoring.md](docs/continual_learning_monitoring.md) |
| Privacy + robustness | [docs/privacy_robustness.md](docs/privacy_robustness.md) |
| Project plan + teamwork | [docs/project_plan.md](docs/project_plan.md) |
| Ethics & responsible AI | [docs/ethics_statement.md](docs/ethics_statement.md) |
| Report.pdf + slides.pptx | `driftwatch autopilot` → `artifacts/submission/…` (auto-generated) |

## What makes this project's shape unusual
It is a **monitoring/MLOps system**, not a single trained model. The "model" angle is
two-fold: (1) a **trainable reference NLP classifier** whose drift is monitored, and
(2) the **drift-detector battery** — the technical core — plus the decision **agent**.

## Repo layout
```
12_Drift_Monitoring/
├── src/driftwatch/
│   ├── config.py  cli.py  logging_utils.py
│   ├── data/        # dataset (ag_news) + drift_inject (the induction engine) + samples (seed) + download
│   ├── models/      # reference_model (transformer + TF-IDF) + embedder (ST + hashing) + registry
│   ├── drift/       # THE CORE: stats (KS/Chi2/PSI/MMD/Page-Hinkley) + features + {embedding,feature,prediction,concept,c2st}_drift + windows + detectors (battery)
│   ├── training/    # train_reference + train_baseline + build_reference + evaluate (detector TPR/FPR) + tune + metrics
│   ├── agent/       # state + policy (D1-D5) + tools + llm_orchestrator + drift_agent (FSM)
│   ├── api/         # schemas + dependencies + main (FastAPI) + ui (Gradio) + app_combined
│   ├── analysis/    # error_analysis (per-type confusion) + latency
│   ├── autoreport/  # artifact_loader + charts + report_pdf + slides_pptx
│   ├── monitoring/  # drift_report (operational monitor-log)
│   ├── automation/  # autopilot (one button)
│   └── grading/     # checklist (rubric self-check)
├── configs/  data/  models/  tests/  docs/ (15 md)  notebooks/  app/  deploy/  scripts/  sample_data/
├── Dockerfile  docker-compose.yml  Makefile  pyproject.toml  requirements*.txt  .github/workflows/ci.yml
```

## Data & models

| id | role | license / flag |
|---|---|---|
| `fancyzhx/ag_news` | reference topic task (4 classes) | **unknown → research-only** |
| `stanfordnlp/imdb` | alternate sentiment task | "other" |
| `cardiffnlp/tweet_eval` | domain-shift corpus (semantic drift) | research |
| `distilbert-base-uncased` | reference classifier (default) | Apache-2.0 |
| `BAAI/bge-small-en-v1.5` | embedder for MMD (default, 384-d) | MIT |
| `sentence-transformers/all-MiniLM-L6-v2` | embedder fallback | Apache-2.0 |

No canonical NLP drift benchmark exists, so labelled drift windows are **induced**
(none / covariate_lexical / covariate_semantic / prior_shift / concept) — the substrate
for evaluating the detectors. See [docs/data_card.md](docs/data_card.md).

## Quickstart (offline, no GPU, no downloads)
```bash
pip install -e .                 # core only (numpy/sklearn/pyyaml/pydantic) — no torch
export PYTHONPATH=src

driftwatch train-baseline        # TF-IDF reference model (seconds, CPU)
driftwatch build-reference --fast
driftwatch evaluate --fast       # detector balanced-acc / FPR / per-type recall + macro-F1
driftwatch demo-agent --fast     # play induced drift windows through the agent (D1-D5)
driftwatch monitor --window sample_data/sample_current_window.txt   # drift check on a window
```
Add the extras for the full stack: `pip install -e ".[all]"`.

## The drift detector battery (the core)
| Detector | Method | Catches |
|---|---|---|
| embedding / semantic | RBF-**MMD** permutation test over embeddings | meaning/topic shift univariate misses |
| feature | per-feature **KS + PSI** (FDR-corrected; needs significance **and** effect) | length/vocab/formatting shift, attributable |
| prediction | **Chi-square** on predicted labels + **JS** + **KS** on confidence | prior shift + label-free degradation proxy |
| concept | **Page–Hinkley** on the error stream + Δmacro-F1 | P(Y\|X) change (needs labels) |
| C2ST (optional) | classifier two-sample test (AUC > 0.5) | distributional difference, second opinion |

## The agent (decisions D1–D5)
`detect (D1 routing) → significance (D2) → severity (D3) → retrain-gate (D4) → root-cause/abstain (D5)`
— gates on **significance × severity × sustained-drift-over-K-windows × performance impact**
(not p-value alone), attributes **data_bug vs real_drift** (since ~80 % of "drift" alerts are
pipeline bugs), and **only recommends**. Optional LLM incident-summary brain (off by default).
See [docs/agent_architecture.md](docs/agent_architecture.md).

## Train on Colab (H100, auto-adapts A100/L4/T4)
Open `notebooks/Drift_Monitoring_Colab_Training_H100_AUTOPILOT.ipynb`, set the controls,
**Run all**. Resume-safe, GPU-auto-profiled, Colab-safe install. Full walkthrough:
[notebooks/COLAB_GUIDE.md](notebooks/COLAB_GUIDE.md).

## One-button autopilot
```bash
driftwatch autopilot             # data → train → build-reference → evaluate → tune → analysis → report.pdf + slides.pptx + grade + bundle
```
Writes `artifacts/submission/submission-<stamp>/` with `report.pdf`, `slides.pptx`,
`submission_bundle.zip`, and a grading checklist.

## Serve
```bash
driftwatch serve --ui            # FastAPI at :8000 (+ Gradio dashboard at /ui)
# POST /monitor  {texts[], labels?, window_id}  -> drift report + agent verdict
# POST /predict  {texts[]}                       -> reference-model predictions
```

## Tests
```bash
pip install -e ".[dev]" && pytest -q     # CPU-only, offline, no downloads
```

## Docs index
`problem_definition · data_description · data_card · model_selection · deployment ·
agent_architecture · continual_learning_monitoring · privacy_robustness · project_plan ·
ethics_statement · architecture · evaluation · model_card · slide_deck_outline` (+ `DESIGN_BRIEF`).

## License
MIT (code). Datasets keep their own licenses — see the flags above and `docs/data_card.md`.
