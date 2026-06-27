# DriftWatch — Slide Deck Outline

Presentation outline for **P12: NLP Model Drift Detection & Monitoring** (package `driftwatch`). Le Dinh Minh Quan, student 23127460. Target: ~12 slides, ~12–15 minutes. Bullets below are speaker-ready talking points, not final slide copy.

---

### Slide 1 — Title
- **DriftWatch: An Agentic Drift Monitor for Production NLP Classifiers**
- P12 of the NLP-in-Industry final assignment; Le Dinh Minh Quan (23127460)
- One-line pitch: *detect, attribute, and recommend — never auto-act.*
- Visual: reference window vs. live window with an MMD alarm flag.

### Slide 2 — Business Problem
- Deployed NLP models silently degrade as language, topics, and inputs shift over time.
- Three real failure modes: covariate shift P(X), label/prior shift P(Y), concept drift P(Y|X) — plus data-schema bugs.
- ~80% of production "drift" alerts are actually upstream pipeline bugs, not real drift.
- Cost of blindness: stale predictions; cost of noise: alarm fatigue, wasted retrains.

### Slide 3 — Proposed Solution
- A monitoring layer around a trainable **reference classifier** (topic classification on AG News; sentiment alt on IMDB).
- A **detector battery** (semantic + univariate + prediction + concept) instead of a single brittle test.
- A **deterministic agent (FSM)** that gates alarms, scores severity, and *recommends* — humans decide.
- Runs fully offline on numpy/scikit-learn; heavy deps (transformers, embedders, LLM) are lazy and optional.

### Slide 4 — System Architecture
- Inputs: reference window (frozen baseline) + current live window.
- Pipeline: feature extraction -> embedder (BGE-small default, MiniLM fallback, HashingVectorizer offline) -> detector battery -> agent FSM -> drift report + verdict.
- Reference classifier: DistilBERT default / RoBERTa / ModernBERT / DeBERTa-v3; TF-IDF + LogReg baseline & offline fallback.
- Serving: FastAPI (`/monitor`, `/predict`, `/healthz`, `/version`) + Gradio dashboard; Docker + HF Space.

### Slide 5 — Data & Drift Injection
- Datasets: `fancyzhx/ag_news` (4 topics, research-only flag), `stanfordnlp/imdb` (sentiment), `cardiffnlp/tweet_eval` (real domain shift).
- No canonical NLP drift benchmark exists -> we **induce labelled drift windows**.
- Window types: `none/control`, `covariate_lexical`, `covariate_semantic`, `prior_shift`, `concept`.
- Each induced at graded intensities to measure detection delay and sensitivity.

### Slide 6 — The Detector Battery (core)
| Arm | Method | Catches |
|-----|--------|---------|
| Semantic | RBF-MMD permutation test (median bandwidth, 100 perms) | covariate_semantic |
| Univariate | KS + PSI over 10 text features, Bonferroni/BH-FDR | covariate_lexical, schema bugs |
| Prediction | Chi-square + JS on labels, KS on confidence | prior_shift |
| Concept | Page-Hinkley on error stream + delta-macro-F1 | concept drift |
- Feature drift requires **both** corrected-KS significance **and** PSI >= 0.1 — controls FPR at any sample size.
- Optional C2ST; optional alibi-detect/evidently/river accelerators; pure-numpy is the always-available path.

### Slide 7 — Agentic Component (D1–D5)
- **D1 Routing:** pick detector arms; abstain if window < `min_window=30`.
- **D2 Significance gate:** no drift -> terminal OK (the alarm-fatigue defence).
- **D3 Severity:** none/low/moderate/severe from #detectors fired + effect sizes; escalate one level if prediction arm fires.
- **D4 Retrain gate:** severity x sustained drift (K=3 windows) x performance impact -> none/collect_labels/shadow_eval/retrain; **never auto-acts**.
- **D5 Root cause:** data_bug vs real_drift (the ~80% insight) + insufficient-data abstain.
- Optional LLM incident summary (Anthropic, OFF by default, rule fallback) — never changes a decision.

### Slide 8 — Evaluation Results
- Setup: balanced labelled window set; metrics = Balanced Accuracy (headline), FPR (controls), per-type recall, detection delay.
- Verified offline seed: **full battery balanced-acc ~0.95 vs single-KS baseline ~0.72**; FPR 0.0 for both.
- Baseline is **blind** to concept drift (recall 0.0) and prior shift; embedding-MMD catches semantic drift — the headline win.
- Monitored classifier reported by macro-F1. *Live numbers: run `driftwatch evaluate`.*

### Slide 9 — Deployment
- FastAPI `POST /monitor` returns drift report + agent verdict; `POST /predict`; `GET /healthz`, `/version`.
- Gradio drift dashboard; Docker image; Hugging Face Space.
- Drift checks logged **metadata-only** to `requests.jsonl`.
- Operational monitor-log report rolls up drift rate, severity distribution, and meta-drift.

### Slide 10 — Continual Learning & Monitoring
- **Drift-triggered**, not calendar-based, retraining loop.
- Steps: collect labelled slice -> train candidate (resume-safe) -> shadow-eval -> non-regression gate.
- Gate = no forgetting on old reference **AND** improvement on fresh drifted slice.
- On promote: **rebuild the reference window** (else the monitor alarms forever).

### Slide 11 — Ethics, Privacy & Risks
- **Centerpiece:** the agent *recommends* for a human; it **never auto-retrains or auto-acts**.
- Privacy: logs are metadata-only — no raw user text persisted.
- Licensing: AG News license unknown -> research-only flag; all detectors/accelerators permissive.
- Risks: induced (not benchmark) drift; over-trust in alarms -> mitigated by D2 gate and D5 root-cause attribution.

### Slide 12 — Takeaways & Future Work
- A battery beats any single test; an agent turns raw p-values into actionable, low-noise verdicts.
- Root-cause attribution (data_bug vs real_drift) is what makes alerts trustworthy.
- Future: streaming/online windows, supervised C2ST tuning, richer LLM incident triage, multilingual drift.
- Reproduce everything offline: `driftwatch evaluate`.
