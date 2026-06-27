# Model Card — driftwatch (P12)

> **What the "model" is here.** This card documents a *system*, not a single network: a **monitored reference NLP classifier** plus the **drift-detector pipeline + monitoring agent** that watch it. Two artifacts are measured — the classifier (by macro-F1) and the detector battery (by balanced accuracy / FPR / per-drift-type recall). For live numbers run `driftwatch evaluate`.

## Model Details
- **Name / package:** `driftwatch` · **Project:** P12, NLP-in-Industry final assignment.
- **Author:** Le Dinh Minh Quan (student 23127460).
- **Reference classifier:** fine-tuned `distilbert-base-uncased` (Apache-2.0, default) on topic classification; alternates `roberta-base` (MIT), `answerdotai/ModernBERT-base`, `microsoft/deberta-v3-base` (MIT). **Offline/baseline:** TF-IDF + LogisticRegression (scikit-learn).
- **Semantic-drift embedder:** `BAAI/bge-small-en-v1.5` (MIT, 384-dim, default) / `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0, 384-dim); offline a deterministic `HashingVectorizer` embedder.
- **Detector battery:** (1) RBF-MMD permutation test on embeddings (median-heuristic bandwidth, 100 perms); (2) per-feature two-sample KS + PSI over 10 interpretable text features with Bonferroni/BH-FDR correction (a feature drifts only on **both** corrected-KS significance **and** PSI ≥ 0.1); (3) prediction/label drift via Chi-square + Jensen-Shannon + KS on max-softmax confidence; (4) concept/performance drift via Page-Hinkley on the error stream + Δ-macro-F1 when labels arrive; (5) optional classifier-two-sample-test (C2ST).
- **Agent:** deterministic FSM, decisions D1–D5 (routing, significance gate, severity, retrain-recommendation gate, root-cause attribution). Optional advisory LLM incident summary (`anthropic`, OFF by default, rule fallback) — **never changes a decision**.

## Intended Use
- **Primary:** post-deployment monitoring of a deployed NLP classifier — detect covariate, prior, and concept drift per production window; report severity; **recommend** an escalation tier (none / collect_labels / shadow_eval / retrain) to a human operator.
- **Users:** ML/MLOps engineers operating text classifiers.
- **Out of scope:** auto-retraining or any automated remediation (the agent only recommends); use as a content-quality or safety filter; non-text modalities.

## Factors
- **Drift type:** covariate (lexical / semantic), prior/label, concept. Per-type recall is reported separately because univariate baselines are blind to semantic and concept drift.
- **Window size & sample count:** abstain below `min_window = 30`; PSI gate keeps FPR controlled at any sample size.
- **Intensity / onset:** contamination 5/10/25/50 % at multiple onsets (drives detection-delay analysis).
- **Online vs offline:** behaviour and latency differ when heavy deps (torch/transformers/embedder) are unavailable and the deterministic fallbacks engage.

## Metrics
**Monitored classifier:** macro-F1 (headline), accuracy, per-class F1 — the value baked in as `reference_macro_f1`.

**Detector battery:** Balanced Accuracy = (TPR + TNR)/2 over a balanced induced drift/control set (headline); **FPR** on `none` controls (hard secondary constraint, kept near α ≤ 5 %); per-drift-type recall; detection delay (windows-to-alarm).

### Quantitative analyses (verified offline seed)
| Detector config | Balanced Acc | FPR (controls) | Semantic-drift recall | Concept-drift recall | Prior-shift recall |
|---|---|---|---|---|---|
| **Full battery** | **~0.95** | **0.0** | high (MMD catches it) | caught (PH + ΔF1) | caught (Chi²/JS) |
| Single-KS baseline | ~0.72 | 0.0 | **fails** | **0.0 (blind)** | **misses** |

The embedding-MMD arm catching **semantic covariate drift** — where length/word-count baselines barely move — is the headline win and the justification for the embedding cost. Numbers are a single verified offline seed; report ≥ 5 seeds (mean ± std) via `driftwatch evaluate`.

## Training Data & Drift Injection
- **Reference:** `fancyzhx/ag_news` (4 topics: World/Sports/Business/Sci-Tech; license **unknown → research-only flag**). Sentiment alt `stanfordnlp/imdb`; real covariate-shift corpus `cardiffnlp/tweet_eval`.
- **No canonical NLP drift benchmark exists** → we **induce** labelled windows `(is_drift, drift_type, intensity, onset)`: `none`/control (FPR probe), `covariate_lexical`, `covariate_semantic`, `prior_shift`, `concept`, at graded intensities, balanced against controls. Thresholds are frozen on a dev split before reporting on test (no leakage).

## Ethical Considerations
- **Human-in-the-loop by design.** The system **recommends for a human and never auto-retrains or auto-acts** — the ethics centerpiece.
- **Alarm-fatigue defence:** the significance × severity × sustained-ness × performance-impact gate avoids p-value-only alerts.
- **Root-cause honesty:** ~80 % of drift alerts are pipeline bugs, so D5 distinguishes `data_bug` vs `real_drift` and abstains on insufficient data.
- **Privacy:** production windows are logged **metadata-only** to `requests.jsonl` (no raw user text retained by default).

## Caveats & Recommendations
- Detectors are validated on **induced** drift, not a real production stream; calibrate every threshold (α, λ, PSI cutoff, severity bands) on no-drift controls before trusting TPR/delay.
- AG News license is unknown → **research use only**; flagged in README.
- Reference-window choice governs sensitivity; after a promoted retrain the reference window **must** be rebuilt or the monitor alarms forever.
- Concept drift is only detectable once labels (or error signal) arrive; confidence drop is the cheapest early proxy.
- Re-run `driftwatch evaluate` on your own data — the figures above are seed-specific.
