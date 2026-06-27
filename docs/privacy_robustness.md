# Privacy & Robustness

DriftWatch monitors a deployed NLP classifier in the field, which means it touches production traffic. This document records the privacy posture (what is and is not retained) and the robustness engineering that keeps the detector battery and the agent FSM trustworthy under real-world conditions.

## Data Privacy

DriftWatch is built to reason about *distributions*, not individuals.

- **Aggregate statistics, not raw text.** Every detector consumes summary objects: per-feature moments and histograms (the 10 interpretable text features), predicted-label counts, max-softmax confidence arrays, and pooled embeddings for the MMD test. No detector requires storing the originating documents.
- **Metadata-only logging.** Monitoring calls are appended to `requests.jsonl` as metadata only — timestamp, window id, detector verdicts, severity, effect sizes (MMD-distance, PSI, JS), and the agent decision. Request text is never written to the operational log. The roll-up report (drift rate / severity / meta-drift) is derived purely from this metadata.
- **Offline brain by default.** The optional LLM incident-summary (anthropic) is **OFF by default**, falls back to a deterministic rule template, and is given only aggregate drift findings — never raw user text. It never changes a decision, so disabling it costs nothing operationally.
- **No persistence of windows.** The reference window holds embeddings/features for comparison, not identifiable records; continual learning collects an explicitly labelled slice, not a silent capture of live traffic.

## Robustness

The system is engineered to fail safe and to resist the two failure modes that kill monitoring projects: false alarms and pipeline bugs masquerading as drift.

| Concern | Mitigation |
|---|---|
| ~80% of "drift" is a pipeline bug | **D5 root-cause attribution** separates `data_bug` from `real_drift` (e.g. schema/encoding anomalies, OOV/non-ASCII spikes) and abstains on insufficient data |
| Alarm fatigue | **D2 significance gate** terminates clean windows at OK; **D4** requires *sustained* drift over K=3 windows **and** performance impact before recommending retrain |
| KS/PSI over-firing at large N | A feature drifts only on **both** corrected-KS significance (Bonferroni/BH-FDR) **and** PSI >= 0.1, decoupling the verdict from sample size |
| MMD numerics | Median-heuristic bandwidth with bf16-tolerant kernel accumulation and a 100-permutation null; guards against degenerate/zero-variance kernels |
| Missing dependencies | **Graceful degradation** to pure-numpy detectors, TF-IDF+LogReg classifier, and a deterministic HashingVectorizer embedder — full offline path |
| Tiny windows | **D1** abstains when window < `min_window=30` rather than reporting noise |

**Calibration on a no-drift control.** The evaluation deliberately includes `none`/control windows; FPR is measured *only* on these and kept near alpha (verified offline: FPR 0.0 for both full battery and single-KS baseline). This is the empirical proof that the gating above holds.

**Ethics centerpiece.** DriftWatch only ever *recommends* — it never auto-retrains or auto-acts. A human owns every consequential decision.

Run `driftwatch evaluate` for live FPR, per-drift-type recall, and detection-delay numbers.
