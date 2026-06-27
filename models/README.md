# models/

Trained artifacts live here (and under `DRIFTWATCH_MODEL_DIR`) and are **git-ignored** —
nothing large is committed.

- `reference_classifier/<version>/` — the fine-tuned monitored model (HF format) +
  `model_meta.json`; `reference_classifier/latest` points at the newest version.
- `reference_classifier/tfidf_logreg.joblib` — the TF-IDF + LogReg baseline / offline fallback.

The reference-window baseline artifact (the monitor's "what normal looks like") is written
to `DRIFTWATCH_REFERENCE_DIR` (default `artifacts/reference/reference_window.json`) by
`driftwatch build-reference`.

Rebuild everything with:
```bash
driftwatch train-baseline        # TF-IDF baseline (no GPU)
driftwatch train-reference       # fine-tune the transformer (GPU) + build the reference window
```
