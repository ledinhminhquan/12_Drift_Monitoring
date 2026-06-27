# Colab Guide — training driftwatch on an H100 (auto-adapts A100/L4/T4)

This guide walks through running `Drift_Monitoring_Colab_Training_H100_AUTOPILOT.ipynb`
end-to-end. You upload the repo, set a few controls, and press **Run all**.

## 0. What gets trained
- **The monitored reference classifier** — a transformer topic classifier on AG-News
  (`distilbert-base-uncased` by default). This is the production model whose drift we watch.
- **The reference-window baseline artifact** — the cached "what normal looks like"
  snapshot (predicted-label distribution, confidences, vocabulary, per-feature columns,
  reference macro-F1). Built automatically after training.
- The **drift detectors are not trained** — they are statistical (MMD, KS, PSI, Chi-square,
  Page-Hinkley); the embedder is pretrained (`BAAI/bge-small-en-v1.5`). The notebook
  *evaluates* the detector battery on induced drift windows.

## 1. Put the repo where Colab can see it (pick ONE)
**Option A — GitHub (recommended).** Push this folder to a public repo, e.g.
`https://github.com/<you>/driftwatch`. In cell 0 set `GIT_REPO_URL` to it.

**Option B — Google Drive.** Upload the whole `12_Drift_Monitoring/` folder to
`MyDrive/driftwatch/driftwatch` (so the repo root is `.../driftwatch/driftwatch`).
Leave `GIT_REPO_URL` as the placeholder; the notebook copies it from Drive.

Recommended Drive layout:
```
MyDrive/driftwatch/
├── driftwatch/            <- the repo (this folder), if using Option B
└── artifacts/             <- created automatically; models + reference window + reports persist here
```

## 2. Runtime
`Runtime -> Change runtime type -> GPU`. H100 is ideal but **not required** — the
notebook auto-profiles batch/precision for **H100 / A100 / L4 / T4** (cell 6). If H100
is unavailable, A100/L4/T4 all work; only training speed changes.

## 3. Controls (cell 0)
- `REF_BASE` — the monitored model base (distilbert default; roberta-base / ModernBERT /
  deberta-v3 for more accuracy).
- `DATASET` — `fancyzhx/ag_news` (4 topics) or `stanfordnlp/imdb` (set `NUM_LABELS=2`).
- `EMBEDDER` — `BAAI/bge-small-en-v1.5` (default) for semantic-drift detection.
- `MAX_TRAIN_SAMPLES`, `EPOCHS` — training budget.
- `HF_TOKEN` — only needed for gated/private repos (these datasets are public).

## 4. Run all
`Runtime -> Run all`. The **autopilot** (cell 9) does everything: train baseline +
reference classifier -> build reference window -> evaluate detectors -> calibrate alpha
-> analysis -> **report.pdf + slides.pptx + grading + submission_bundle.zip**.

**Resume-safe:** if Colab disconnects, just run cell 9 again — training resumes from the
last checkpoint (artifacts live on Drive).

## 5. Read the results (cell 11)
Look for, in the eval summary:
- `full_balanced_accuracy` **>** `baseline_balanced_accuracy` (the full battery wins),
- `full_fpr` near **0.05** (low false-alarm rate),
- per-type recall: the **full battery catches `covariate_semantic`** drift (embedding-MMD)
  that the single-KS baseline misses, and the **performance signal catches `concept`** drift.

## 6. Test the trained monitor (cell 12)
Cell 12 monitors a social-media window against the news-trained reference (should report
**covariate/semantic drift**, severity, and a recommended action) and classifies a sample
headline with the trained model.

## 7. Deliverables (cell 13)
`report.pdf`, `slides.pptx`, and `submission_bundle.zip` under
`artifacts/submission/submission-<stamp>/` (on Drive). Download them for submission.

## Troubleshooting
- **"Set GIT_REPO_URL..."** — neither a repo URL nor a Drive copy was found; do step 1.
- **bf16 errors on T4** — Turing has no bf16; cell 6 falls back to fp16 automatically.
- **OOM** — lower `MAX_TRAIN_SAMPLES` or pick a smaller `REF_BASE` (distilbert).
- **Slow MMD** — it is permutation-based; the 384-dim small embedder keeps it cheap on every GPU.
- **No internet (datasets fail)** — the pipeline still runs on the offline seed; for the real
  run keep internet on so AG-News / tweet_eval download.
