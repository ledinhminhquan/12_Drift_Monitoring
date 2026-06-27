# Model Selection & Optimization

DriftWatch is a *monitoring* system, so model choice splits into two axes: the **monitored reference classifier** (the thing whose drift we watch) and the **drift instruments** (embedder, C2ST discriminator). Both prioritize permissive licensing, deterministic offline fallbacks, and 384-dim compactness so drift math stays cheap.

## Monitored reference classifier

The reference classifier is a trainable topic model on `fancyzhx/ag_news` (4 topics). It is the *subject* of monitoring, not the product — DriftWatch never auto-retrains it. We report it by **macro-F1**.

| Model | License | Role | Why |
|---|---|---|---|
| `distilbert-base-uncased` | Apache-2.0 | **Default** | Fast, small, strong AG News macro-F1; safe license |
| `roberta-base` | MIT | Alternative | Higher ceiling when accuracy matters more than latency |
| `answerdotai/ModernBERT-base` | Apache-2.0 | Alternative | Long-context, modern pretraining |
| `microsoft/deberta-v3-base` | MIT | Alternative | Best quality, heavier |
| TF-IDF + LogReg (sklearn) | BSD | **Baseline / offline fallback** | Zero heavy deps; always-available reference so the pipeline runs with only numpy/scikit-learn |

The TF-IDF baseline is not a toy: it guarantees DriftWatch is fully functional offline and gives drift detectors a real, deterministic classifier to monitor when transformers are unavailable.

## Embedder (semantic drift instrument)

The embedder powers the RBF-MMD permutation test (covariate/semantic drift). We require small, 384-dim vectors for fast median-heuristic MMD.

| Embedder | License | Dim | Role |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | MIT | 384 | **Default** — strong retrieval-grade semantics |
| `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 | 384 | Fallback — ubiquitous, robust |
| sklearn `HashingVectorizer` (deterministic) | BSD | configurable | **Offline** — no downloads, reproducible, keeps semantic-MMD arm alive |

## C2ST discriminator

The optional Classifier-Two-Sample-Test trains a lightweight discriminator (sklearn LogReg over embeddings) to separate reference vs. current windows; test accuracy above chance signals drift. We deliberately keep it linear and sklearn-based: it must be cheap, deterministic, and never the headline detector — MMD and the KS/PSI battery remain primary.

## GPU profile table (reference-classifier training)

DriftWatch auto-selects batch size and precision from detected hardware:

| GPU | Precision | Per-device batch | Notes |
|---|---|---|---|
| H100 | bf16 + tf32 | 64 | Max throughput |
| A100 | bf16 + tf32 | 32 | Standard cloud profile |
| L4 | bf16 | 16 | Cost-efficient |
| T4 | fp16 | 8 | Colab / legacy; no bf16 |
| CPU | fp32 | 8 | Falls back to TF-IDF baseline |

## HF Trainer settings

- **Precision:** `bf16=True` + `tf32=True` on Ampere+; `fp16` on T4.
- **Selection metric:** `metric_for_best_model="macro_f1"`, `load_best_model_at_end=True`, `greater_is_better=True` — never raw accuracy, to stay robust to label-prior shift.
- **Resume-safe:** checkpointing on, `resume_from_checkpoint` honored so continual-learning retrains survive interruption (the continual loop trains resume-safe candidates before shadow-eval).
- **Determinism:** fixed seeds, pinned tokenizer; eval each epoch.

For live numbers run `driftwatch evaluate`. License note: AG News license is unknown -> reference-classifier weights are flagged **research-only**.
