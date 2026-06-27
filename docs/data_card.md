# Data Card — driftwatch (P12 NLP Drift Monitoring)

driftwatch does not ship a labelled "drift benchmark" (none exists for NLP). It consumes three public Hugging Face corpora to (a) train and monitor a reference NLP classifier and (b) *induce* labelled drift windows for evaluating the detector battery and agent. All numbers below are nominal; run `driftwatch evaluate` for live figures.

## Source datasets

| ID (HF) | Role | Task | Size (approx.) | Key columns | License / flag | Usage in driftwatch |
|---|---|---|---|---|---|---|
| `fancyzhx/ag_news` | Primary reference | Topic classification, 4 classes (World, Sports, Business, Sci/Tech) | 120k train / 7.6k test | `text`, `label` | License **unknown** -> **research-only flag** | Trains the monitored classifier; supplies the reference window and `none`/control windows |
| `stanfordnlp/imdb` | Alternate reference | Binary sentiment (pos/neg) | 25k train / 25k test (+50k unlab.) | `text`, `label` | Research/academic use | Drop-in alternate monitored task (`prior_shift`/`concept` inducible the same way) |
| `cardiffnlp/tweet_eval` | Domain-shift source | Tweet classification suite (multi-config) | ~tens of k per config | `text`, `label` | Permissive (research) | Out-of-domain text for *real* covariate/semantic drift (news -> social media) |

## Induced drift windows (the evaluation substrate)

Because no canonical NLP drift benchmark exists, driftwatch *constructs* a balanced, labelled set of monitoring windows from the corpora above. Each window is tagged with a ground-truth drift type and intensity, enabling Balanced Accuracy, per-type recall, FPR, and detection-delay metrics.

| Window label | What is perturbed | Generation method |
|---|---|---|
| `none` (control) | nothing | i.i.d. resample of the reference corpus; used to hold FPR near alpha |
| `covariate_lexical` | P(X) surface form | char/case/punct/OOV injection, truncation, simple substitutions |
| `covariate_semantic` | P(X) meaning/domain | inject `cardiffnlp/tweet_eval` text into a news-trained window |
| `prior_shift` | P(Y) class mix | reweight the predicted/true label distribution away from reference |
| `concept` | P(Y\|X) mapping | relabel / swap class semantics so the same X maps to new Y |

Each non-control type is emitted at **graded intensities** so detection delay and severity routing can be measured against effect size. Generation is **seeded and deterministic** for reproducibility.

## Splits

- **Reference window**: a fixed in-distribution slice (rebuilt after any promotion in the continual-learning loop, so a fixed model does not alarm forever).
- **Monitored stream**: held-out windows the agent scores online.
- **Evaluation set**: the balanced induced-window set above (control + four drift types x intensities).

## Preprocessing

- Text is lower-cased only where the base model expects it (`distilbert-base-uncased`); tokenization is delegated to the chosen base model or to TF-IDF for the offline baseline.
- Ten interpretable text features (char_length, word_count, avg_word_length, type_token_ratio, uppercase_ratio, digit_ratio, punct_ratio, non_ascii_ratio, stopword_ratio, oov_rate) are computed per document for univariate KS+PSI drift; OOV uses the reference vocabulary.
- Semantic drift uses 384-dim embeddings (`BAAI/bge-small-en-v1.5` default, `all-MiniLM-L6-v2` fallback, deterministic `HashingVectorizer` offline). Only metadata/feature statistics are persisted to `requests.jsonl`; **raw monitored text is not logged**.

## Known limitations & ethical notes

- **Research-only**: `ag_news` license is unspecified -> the repo carries a research-only flag and does not redistribute the corpora.
- **Induced != natural drift**: synthetic windows are a controlled proxy; real-world drift may differ in shape and magnitude. Reported wins (full battery balanced-acc ~0.95 vs single-KS ~0.72; baseline blind to concept drift and prior shift) are measured on this induced set.
- **English-only** corpora; non-ASCII and multilingual inputs are treated as drift signal, not handled tasks.
- **No PII curation** beyond the upstream datasets; tweet text may contain user-generated content. driftwatch logs metadata only and never stores raw windows.
- **Decision posture**: the agent only *recommends* (collect_labels / shadow_eval / retrain) for a human; it never auto-retrains or auto-acts on these data.
