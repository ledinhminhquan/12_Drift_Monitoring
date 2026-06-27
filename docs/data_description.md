# Data Description

`driftwatch` (P12) does not learn a single task — it monitors one. The data layer therefore serves two jobs: (1) provide a real NLP corpus to train and evaluate the **monitored reference classifier**, and (2) act as the raw material for a **drift-injection engine** that manufactures labelled drift windows, because no canonical NLP drift benchmark exists. All datasets are pulled lazily; the package runs fully offline with synthetic stand-ins when the Hub is unavailable.

## 1. Reference task dataset — `fancyzhx/ag_news`

| Field | Value |
|---|---|
| id / config | `fancyzhx/ag_news` / `default` |
| task | 4-class topic classification |
| columns | `text` (string), `label` (ClassLabel: World, Sports, Business, Sci/Tech) |
| splits | train 120,000 / test 7,600 (balanced) |
| license | **unknown** — flagged research-only in README |

Chosen as PRIMARY because four balanced topic classes make both covariate **and** prior/label shift trivial to induce by class reweighting, and the short clean headlines train a `distilbert-base-uncased` monitored model in minutes. The bare id `ag_news` resolves to the same data; we pin the namespaced id. `SetFit/ag_news` is a convenience mirror with a `label_text` column but **no license tag** — avoid.

## 2. Sentiment alternative — `stanfordnlp/imdb`

| Field | Value |
|---|---|
| id / config | `stanfordnlp/imdb` / `plain_text` |
| task | binary sentiment (neg / pos) |
| splits | train 25,000 / test 25,000 / unsupervised 50,000 |
| license | **other** — verify terms before commercial use |

A self-contained binary track with long reviews, ideal for length-based corruption drift. The fully license-clean swaps are `fancyzhx/amazon_polarity` (Apache-2.0) for sentiment and `fancyzhx/dbpedia_14` (CC-BY-SA-3.0) for topic.

## 3. Domain-shift corpus — `cardiffnlp/tweet_eval`

| Field | Value |
|---|---|
| id / config | `cardiffnlp/tweet_eval` / `sentiment` |
| columns | `text` (string), `label` (3-class: negative / neutral / positive) |
| splits | train 45,615 / val 2,000 / test 12,284 |
| license | **unknown** — flagged |

Tweets share the sentiment task but carry a genuinely different register (slang, hashtags, @mentions, emoji, short length), giving **real, non-synthetic covariate drift** instead of injected corruption. Label-space caveat: against a 2-class reference, drop `neutral` or map {pos→pos, neg→neg} and document it. For the topic track, `fancyzhx/dbpedia_14` text fed through the AG News model is the encyclopedic-register covariate probe.

## 4. License flags

`fancyzhx/ag_news`, `cardiffnlp/tweet_eval` → **unknown**; `stanfordnlp/imdb` → **other**; `SetFit/ag_news` → **no tag**. All flagged in the repo README; demo-acceptable, research-only. Permissive escape hatches: `amazon_polarity` (Apache-2.0), `dbpedia_14` (CC-BY-SA-3.0).

## 5. Drift-injection plan (the data engine)

From a held-out reference pool we synthesise labelled windows of size `W` (default 1024), each tagged `(is_drift, drift_type, intensity, onset)`. Every drift type is generated at **graded contamination intensities (5 / 10 / 25 / 50 %)** and multiple onset points (to measure detection delay), balanced against an equal number of `none` controls.

| Drift type | How induced on `ag_news` | Should fire |
|---|---|---|
| **none** (control) | i.i.d. bootstrap resample (both windows same dist) | nothing — the FPR probe |
| **covariate_lexical** | condition on surface feature (top-quartile length, ALL-CAPS, digits/tickers); typos, slang, OOV | KS + PSI on text features |
| **covariate_semantic** | mix in a different topic/domain (`dbpedia_14` text or another AG class) | embedding **MMD** (length/word-count miss it) — the headline win |
| **prior_shift** | reskew class priors, e.g. 25/25/25/25 → 70% Business + 10% each | Chi² / PSI / JS on predicted-label histogram |
| **concept** | remap the concept in CURRENT (swap Business↔Sci/Tech, merge Sci/Tech→Business); text looks similar, accuracy collapses | performance/error drift (Page-Hinkley, ΔF1); input-only arms blind by design |

This single module (`src/driftwatch/data/`) feeds both the dashboard demo and the §6 evaluation benchmark — same generator, no drift between demo and metrics.

## 6. Offline seed

A deterministic seeded run (no Hub, HashingVectorizer embedder) produces a balanced labelled window set on which the full detector battery reaches **balanced accuracy ~0.95** vs a single-KS baseline **~0.72** (both at FPR 0.0), with the baseline blind to concept and prior shift. This is the reproducibility floor; for live numbers on your hardware run `driftwatch evaluate`.
