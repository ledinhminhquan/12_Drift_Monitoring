# P12 — Model Drift Detection & Monitoring System for NLP

**Package:** `driftwatch` · **Folder:** `D:\NLP Industry Projects\12_Model_Drift_Detection\`
**Document:** `docs/DESIGN_BRIEF.md` (synthesized from verified research Reports A–E)
**Status:** design brief — drives the production repo + H100 Colab notebook build.

> Scope note on sourcing: Every HF id, license, column set, split size, and embedding dimension below is taken verbatim from the verified research (Reports A & B, both authenticated as `ledinhminhquan`, ids resolved live and configs/licenses read from the Hub viewer / raw `config.json`). Method formulas, defaults, and library APIs come from Reports C & D. Deployment/training/eval come from Report E. Where a fact was **not** verified, it is explicitly flagged **(NOT VERIFIED)**. Non-commercial / unknown / "other" licenses are flagged inline with ⚠️.

---

## 0. The exemplar template (reuse contract)

This project mirrors the established P02 exemplar and reuses P03–P11 leaf modules heavily (per memory + the assignment plan: *"P12 … REUSE the monitoring/drift_report from P03/P04/P09/P10/P11 HEAVILY"*).

**Repo layout** (`src/driftwatch/`): `config.py, cli.py, logging_utils.py, data/, models/, training/, agent/, api/, analysis/, autoreport/, monitoring/, automation/, grading/` + `configs/*.yaml` + `data/` (download scripts only) + `models/` & `artifacts/` (gitignored) + `tests/` (CPU-only via graceful fallbacks) + `docs/` (14 md files) + `notebooks/` (H100 autopilot ipynb + COLAB_GUIDE.md) + `app/` (Gradio) + `deploy/` (HF Space) + `sample_data/` + Dockerfile + docker-compose + Makefile + pyproject.toml + requirements.txt + requirements_colab.txt + `.github/workflows/ci.yml` + README.

**Design invariants** (carry over unchanged):
- `config.py`: dataclasses + YAML loader; paths from env (`DRIFTWATCH_ARTIFACTS_DIR/_MODEL_DIR/_RUN_DIR`, `HF_HOME`); unknown-key tolerant.
- Heavy deps (torch/transformers/sentence-transformers/datasets/matplotlib/alibi-detect/evidently/river/nannyml) imported **lazily inside functions** → package import + tests run with only core deps. Graceful degradation everywhere.
- Agent = deterministic FSM; tools have uniform `run() -> dict`, never raise past the orchestrator, every decision writes a `ToolTrace`. Optional LLM brain (`anthropic`), validates + falls back to rules, **OFF by default**.
- `cli.py` = single argparse entrypoint; console_script `driftwatch = driftwatch.cli:main`.
- One-button `autopilot`: train → build-reference-artifact → eval-detectors → benchmark (baseline vs battery) → error/severity analysis → report.pdf + slides.pptx + grading checklist + zip.
- Logs to **stderr** (stdout stays pipeable JSON).
- H100 notebook: Controls cell with `#@param`, GPU auto-profile (H100/A100/L4/T4 → batch+precision, effective batch held constant), Drive-persisted artifacts + HF cache, resume-safe via `get_last_checkpoint`, Colab-safe install (never reinstall torch; `pip install -e . --no-deps`), built by a Python generator for valid JSON.

---

## 1. Problem & Scope

### 1.1 What this system is
**driftwatch** is a post-deployment **model-drift detection & monitoring system for NLP**. It answers the operational question: *"Is the data flowing into my deployed NLP model still the data it was trained for, and is the model still good?"* — and, when not, *why*, *how bad*, and *what to do*.

Unlike a single-model project, the deliverable is an **MLOps/monitoring system** with three coupled parts (this is the "model angle" the assignment requires):

1. **A trainable reference NLP classifier** — the *monitored model*. We fine-tune a real text classifier (Section 3) on a PRIMARY dataset (Section 2). Its training distribution defines the **reference window**, and its predictions/confidence are themselves drift signals. Drift is always measured *relative to this model's reference*.
2. **The drift detector battery** — the technical core (Section 4): embedding MMD, univariate KS/Chi-square/PSI, prediction/confidence drift, concept drift (Page–Hinkley/ADWIN), performance degradation, and a classifier-two-sample test (C2ST), with multiple-testing correction and effect-size-based severity.
3. **The monitoring agent** — a deterministic FSM (Section 5, decisions D1–D5) that routes detectors, gates on significance × severity × sustained-ness × performance impact, attributes root cause (real drift vs data-pipeline bug vs insufficient data), and recommends an escalation tier — never auto-acting. Optional advisory LLM brain (OFF by default).

### 1.2 Drift taxonomy (the framing — Report D, Chip Huyen DMLS Ch. 8)
Decompose the joint `P(X, Y) = P(Y|X)·P(X) = P(X|Y)·P(Y)`:

| Shift | What changes | What's stable | NLP example | Primary detector arm |
|---|---|---|---|---|
| **Covariate / feature shift** | `P(X)` (input distribution) | `P(Y\|X)` | New slang/topics/longer inputs; embedding distribution moves | Embedding MMD + univariate KS/PSI on text features |
| **Label / prior shift** | `P(Y)` (output prior) | `P(X\|Y)` | Class balance shifts (more of one true class) | Prediction-distribution Chi²/PSI |
| **Concept drift / posterior shift** | `P(Y\|X)` (input→output mapping) | `P(X)` | Same text now means something different; correct label for identical input changes | Performance/error stream (Page–Hinkley/ADWIN), confidence drop as proxy |
| **Label-schema change** | new classes / output range | — | A new category appears in production | Schema/abstain (D5) |

**Temporal patterns:** sudden (event-driven), gradual (language/culture drift), cyclic/seasonal. The **reference window choice** governs what registers as drift (short = fast detection + cyclic false positives; long/cumulative = masks sudden spikes).

**Detection-signal priority** (Report D): best signal is **accuracy-related metrics when labels exist**; otherwise monitor **predictions** (low-dim, immediate) → then **features** → then **raw inputs** (hardest). Two-sample tests: **reduce dimensionality first** (embeddings → UAE/PCA), because **KS is 1-D only and prone to false positives** and **MMD is multivariate but heavier**.

**Two hard operational truths the agent must encode:**
- **~80% of "drift" alerts are actually internal bugs** (pipeline/feature-extraction/schema), not real distribution change → D5 root-cause + abstain.
- **A statistically-significant shift is only a problem if performance degrades** → the agent gates on *significance × severity × sustained-ness × performance impact*, not p-value alone (alarm-fatigue defense).

### 1.3 In scope / out of scope
**In scope:** offline (batch, per-window) drift detection on text; prediction/confidence drift; concept/performance drift when labels (or label-free estimates) are available; the deterministic agent; FastAPI serving + Gradio dashboard; a labeled drift-induction benchmark to evaluate the detectors themselves; the drift-triggered continual-learning loop.
**Out of scope:** auto-executing retraining (agent only *recommends*); building a new pretrained encoder; a canonical real-world drift dataset (none exists — see §2.4).

---

## 2. Datasets

> All ids verified live on the HF Hub (Report A). **No canonical, maintained distribution-shift NLP classification benchmark exists on the Hub** — only tiny (n<1K, near-zero-download) niche/synthetic repos (e.g. the `ClarusC64/*` clinical series). **Conclusion (verified): induce drift synthetically** from the clean datasets below.

### 2.1 PRIMARY reference dataset — `fancyzhx/ag_news`
- **id:** `fancyzhx/ag_news` · **config:** `default`
- **columns:** `text` (string), `label` (ClassLabel: 4 topics = {World, Sports, Business, Sci/Tech})
- **splits:** train **120,000** / test **7,600**
- **license:** ⚠️ **unknown** (de-facto research-permissive; AG News original terms allow non-commercial research). **Flag in README.**
- **Why PRIMARY:** 4 balanced topic classes make covariate **and** prior/label shift trivial to induce by reweighting classes; clean short headlines; huge adoption (~3.6M downloads). The most ergonomic primary for a 4-class drift demo.
- **Convenience mirror:** `SetFit/ag_news` (config `default`; cols `text`, `label` int64, `label_text` string; train 120,000 / test 7,600) — ⚠️ **no license tag at all**. Use only if you want `label_text` out of the box.
- **Canonical bare id:** `ag_news` resolves and serves the same data → use the namespaced `fancyzhx/ag_news` explicitly.

### 2.2 SECONDARY / alternative reference (sentiment track)
- **`fancyzhx/amazon_polarity`** — **best license.** config `amazon_polarity`; cols `label` (ClassLabel {negative, positive}), `title` (string), `content` (string); train **3,600,000** / test **400,000**; license **apache-2.0** (the only clearly permissive sentiment option). Use a subset.
- **`stanfordnlp/imdb`** — config `plain_text`; cols `text` (string), `label` (ClassLabel {neg, pos}); train 25,000 / test 25,000 / unsupervised 50,000; license ⚠️ **"other"** (verify terms before commercial use). Convenient self-contained binary sentiment with long reviews (length-based corruption drift is easy here).
- **`cornell-movie-review-data/rotten_tomatoes`** — config `default`; cols `text`, `label` {neg, pos}; train 8,530 / val 1,066 / test 1,066; license ⚠️ **unknown**; small.
- **`Yelp/yelp_review_full`** — config `yelp_review_full`; cols `label` {1–5 stars}, `text`; train 650,000 / test 50,000; license ⚠️ **"other"**. 5-class ordinal.
- **Avoid as the monitored model's eval source: `stanfordnlp/sst2`** — config `default`; cols `idx` (int32), `sentence` (string), `label` (ClassLabel {negative, positive}); train 67,349 / val 872 / test 1,821; license ⚠️ **unknown**. Its **test labels are hidden (−1, GLUE)** → use `train`/`validation` only.

### 2.3 DOMAIN-SHIFT corpus for REAL (non-synthetic) covariate drift
- **`cardiffnlp/tweet_eval`** (config **`sentiment`**) — cols `text` (string), `label` (ClassLabel); `sentiment` config = 3-class (negative/neutral/positive), train **45,615** / val **2,000** / test **12,284**; license ⚠️ **unknown**. Configs available: `emoji, emotion, hate, irony, offensive, sentiment, stance_abortion, stance_atheism, stance_climate, stance_feminist, stance_hillary`.
  - **Why:** pairs naturally with a sentiment reference model (IMDB/Amazon/SST-2). Same task, genuinely different register (tweets: slang, hashtags, @mentions, emoji, short) → **real covariate drift**, not synthetic. **Label-space mismatch caveat:** 3-class tweets vs 2-class reference → for binary models drop `neutral` or map {pos→pos, neg→neg}.
- **`fancyzhx/dbpedia_14`** (TOPIC track, cleanest license) — config `dbpedia_14`; cols `label` (ClassLabel, 14 ontology classes), `title` (string), `content` (string); train **560,000** / test **70,000**; license **cc-by-sa-3.0** (share-alike, permissive). Train on `fancyzhx/ag_news` (news headlines) and feed only `dbpedia_14` **text** (encyclopedic Wikipedia register) through the AG News model as the shifted "current" window → real input-distribution drift in embeddings/confidence (true labels not comparable; this is a covariate-only probe).

### 2.4 License summary & cleanest fully-permissive option
- **Permissive (safe):** `fancyzhx/amazon_polarity` (apache-2.0), `fancyzhx/dbpedia_14` (cc-by-sa-3.0 share-alike).
- ⚠️ **Flagged "unknown":** `fancyzhx/ag_news`, `ag_news`, `stanfordnlp/sst2`, `cornell-movie-review-data/rotten_tomatoes`, `cardiffnlp/tweet_eval`. **No license tag at all:** `SetFit/ag_news`.
- ⚠️ **Flagged "other":** `stanfordnlp/imdb`, `Yelp/yelp_review_full`.
- **Cleanest fully-license-clean P12:** topic pairing `fancyzhx/dbpedia_14` (primary, cc-by-sa-3.0) + sentiment `fancyzhx/amazon_polarity` (apache-2.0). AG News remains the **most ergonomic** primary for a demo despite its unknown license — README must flag it.

### 2.5 DRIFT-INJECTION plan (the data engine — verified from Report A §"3 concrete ways" + bonus)
From the held-out reference pool we synthesize labeled `(window, is_drift, drift_type, intensity, onset)` tuples. Each drift type is generated at **graded intensities** (contamination 5 / 10 / 25 / 50 %) and at **multiple onset points** in a stream (to measure detection delay). An equal number of **`none` control** windows is generated.

| Drift class | How induced (on PRIMARY `fancyzhx/ag_news`, generalizes to any text set) | Stable / what should fire |
|---|---|---|
| **`none` (control)** | Bootstrap-resample the reference i.i.d. (both windows from same dist) | Nothing — the **FPR probe** |
| **Covariate shift** | Reference = uniform 4-class sample. Current = sample conditioned on a surface feature (keep only top-quartile-length headlines; or filter by digits/tickers, ALL-CAPS, source punctuation). Same 4-class balance, `P(text)` moves. | Embedding MMD / KS on embedding dims / C2ST fire; accuracy may stay flat |
| **`covariate_semantic`** | Mix in a **different topic/domain** (swap in `dbpedia_14` text, or another AG class) | **Embedding MMD** (KS on length/word-count often misses) — the headline win |
| **Label / prior shift** | Resample CURRENT to a skewed prior, e.g. ref 25/25/25/25 → current **70% Business + 10% each** {World, Sports, Sci/Tech} | Predicted-label histogram shift (PSI, Chi² on predicted classes, BBSE) |
| **Concept drift (relabel)** | Remap the decision concept in CURRENT: merge Sci/Tech→Business (3-class concept) or swap Business↔Sci/Tech label mapping. Input text looks similar, true accuracy collapses. | **Performance/error drift (Δacc/ΔF1)** catches it; input-only detectors blind by design |
| **Corruption drift (bonus)** | Inject char-level typos (keyboard-adjacent swaps), truncate to first N tokens, lowercase+strip punctuation, token shuffling; tunable severity → clean detector ROC | KS/PSI on text features; embedding MMD at high severity |

Window size `W` = production window size (default **1024**). The induction module lives in `src/driftwatch/data/` and is the single source for both the dashboard demo and the §6 evaluation benchmark.

---

## 3. Models

> All 8 ids verified to resolve (Report B); embedding dims / hidden sizes read from each model's `config.json`. **All model licenses are permissive (MIT or Apache-2.0) — no NC/unknown flags.**

### 3.1 Reference classifier base (the monitored model — fine-tune one)

| Exact id (canonical) | License | Params | hidden | max_seq | Notes |
|---|---|---|---|---|---|
| **`distilbert-base-uncased`** (`distilbert/distilbert-base-uncased`) — **DEFAULT** | **Apache-2.0** | 67.0M | 768 | 512 | Fastest to fine-tune, smallest; ideal monitored model; cheap to retrain across drift experiments |
| `roberta-base` (`FacebookAI/roberta-base`) — **fallback / accuracy upgrade** | **MIT** | 124.7M | 768 | 512 | Stronger baseline, still T4-trivial |
| `answerdotai/ModernBERT-base` — **modern / long-context** | **Apache-2.0** | 149.7M | 768 | **8192** | Long context for long windows; flash-attn2 + unpadding on Ampere+; on T4 falls back to SDPA |
| `microsoft/deberta-v3-base` — top accuracy only | **MIT** | ~184M (12 layers × 768; large 128k-SPM vocab embedding) | 768 | 512 | Best accuracy; heaviest tokenizer setup (needs `sentencepiece`/`tiktoken`, historically no fast Rust tokenizer); slower throughput |

**Recommendation:** **Default `distilbert-base-uncased`** (Apache-2.0). Fallback `roberta-base` (MIT). Long-context option `answerdotai/ModernBERT-base`. DeBERTa-v3 only if top accuracy justifies tokenizer/throughput overhead.

### 3.2 Sentence embedder (for embedding-drift: embed windows → MMD / C2ST)

| Exact id | License | **Embed dim** | max_seq | Params | Role |
|---|---|---|---|---|---|
| **`BAAI/bge-small-en-v1.5`** — **DEFAULT** | **MIT** | **384** | 512 | 33.4M | Best small-model semantic quality of the four; 384-dim keeps kernel/MMD cheap & stable |
| `sentence-transformers/all-MiniLM-L6-v2` — **fallback A (min latency)** | **Apache-2.0** | **384** | 512 (model truncates to 256) | 22.7M | Smallest/fastest, ubiquitous (3B+ downloads) |
| `BAAI/bge-base-en-v1.5` — **fallback B (quality)** | **MIT** | **768** | 512 | 109.5M | Higher-fidelity embeddings when you can afford 2× dim |
| `thenlper/gte-small` — alternative | **MIT** | **384** | 512 | 33.4M | Fine, but bge-small generally edges it |

**Recommendation:** **Default `BAAI/bge-small-en-v1.5`** (MIT, 384-dim). Fallbacks as listed. (Note: the monitored DistilBERT's own pooled/`[CLS]` hidden state can also serve as an "internal-representation" featurizer.)

### 3.3 C2ST / ClassifierDrift — no extra model
**Verified design (Report B §3):** No dedicated pretrained C2ST model is needed. Reuse the same sentence embedder (bge-small / MiniLM) to featurize both windows, then train a **lightweight discriminator** (logistic regression or a small 1–2-layer MLP head) to separate reference vs current; test accuracy/AUC > 0.5 ⇒ drift. This is exactly how `alibi-detect`'s `ClassifierDrift`/`MMDDrift` and `torchdrift` work (embedding/featurizer + small head). **No extra model id to download.**

### 3.4 GPU profile table (auto-adapt by detected device — Report E §2.3)
Detect via `torch.cuda.get_device_name()`; pick the row. Targets the reference-classifier fine-tune (DistilBERT-class default; scale batch down for larger bases). Keep **effective batch ≈ 64** across tiers via grad-accum so the LR schedule transfers.

| GPU | VRAM | Precision | Train batch/device | Grad accum (eff. ~64) | Max seq | TF32 | grad ckpt | Embedding inf. batch | Notes |
|---|---|---|---|---|---|---|---|---|---|
| **H100 80GB** | 80 GB | **bf16** | 64 | 1 | 256 | on | off | 1024 | Default. Flash-Attn2; `torch.compile` optional |
| **A100 40/80GB** | 40–80 GB | **bf16** | 32 (40GB) / 64 (80GB) | 2 / 1 | 256 | on | off | 512–1024 | Same code path as H100 |
| **L4** | 24 GB | bf16 | 16 | 4 | 256 | on | optional | 256 | Ada bf16; throughput-bound |
| **T4** | 16 GB | **fp16** (no bf16) | 8 | 8 | 192 | **off** (Turing) | **on** | 128 | fp16 + loss scaling; reduce seq len; expect slow; ModernBERT → SDPA fallback |

**Auto-adapt rule:** `bf16 = torch.cuda.is_bf16_supported()`, else `fp16=True`; `tf32` on Ampere+ only. **Prefer bf16 over fp16 on A100/H100 for numerical stability of the MMD/kernel statistics.** Embedding-drift is embedding-throughput-bound; the 384-dim small embedders keep forward pass + kernel computation cheap on every tier (saturate H100, full speed on T4).

---

## 4. The Drift Detector Battery (the core)

> Each detector is specified precisely enough for a from-scratch numpy/scipy/sklearn implementation (the offline fallback) **and** mapped to its optional library accelerator. **Global defaults:** `p_val/α = 0.05`; MMD/LSDD `n_permutations = 100`, embeddings reduced to **~32 dims** (PCA/UAE), median-heuristic σ frozen on reference; PSI `B=10` quantile bins, `ε=1e-6`, thresholds 0.1/0.25; multiple-testing = **BH FDR at 0.05**; PH `δ=0.005, λ=50, min_instances=30`; ADWIN `δ=0.002`; C2ST = logistic regression, 5-fold, alarm at AUC ≳ 0.55 with p<0.05. **Calibrate every threshold on a no-drift bootstrap control first (§6).**

### 4.1 Embedding / multivariate drift — MMD (RBF) + permutation test
**Setup:** text → embeddings (SBERT / mean-pooled transformer) → optional PCA/UAE to **~32 dims** to keep MMD cheap. Reference `X` (n×d), current `Y` (m×d).

**RBF kernel:** `k(a,b) = exp(−||a−b||² / (2σ²))` (alibi-detect convention; some texts use `γ = 1/(2σ²)` — be consistent).

**Unbiased MMD² estimator** (excludes the diagonal — the alibi-detect default):
```
MMD²_u = 1/(n(n−1)) Σ_{i≠j} k(x_i,x_j)
       + 1/(m(m−1)) Σ_{i≠j} k(y_i,y_j)
       − 2/(nm)      Σ_{i,j}  k(x_i,y_j)
```
(Biased variant uses 1/n²,1/m² and keeps the diagonal; the unbiased estimate can go slightly negative — expected.)

**Median-heuristic bandwidth:** pool `Z = [X;Y]`, compute pairwise **squared** Euclidean distances, take the median, then `σ = sqrt( median(||z_i − z_j||²) / 2 )` (i.e. `σ² = median_sq_dist / 2`). **Compute once on reference and freeze.** (Document whether you use median of distances vs squared distances — pick one. alibi-detect configures σ from the median of pairwise distances when `configure_kernel_from_x_ref=True`.)

**Permutation test for the p-value:**
1. `t_obs = MMD²_u(X,Y)`.
2. Pool `Z` (N=n+m). For `b=1..B`: shuffle Z, split into sizes n, m, recompute `t_b = MMD²_u(split_a, split_b)`.
3. `p = (1 + #{ t_b ≥ t_obs }) / (B + 1)`. Drift if `p < p_val`. (Add-one smoothing keeps p>0.)
   **Defaults:** `B = n_permutations = 100`, `p_val = 0.05`. Precompute the full N×N kernel matrix once; each permutation is index re-slicing of that matrix.

**Library API — `alibi_detect.cd.MMDDrift`:** `__init__(x_ref, backend='pytorch'|'tensorflow'|'keops', p_val=0.05, x_ref_preprocessed=False, preprocess_at_init=True, update_x_ref=None, preprocess_fn=None, kernel=GaussianRBF, sigma=None, configure_kernel_from_x_ref=False, n_permutations=100, device=None, data_type=None)`. `predict(X, return_p_val=True, return_distance=True)` → `preds['data']` = {`is_drift` 0/1, `p_val`, `threshold` (= p_val), `distance` (observed MMD²), `distance_threshold` (MMD² at the chosen null percentile)}; `preds['meta']` = name/version/backend.

**LSDD alternative — `alibi_detect.cd.LSDDDrift`:** estimates `∫(p−q)²dx`; often more sensitive than MMD; same permutation/p-value machinery and `predict()` return shape. `LSDDDrift(x_ref, backend, p_val=0.05, sigma=None, n_permutations=100, n_kernel_centers≈n_ref/20, lambda_rd_max=0.2, ...)`. Drop-in when MMD under-detects.

**NLP text pattern (Report D):** drift runs on **contextual embeddings, not raw text** — `alibi_detect.cd.{tensorflow|pytorch}.preprocess_drift` + `TransformerEmbedding` (HF) + an untrained autoencoder (UAE) for dim-reduction → feed reduced embeddings to `MMDDrift`/`KSDrift`.

### 4.2 Univariate feature drift
Per feature, compare reference vs current; correct across features (§4.5).

**KS two-sample (continuous):** `D = sup_x |F_ref(x) − F_cur(x)|`; p-value from the Kolmogorov distribution. `scipy.stats.ks_2samp(ref, cur) → (D, p)`. Drift if `p < α`. From scratch: merge+sort, step both ECDFs, max abs gap; p-value via asymptotic `Q_KS(√(nm/(n+m))·D)` series. **KS is very sensitive on large n** (tiny shifts become "significant") → on big samples prefer PSI/Wasserstein as the *decision* metric and use KS as a *flag*.

**Chi-square (categorical homogeneity):** 2×K contingency table (rows = ref/current, columns = K **shared** categories). `E_ij = (row_i·col_j)/N`; `χ² = Σ (O_ij−E_ij)²/E_ij`, df = K−1. `scipy.stats.chi2_contingency`. **Merge rare categories so every expected cell ≥ 5; map unseen current categories into an "OTHER" bucket.**

**PSI (binned numeric or categorical):** bin reference into **B=10** quantile bins (edges from reference, **reused** on current). With `p_i`, `q_i` = ref/current proportions in bin i (add `ε = 1e-6` or floor small bins):
```
PSI = Σ_i (q_i − p_i) · ln(q_i / p_i)
```
**Thresholds (conventional):** `PSI < 0.1` no significant shift · `0.1 ≤ PSI < 0.25` moderate (investigate) · `PSI ≥ 0.25` major (retrain). PSI grows with sample size and is binning-sensitive → **fix B and edges from reference**.

### 4.3 Prediction / label drift (no ground truth needed)
- **Predicted-class distribution shift:** Chi² homogeneity (§4.2) on the histogram of predicted labels (ref vs current) — quick first-pass for class-balance shift. Also report Jensen-Shannon distance + PSI on the predicted-label distribution.
- **Confidence / max-softmax shift:** per example `conf = max_k softmax_k` (or entropy, or energy `−logsumexp(logits)`); treat `conf` as a continuous feature → KS test + track mean/median. **A drop in mean max-softmax (or rise in entropy) is a label-free proxy for performance degradation** — the cheapest early warning.
- **Full softmax-vector drift:** run §4.1 MMD on the K-dim softmax vectors.

### 4.4 Concept drift & performance degradation (streaming, on a metric stream)
**Page–Hinkley (PH)** — CUSUM-style, numpy-implementable. Feed a stream `x_t` (instantaneous error 0/1, or loss). To detect an **increase** in mean:
```
mean:        x̄_t = x̄_{t−1} + (x_t − x̄_{t−1})/t       # cumulative mean
             (river uses a fading mean: μ_t = α·μ_{t−1} + (1−α)·x_t, α=0.9999)
cumulative:  m_t = m_{t−1} + (x_t − x̄_t − δ)          # δ = tolerance/magnitude allowance
min track:   M_t = min(M_{t−1}, m_t)                  # upward-shift detection
PH stat:     PH_t = m_t − M_t
alarm:       drift if PH_t > λ AND t ≥ min_instances
```
For downward shifts use `M⁺_t = max(.,.)`, `PH_t = M⁺_t − m_t`; `mode='both'` takes the max of the two. **Defaults (river):** `min_instances=30`, `delta(δ)=0.005`, `threshold(λ)=50.0`, `alpha=0.9999`, `mode='both'`. **Reset `m, M, t` after an alarm.** Maps to `river.drift.PageHinkley`.

**ADWIN (note) — `river.drift.ADWIN`:** adaptive windowing; keeps a variable-length window in an exponential-histogram of buckets, repeatedly tries every split W₀|W₁, declares change when `|mean(W₀) − mean(W₁)| > ε_cut` with Hoeffding-style `ε_cut = sqrt( (1/(2m))·ln(4/δ') )` (m = harmonic mean of the two subwindow sizes, δ' the per-test δ scaled by window length). On a cut it **drops the older subwindow (auto-forgets pre-drift data)** and exposes `estimation` = current window mean. **Defaults:** `delta=0.002, clock=32, max_buckets=5, min_window_length=5, grace_period=10`. Both PH/ADWIN expose `update(x)` → `drift_detected`.

**Binary error-stream detectors (Report D):** `river.drift.binary.{DDM, EDDM, HDDM_A, HDDM_W}` operate directly on a correct/incorrect error stream (concept drift via classifier error rate) — use when a streaming label/error signal exists.

**Sliding-window performance tracking:** fixed reference metric (validation accuracy/F1) + rolling window (last **500–1000** predictions); alert when the window metric falls a set margin (e.g. **> 2–3σ** of validation, or > X absolute points) below reference. Used when delayed labels eventually arrive.

**Label-free performance estimation (NannyML, Report D):** when labels are delayed/absent, `CBPE` (Confidence-Based Performance Estimation) estimates accuracy/F1/AUROC from prediction confidence; `DLE` for regression; `PerformanceCalculator` for realized perf once labels arrive (back-testing CBPE). **NannyML threshold concept reused for the agent's D4:** default `StandardDeviationThreshold` = mean ± **3σ** of the metric over reference chunks; alert when an analysis chunk crosses the band.

### 4.5 Multiple-testing correction across F features
- **Bonferroni (FWER):** reject feature i if `p_i < α/F`. Strict, high precision, low power.
- **Benjamini–Hochberg (FDR) — DEFAULT:** sort `p_(1)≤…≤p_(F)`; largest k with `p_(k) ≤ (k/F)·α`; reject `p_(1..k)`. Adjusted p: `p_(i)^adj = min(1, min_{j≥i} (F·p_(j)/j))`. More power; controls expected false-discovery proportion — recommended for "which features drifted" dashboards.
- API: `statsmodels.stats.multitest.multipletests(pvals, alpha=0.05, method='fdr_bh'|'bonferroni')`. (alibi-detect feature-wise detectors expose `correction='bonferroni'|'fdr'`; the agent re-aggregates so the policy is explicit & auditable.)
- **Dataset-level rollup (Evidently-style):** report the **share** of features flagged drifted; alert if the share exceeds a threshold (Evidently default ≈ 0.5 of columns).

### 4.6 Classifier two-sample test (C2ST)
1. Label `X_ref→0`, `X_cur→1`; balance (subsample the larger).
2. Stratified split (50/50 or k-fold).
3. Train a classifier (logistic regression / GBM / small MLP) on train.
4. Statistic = **held-out accuracy `t̂`** (or ROC-AUC). Under H₀ (P=Q): accuracy → 0.5, AUC → 0.5.
5. **Analytic p-value (Lopez-Paz & Oquab):** `t̂ ≈ Normal(0.5, 1/(4·n_te))`, so `z = (t̂ − 0.5)·2·√(n_te)`, one-sided `p = 1 − Φ(z)`. Drift if `p < α` and practically AUC/acc ≳ 0.55–0.6.
6. **Permutation p-value (robust, small n):** shuffle 0/1 labels B times, re-run, `p = (1 + #{t_b ≥ t̂})/(B+1)`.
- API: `alibi_detect.cd.ClassifierDrift(x_ref, model, backend, p_val=0.05, preds_type='probs', binarize_preds=False, n_folds=5 | train_size=0.75, ...)`; `predict()` → `is_drift`, `p_val`, `distance` (test accuracy/statistic), `threshold`. `SpotTheDiffDrift` is the interpretable variant (reports *which* features differ).

### 4.7 Text FEATURES to monitor (univariate streams for §4.2)
Per document, compute and track each as a feature stream:
- **char length**; **token/word count**; **avg word length** = chars/words.
- **type-token ratio (TTR)** = unique/total tokens (also track **MATTR** over fixed windows since TTR is length-sensitive).
- **OOV / unknown-token rate** = fraction of tokens not in the reference vocab / model tokenizer (key NLP drift signal — rising `[UNK]` = new vocabulary/domain).
- **subword fertility** = subword pieces / whitespace word (tokenizer stress under new domains).
- **punctuation ratio, uppercase ratio, digit ratio, whitespace ratio** (formatting/source shift, spam, all-caps).
- **stopword ratio**; **non-ASCII / emoji ratio** (language/script drift).
- **language-ID distribution** (categorical → Chi²/PSI) for language-mix shift.
- **sentence count / avg sentence length**.
- **embedding-norm / distance-to-reference-centroid** (cheap semantic-drift proxy before full MMD).

Routing: numeric ratios & counts/length → KS + PSI; categorical (lang ID) → Chi² + PSI; the embedding vector → MMD (§4.1).

### 4.8 Library-mapping cheat-sheet
| Detector | From-scratch (numpy/scipy/sklearn) | Optional accelerator |
|---|---|---|
| MMD multivariate | RBF kernel + unbiased MMD² + permutation | `alibi_detect.cd.MMDDrift` |
| LSDD | Gaussian-kernel density-diff + permutation | `alibi_detect.cd.LSDDDrift` |
| KS (continuous) | ECDF sup-gap | `scipy.stats.ks_2samp` / Evidently |
| Chi-square (categorical) | contingency χ² | `scipy.stats.chi2_contingency` / Evidently |
| PSI | binned Σ(q−p)ln(q/p) | Evidently |
| Multiple testing | BH / Bonferroni by hand | `statsmodels…multipletests` |
| Prediction/conf drift | KS on max-softmax + χ² on labels + JS | reuse above / Evidently |
| Page–Hinkley | CUSUM update eqs | `river.drift.PageHinkley` |
| ADWIN | exp-histogram + Hoeffding cut | `river.drift.ADWIN` |
| Binary-error concept drift | DDM/EDDM rules | `river.drift.binary.{DDM,EDDM,HDDM_A,HDDM_W}` |
| C2ST | sklearn classifier + Gaussian/permutation p | `alibi_detect.cd.ClassifierDrift` / `SpotTheDiffDrift` |
| Label-free performance | confidence-based estimate | `nannyml.CBPE` / `DLE` / `PerformanceCalculator` |

**Library licenses (Report D):** `alibi-detect` Apache-2.0 (LICENSE file is Apache-2.0; README uses "source-available" framing — cite Apache-2.0); `evidently` Apache-2.0; `nannyml` Apache-2.0; `river` BSD-3-Clause. All permissive.

---

## 5. The Agent — deterministic FSM (D1–D5)

**Design principle (P02 exemplar):** deterministic FSM; each tool returns a uniform `run() -> dict`, never raises past the orchestrator; every decision writes a `ToolTrace` audit entry (inputs, rule fired, outputs). The agent consumes detector outputs (alibi-detect `preds['data']`, NannyML CBPE estimates, river `drift_detected`) per monitoring **window** w.

**State flow:**
```
INGEST_WINDOW → D1 route → run detectors → D2 significance gate
  → (no drift → OK/NO_ACTION terminal)
  → (drift → ) D3 severity → D4 retrain gate → D5 root-cause/abstain
  → EMIT incident → (loop)
```

**Config defaults** (`configs/monitoring.yaml`, all overridable):
`alpha=0.05`, `correction=fdr`, `K=3` windows, `min_ref=500`, `min_window=200`, `perf_sigma=3`.

### D1 — Detector selection / routing
**Q:** Which detectors are valid for this window given available data?
**Inputs:** `labels_available` (bool), `label_delay_windows`, `feature_types`, `ref_size`, `window_size`, `pred_scores_available`.
**Rules:**
- If `ref_size < min_ref` **OR** `window_size < min_window` → route to **D5 abstain (insufficient data)**; do not run tests.
- **Covariate arm (always):** embeddings → UAE/PCA(~32d) → `MMDDrift` (multivariate) + `KSDrift`/`TabularDrift` (feature-wise, for attribution). Categorical metadata → `ChiSquareDrift`.
- **Prediction arm (always — predictions are immediate):** `KSDrift`/`ChiSquareDrift` + JS/PSI on the output-score / predicted-label distribution = proxy for label shift.
- **Concept arm if `labels_available`:** NannyML `PerformanceCalculator` (realized) + river `DDM`/`ADWIN` on the binary error stream.
- **Delayed-label arm if NOT `labels_available`:** NannyML `CBPE`/`DLE` becomes the performance signal.
- **Streaming mode:** swap offline → `OnlineMMDDrift` (ERT-configured) etc.
**Output:** `active_detectors[]`, `arms = {covariate, prediction, concept|estimated}`.

### D2 — Drift-significance gate (multiple-testing corrected)
**Q:** Is there statistically significant drift after correction?
**Inputs:** per-detector `p_val` (vectors for feature-wise), `distance`, `alpha`, `correction`.
**Rules:**
- Feature-wise detectors → apply **BH FDR** (default) / Bonferroni at `alpha` across `n_features` p-values.
- Multivariate (MMD/LSDD) → use its permutation `p_val` directly vs `alpha`.
- **Gate fires (`drift_significant=True`)** if (multivariate `p_val < alpha`) **OR** (≥1 feature survives correction) **OR** (online detector `is_drift==1`).
- Record `n_fired` (detectors with `is_drift==1`) and `frac_features_drifted`.
- **If gate does NOT fire →** terminal **OK / NO_ACTION** (log green, no alert — the primary alarm-fatigue defense).
**Output:** `drift_significant`, `n_fired`, `frac_features_drifted`, `corrected_pvals`.

### D3 — Severity routing
**Q:** How bad? (effect size + breadth, not just significance)
**Inputs:** `n_fired`, `frac_features_drifted`, normalized effect sizes (MMD distance, KS stat, JS distance, PSI).
**Rules (first match wins):**
- **NONE** — `drift_significant==False` (safety; shouldn't reach here).
- **LOW** — exactly 1 detector fired AND max effect small (KS-stat < 0.1 / JS < 0.1 / PSI < 0.1) AND `frac_features_drifted < 0.1`.
- **MODERATE** — 2+ detectors fired OR `0.1 ≤ frac_features_drifted < 0.3` OR effect in [0.1, 0.2) (PSI 0.1–0.25).
- **SEVERE** — multivariate MMD fired AND (`frac_features_drifted ≥ 0.3` OR max effect ≥ 0.2 / PSI ≥ 0.25) OR prediction-distribution drift co-fires with covariate drift.
- **Escalator:** bump severity one level if the **prediction arm** also fired (output drift > input-only drift).
**Output:** `severity ∈ {none, low, moderate, severe}`.

### D4 — Retrain-recommendation gate (sustained-drift over K windows + performance impact)
**Q:** What action — and is the drift *sustained* and *performance-impacting*?
**Inputs:** `severity`; drift history over last **K** windows → `sustained = drift_significant in ≥ ⌈K·2/3⌉ of last K`; performance signal = realized perf (if labels) OR CBPE/DLE estimate → `perf_breach = estimate crosses NannyML-style mean − 3σ reference band`.
**Decision table:**
| severity | sustained (K) | perf_breach | → recommendation |
|---|---|---|---|
| low | no | no | **none** (log only) |
| low/moderate | no | no | **collect_labels** (start targeted labeling) |
| moderate | yes | no | **shadow_eval** (spin up challenger, compare) |
| any | — | **yes** | **retrain** (perf breached — strongest trigger) |
| severe | yes | (any) | **retrain** |
| severe | no | no | **shadow_eval** + page on-call |
- Retrain recommendation carries metadata: **stateless-vs-stateful** suggestion and **data-window** (default: since-shift-onset).
- **Never auto-executes** — emits recommendation + runbook (human-in-loop).
**Output:** `recommendation ∈ {none, collect_labels, shadow_eval, retrain}`, `sustained`, `perf_breach`.

### D5 — Root-cause attribution + insufficient-data abstain
**Q:** *Why* did it drift (real drift vs internal bug) — and do we have enough data to trust the verdict?
**Inputs:** schema-validation results, null/NaN rates, feature-range/regex checks (Great-Expectations-style), per-feature drift ranking (`KSDrift` feature p-vals / `SpotTheDiffDrift` / NannyML univariate), `ref_size`, `window_size`.
**Rules:**
- **Abstain (terminal `INSUFFICIENT_DATA`)** if `window_size < min_window` OR `ref_size < min_ref` OR effective sample after filtering < threshold → emit "low-confidence, gathering data", suppress alert.
- **Attribute to `DATA_BUG`** if any of: schema mismatch, NaN/null-rate spike vs reference, out-of-range/regex-violation surge, or a single feature accounts for ~all drift mass with a degenerate (e.g. constant) distribution → route to **data-pipeline incident, NOT retrain** (encodes Huyen's "~80% of drifts are bugs").
- **Attribute to `REAL_DRIFT`** otherwise; rank top-k drifted features/embedding-dims as root-cause hypothesis; classify drift type heuristically: **covariate-only** (inputs moved, predictions/perf stable) vs **concept** (perf/CBPE down with stable inputs) vs **label/prior** (prediction-distribution moved).
**Output:** `root_cause ∈ {insufficient_data, data_bug, real_drift}`, `top_features[]`, `drift_type_hypothesis`, `confidence`.

### Optional LLM "brain" — incident-summary writer (OFF by default)
Advisory only; implemented with `anthropic`; validates output and **falls back to the deterministic rule template** on any error/timeout/validation failure (P02 pattern).
- **SHOULD:** turn the structured FSM verdict (`severity`, `n_fired`, corrected p-values, top drifted features, `recommendation`, `root_cause`) into a concise human-readable incident summary + suggested runbook steps; explain likely drift type in plain language; reference which detectors fired and effect sizes; clearly label as advisory narrative.
- **MUST NOT:** change/override/re-derive any decision; invent numbers/p-values/feature names/thresholds not in the trace; trigger actions (text-only); be on the critical path (if it fails or is off, the rule-based summary and all decisions stand).

---

## 6. Baselines + Evaluation Protocol

> Two things are evaluated: (a) the **monitored classifier** (standard macro-F1), and (b) **the detectors themselves** — you cannot ship a monitor you haven't measured. The headline evaluation is (b).

### 6.1 Monitored-classifier metrics
Macro-F1 (headline), accuracy, per-class F1; computed during fine-tune (`compute_metrics` returns macro-F1 + accuracy). This sets `reference_macro_f1` baked into the reference artifact.

### 6.2 Detector evaluation — labeled drift-window benchmark
From the held-out reference pool, generate fixed-size windows `W` (= production window size, e.g. 1024), each labeled `(is_drift, drift_type, intensity, onset)` via the §2.5 induction engine. Each drift type at graded intensities (5/10/25/50 %) and multiple onset points; equal number of `none` controls (balanced set).

**Drift-type → expected detector (the comparison story):**
| drift_type | induced | should fire |
|---|---|---|
| `none` (control) | bootstrap reference i.i.d. | nothing (FPR probe) |
| `covariate_lexical` | OOV/typos, vocab swap, slang/emoji | KS/PSI on text features |
| `covariate_semantic` | mix in different topic/domain | **embedding MMD** (KS often misses) |
| `length/style` | shift length/formality dist | KS on length features |
| `prior_shift` | reweight class priors | prediction-distribution / PSI |
| `concept` | flip label semantics | **performance drift (Δacc/ΔF1)**; feature tests blind |

### 6.3 Exact metrics (Report E §3.2)
Per window `is_drift_pred ∈ {0,1}` vs `is_drift_true`:
- **TPR (detection rate)** = TP/(TP+FN) over all drifted windows.
- **FPR (false-alarm rate)** = FP/(FP+TN), measured **only on `none` control windows** (the metric ops cares about most; must be ≈ α). For streaming, report **ARL₀ / mean-time-between-false-alarms** on a stationary stream.
- **Per-drift-type recall** = TPR restricted to each `drift_type` (exposes the semantic-drift blind spot of univariate baselines).
- **Detection delay (streaming)** = #windows between true onset τ and first **sustained** true-positive (require **k-of-m consecutive** to count, avoiding blip-credit; alarms before τ count as false alarms). Report mean ± std per type (MTTD).
- **Severity calibration (secondary):** Spearman rank-correlation of predicted severity vs intensity / actual Δacc/ΔF1.

**Headline metric:** **Balanced Accuracy = (TPR + TNR)/2** over the balanced drift/control set, **reported alongside FPR as a hard secondary constraint** (accept the detector only if **FPR ≤ 5%** at the chosen thresholds). Tune α/thresholds on a **dev** split of induced windows, **freeze before reporting on a test split** (no leakage). Run each config **≥ 5 seeds**, report mean ± std.

### 6.4 Baseline vs full battery (the story)
- **Baseline detector:** a single univariate test (one KS or PSI on one summary feature, e.g. text length) at α=0.05, Bonferroni across features. Cheap, interpretable, no GPU. Also serves as the **offline-fallback** detector.
- **Full battery:** embedding-MMD + per-feature KS/PSI + prediction-distribution shift, with multiple-testing correction + severity policy.

**Expected result (the story to tell):**
- On `covariate_lexical`, `length/style`, `prior_shift`: baseline KS/PSI is **competitive** (visible in surface features).
- On **`covariate_semantic`**: baseline **fails** (length/word-count barely move when topic shifts) while **embedding-MMD detects it** with high recall + lower delay — **the headline win** and the entire justification for the GPU/embedding cost.
- On `concept`: *both* feature-based detectors are blind by design; only **performance drift (Δacc/ΔF1)** catches it — motivating labels-when-available + confidence-drop as a proxy.

**Deliverable table:** rows = drift_type, columns = {baseline recall, full recall, baseline delay, full delay}, plus an overall row with Balanced Acc + FPR for each. The full battery should **dominate on semantic recall at equal-or-lower FPR**; if FPR rises, the table makes that cost explicit.

---

## 7. Deployment

### 7.1 FastAPI surface
Stateless on request, **stateful on artifacts**: a baseline reference-window artifact (classifier + cached reference embeddings + per-feature reference stats) loads at startup; each request supplies the current window.
```
GET  /healthz          -> liveness/readiness (200 only when artifact+model+detectors loaded)
GET  /version          -> model + reference-artifact + detector versions
POST /predict          -> reference classifier inference (label + probs) — the monitored model
POST /monitor          -> full drift report for a current-window batch (the core endpoint)
POST /monitor/feature  -> (optional) univariate-only fast path
```
- **`/healthz`** → `{ "status":"ok", "model_loaded":true, "reference_loaded":true, "detectors_ready":["ks","psi","mmd"], "gpu":true }`.
- **`/version`** → `{ model_version, reference_window_id, reference_n, detector_config_hash, embedding_model, api_version, git_sha }`.
- **`/predict`** request `{ texts[], return_probs, top_k }` → `{ model_version, predictions:[{label, score, probs}], latency_ms }`.
- **`/monitor`** request: current window as `texts[]` (canonical) **or** precomputed `embeddings[][]`; optional `labels[]` (enables performance drift); optional `reference_window_id` override; `tests:["ks","psi","mmd","pred_dist","performance"]`; `config:{ ks_alpha, psi_threshold, mmd_p_val, bonferroni, n_permutations }`. Response = **the drift report** the dashboard renders: `overall{is_drift, severity, drift_share, recommended_action}` + `feature_drift{method, alpha, bonferroni_corrected_alpha, n_features, n_drifted, drift_share, features[{name,stat,p_value,drifted,psi}]}` + `embedding_drift{method:"mmd_rbf", is_drift, mmd2, p_value, threshold, distance_normalized}` + `prediction_drift{method:"jensen_shannon", reference_dist, current_dist, js_distance, psi, drifted, mean_confidence_ref, mean_confidence_cur}` + `performance{available, macro_f1, reference_macro_f1, delta_f1, regressed}` (only if labels supplied) + `latency_ms`.

**Severity / action policy (deterministic, server-side, surfaced in dashboard — Report E):**
| Severity | Trigger | recommended_action |
|---|---|---|
| `none` | no test fires | continue |
| `low` | drift_share < 0.2 **or** confidence drop only | watch (raise window cadence) |
| `medium` | embedding MMD fires **or** drift_share 0.2–0.4 | alert on-call, queue labeling |
| `high` | MMD fires **and** pred-dist JS > 0.15, or drift_share > 0.4 | investigate_and_retrain |
| `critical` | `delta_f1 < −0.1` (confirmed regression) | trigger continual-learning loop now |

> Note: this server-side severity policy and the agent's D3/D4 (§5) are consistent layers — the agent FSM is the audited decision authority; the API policy is the fast deterministic surfacing. Document them as the same thresholds expressed in two places. **Design note: performance drift is ground truth; feature/embedding drift are leading indicators** — when labels are absent (common), embedding-MMD + prediction-distribution shift are the degradation proxy.

### 7.2 Gradio drift dashboard — what to visualize
Five tabs, fed by `/monitor` history persisted to a small store (parquet/SQLite); `gr.Timer()` auto-refresh; Plotly for interactive plots.
1. **Overview:** status card (severity, drift_share, recommended_action, model_version) + **severity-over-time strip** (the single most important chart — shows onset & sustained-vs-blip).
2. **Feature drift (univariate):** per-feature KS bar chart (`gr.BarPlot`, colored by drifted, sorted by statistic) + PSI table with 0.1/0.2 thresholds highlighted + drilldown overlaid ref-vs-current histogram.
3. **Embedding drift (semantic):** **MMD² over windows** line chart with permutation-threshold band + **2-D UMAP/PCA scatter** of reference (gray) vs current (colored) — the most legible human evidence.
4. **Prediction & performance:** predicted-label distribution grouped bar (ref vs current) + JS-distance trend; **mean prediction confidence over windows** (drops before labels arrive — cheapest early warning); **macro-F1 over windows** with reference-F1 line.
5. **Actions / continual-learning status:** table of recent alerts → action taken → candidate model → shadow-eval result → promoted?

Charts ranked by importance: **(1) severity timeline, (2) MMD² trend, (3) per-feature KS bar, (4) predicted-label dist + confidence trend, (5) macro-F1 over windows.** Embedding scatter = best human-interpretable corroboration.

### 7.3 Reference-window artifact (training-side deliverable — Report E §2.2)
Built once after the best checkpoint is selected; the single object the API loads at startup and the continual-learning loop rebuilds on promotion. Lives at `artifacts/reference_window/`:
```
reference_window/
  meta.json            # ref_id, n, model_version, embedding_model, created_at, label_map
  embeddings.npy       # (N,d) reference embeddings (fp16) for MMD/KS-on-embeddings
  feature_stats.parquet# per text feature: hist bins, quantiles, mean/std (KS/PSI baselines)
  pred_distribution.json # reference predicted-label distribution + mean confidence
  classifier/          # best checkpoint (the /predict + /monitor model)
  detector_state.pkl   # fitted alibi-detect MMDDrift/KSDrift (reference baked in)
```
Embeddings from a frozen encoder (`bge-small-en-v1.5` / `all-MiniLM-L6-v2`, or the classifier's pooled hidden state) with `model.eval()` + `torch.inference_mode()`, GPU-batched. **Reference stats computed on the held-out reference split (not train)** so the baseline reflects the deployed distribution. Cache to Drive/Hub keyed by `reference_window_id`.

### 7.4 Training (resume-safe — Report E §2.1)
HF `Trainer`: `bf16=True`, `tf32=True` (auto-adapt per §3.4); `metric_for_best_model="macro_f1"`, `greater_is_better=True`, `load_best_model_at_end=True`, matching `eval_strategy`/`save_strategy="steps"`. Resume: `last = get_last_checkpoint(output_dir) if isdir else None; trainer.train(resume_from_checkpoint=last)`. Persist `output_dir` to Drive / HF Hub (`push_to_hub=True, hub_strategy="checkpoint"`); optionally fall back to second-last checkpoint if the last is corrupt (known failure mode).

### 7.5 Continual-learning loop (drift-triggered, not calendar-triggered — Report E §4)
```
[/monitor severity>=high OR delta_f1<-0.1]  → alert event (model_version, reference_window_id, window_id)
 1. COLLECT freshly labeled slice (active-learning: prioritize low-confidence + high-MMD-contribution) → human/weak-label
 2. TRAIN candidate: fine-tune from current champion checkpoint (resume-safe) on reference ∪ fresh slice → candidate_version
 3. SHADOW-EVAL: run candidate on held-out fresh test slice AND replay logged production windows; macro-F1 per slice; recompute drift report
 4. NON-REGRESSION GATE (promote only if ALL pass):
      - macro_f1(cand) >= macro_f1(champ) - ε  on OLD reference test  (no catastrophic forgetting)
      - macro_f1(cand) >  macro_f1(champ)       on FRESH drifted slice (it fixes the drift)
      - no new high-severity drift introduced; latency within SLA
 5. PROMOTE: bump model_version; REBUILD the reference-window artifact (§7.3) from recent in-distribution data
      → new baseline becomes the comparison point; /version reports new ids; shadow old champion N windows for rollback
   (failed gate → keep champion, log, raise labeling budget / alert human)  → back to /monitor
```
Key points: **shadow mode** (candidate scores traffic, champion served, candidate logged for the gate); **promotion re-baselines the reference window** (critical & easy to miss — after a model swap or accepted shift the old reference is stale, else you alarm forever); **both gates required** (non-regression on old reference prevents forgetting; improvement on fresh slice proves the retrain addressed the drift). **Monitoring vs observability:** the agent emits structured, tagged logs (observability), not just a boolean — fire only **actionable** alerts with runbooks attached (alarm-fatigue management). Beware **degenerate feedback loops** (predictions shaping future training data).

---

## 8. Reuse Notes & Gotchas

### 8.1 Reuse (from P03–P11 — per memory + assignment plan)
- **`monitoring/drift_report.py`** and the monitoring templates from **P03/P04/P09/P10/P11** are the heaviest reuse target — P12 *is* the productionized expansion of that drift-report code into a full battery + agent.
- **`autoreport/`** (report.pdf + slides.pptx generators), **`monitoring/`**, **`grading/`** templates port near-verbatim from P09/P10/P11 (already proven 100% grade, report+slides generate).
- **Retrieval/embedding plumbing** (vector_store / embedder loading) from P08/P09 is reusable for the embedding-drift arm.
- **Agent skeleton** (uniform `run()->dict` tools, `ToolTrace`, optional LLM brain with rule fallback) from P02/P09/P10/P11.
- **`download_dataset` streaming-probe pattern** from P09/P10/P11 (see gotchas).

### 8.2 Gotchas
- **Streaming dataset probes:** `download_dataset` MUST use `streaming=True` probes before any full pull (P09 lesson: a non-streaming probe downloaded scirepeval 1.5GB+ and hung). Critical here for `fancyzhx/amazon_polarity` (3.6M rows), `dbpedia_14` (560K), `Yelp` (650K) — subset/stream, never materialize fully.
- **Offline / no-torch fallbacks (must run with only core deps):**
  - **Hashing embedder** substitutes for the transformer embedder (`sklearn.feature_extraction.text.HashingVectorizer` → dense reduce) so the embedding-drift arm runs without torch/sentence-transformers.
  - **numpy/scipy detectors** are the always-available path (KS via ECDF, Chi² via contingency, PSI by hand, MMD via numpy RBF + permutation, C2ST via sklearn LogReg, Page–Hinkley pure numpy) — alibi-detect/evidently/river/nannyml are *optional accelerators*, lazily imported.
  - Offline backbone seed data: a small in-repo labeled corpus + a deterministic per-index drift generator so tests/eval/demo run with no network and no GPU.
- **Windows cp1252 / ASCII-only CLI output:** the CLI must avoid Unicode (✓, ✗, →, σ symbols, emoji) in stdout/stderr — Windows cp1252 crashes (P11 lesson). Use ASCII (`[OK]`, `[FAIL]`, `->`) in all console output; Unicode only inside files written UTF-8.
- **License flags in README:** `fancyzhx/ag_news` is ⚠️ **unknown** license (primary, demo-acceptable, must flag); `SetFit/ag_news` has **no license tag**; `stanfordnlp/imdb`/`Yelp` are ⚠️ "other"; `tweet_eval`/`sst2`/`rotten_tomatoes` ⚠️ unknown. The fully-license-clean path is `dbpedia_14` (cc-by-sa-3.0) + `amazon_polarity` (apache-2.0).
- **`stanfordnlp/sst2` test labels are hidden (−1)** — never use its `test` split as the monitored model's eval source; use `train`/`validation` only.
- **Label-space mismatch** when pairing 3-class `tweet_eval/sentiment` with a 2-class reference model — drop `neutral` or map {pos→pos, neg→neg}; document the mapping.
- **MMD numerics:** prefer **bf16 over fp16** on A100/H100 for the kernel statistics (fp16 can destabilize MMD²); the unbiased MMD² can go slightly negative — handle, don't clamp silently.
- **PSI / KS sample-size sensitivity:** both grow with n; fix B=10 quantile bins + reference edges; on large windows use PSI/Wasserstein as the decision metric and KS as a flag (don't let KS over-fire on n).
- **Chi² expected-cell rule:** merge rare categories so every expected cell ≥ 5; bucket unseen current categories into "OTHER".
- **Calibrate before trusting:** every threshold (α, λ, PSI cutoff, severity bands) must be calibrated on the no-drift bootstrap control (target FPR ≈ α ≤ 5%) before reporting TPR/delay — freeze on dev, report on test.
- **Detection-delay credit:** require k-of-m consecutive true positives to count an alarm (avoids blip-credit); alarms before the true onset are false alarms.
- **Promotion must re-baseline** the reference artifact (§7.5) — otherwise the monitor alarms forever against a stale baseline.
- **Resume:** persist artifacts to Drive/Hub; `get_last_checkpoint` with second-last fallback (Colab disconnects).
- **(NOT VERIFIED)** PSI conventional thresholds (0.1 / 0.25), Page–Hinkley defaults (δ=0.005, λ=50), and ADWIN defaults (δ=0.002) are the river/industry conventions reported in Report C but were *not* independently re-derived; treat as starting values to calibrate (§6). The arXiv ids `2309.10000`, `2606.07789`, `1610.06545`, `1707.07269` are cited in the reports but were **not re-verified** in this synthesis.

---

## 9. Submission checklist (assignment Section-I mapping)
Problem Definition (§1), Data Description (§2), Model Selection + baseline (§3, §6.4), Deployment (§7), **Agentic AI component** (§5), Continual Learning + Monitoring (§4, §7.5), Privacy + Robustness (offline fallbacks §8.2 + no-PII drift-report logging), Project Plan (§0 build process), Ethics (drift monitor *recommends*, never auto-retrains/auto-censors; structured observability logs; alarm-fatigue + human-in-loop). Deliverables: public Git repo + report.pdf + slides.pptx (autopilot, §0).