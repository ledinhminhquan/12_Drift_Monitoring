# Evaluation

DriftWatch evaluates **two** systems, because you cannot ship a monitor you have not measured. (a) The **monitored reference classifier** is scored with standard **macro-F1**. (b) **The detectors themselves** are the headline evaluation: we measure whether the drift-detection battery actually flags drift, and only drift. All live numbers come from running `driftwatch evaluate`; the figures quoted below are verified offline-seed results.

## 1. Monitored classifier

The reference NLP classifier (topic classification on `fancyzhx/ag_news`, 4 balanced classes) is reported by **macro-F1** on the held-out test split, so all four topics count equally. This is the object being *monitored* — it is the upstream model whose distribution we watch, not the deliverable. Macro-F1 is also the non-regression yardstick in the continual-learning gate (§7.5 of the design brief).

## 2. Detector benchmark: induced labelled windows

No canonical NLP drift benchmark exists, so we **induce** a balanced, labelled window set from the held-out reference pool. Each window is tagged `(is_drift, drift_type, intensity, onset)`. Drift types are generated at **graded intensities** (5 / 10 / 25 / 50 % contamination) and at multiple **onset points** (for delay), with an **equal number of `none` controls** for the false-alarm probe.

| Drift type | Induction | Probes |
|---|---|---|
| `none` (control) | bootstrap-resample reference i.i.d. | **FPR** (must stay near alpha) |
| `covariate_lexical` | surface lexical/style perturbation | KS/PSI surface features |
| `covariate_semantic` | inject off-topic / domain-shift text (`cardiffnlp/tweet_eval`) | **embedding-MMD** (headline) |
| `prior_shift` | reweight class proportions | prediction/label arm |
| `concept` | flip P(Y\|X) on a slice | Page-Hinkley + delta-F1 |

## 3. Metrics

- **Balanced Accuracy = (TPR + TNR)/2** — the headline, over the balanced drift/control set.
- **FPR on controls only** — a hard secondary constraint; accept the detector only if FPR stays near alpha (target <= 5%).
- **Per-drift-type recall** — TPR restricted to each type; this is what exposes the baseline's blind spots.
- **Detection delay** — windows between true onset and first *sustained* true positive (k-of-m consecutive), reported as mean +/- std per type.

Thresholds (alpha, Page-Hinkley lambda, PSI cutoff, severity bands) are **calibrated on the no-drift control** so FPR ~ alpha, **frozen on a dev split, then reported on test** — no leakage. Each config is run over multiple seeds.

## 4. Baselines: single-KS vs full battery

The **baseline** is a single univariate two-sample KS test on one summary feature (text length), Bonferroni-corrected — cheap, GPU-free, and also DriftWatch's offline-fallback detector. The **full battery** adds the embedding RBF-MMD permutation test, the 10-feature KS+PSI panel, the prediction/confidence arm, and Page-Hinkley.

| Detector | Balanced Acc | FPR (controls) | Semantic recall | Concept recall | Prior-shift recall |
|---|---|---|---|---|---|
| Single-KS baseline | ~0.72 | 0.0 | low | **0.0 (blind)** | **blind** |
| **Full battery** | **~0.95** | 0.0 | **high** | detected | detected |

The story: the baseline is **competitive on surface drift** (lexical/length/style) but **blind to concept drift** (recall 0.0) and to **prior shift**, and it **misses semantic drift** — text length and word count barely move when only the *topic* shifts. The **embedding-MMD arm catches that semantic drift** at high recall and lower delay: this is the headline win and the entire justification for the embedding cost. Both detectors hold FPR at 0.0 on controls, so the battery **dominates on recall at equal-or-lower FPR** — the gain is free in false-alarm terms.

## 5. Reproduce

```
driftwatch evaluate        # detector benchmark: balanced-acc, FPR, per-type recall, delay
driftwatch evaluate --classifier   # monitored-classifier macro-F1
```

The induction engine in `src/driftwatch/data/` is the single source for both the dashboard demo and this benchmark, so reported numbers and the live demo share one code path.
