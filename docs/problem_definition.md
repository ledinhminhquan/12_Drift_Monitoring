# Problem Definition & Business Value

## The problem: silent model decay

A deployed NLP classifier is trained once on a fixed distribution, then serves traffic for months or years. The world it was trained on does not hold still — new slang and topics appear, the class balance shifts, and the meaning behind the same words changes. The model keeps returning confident predictions the whole time. Nothing crashes; nothing errors. Accuracy just quietly erodes. This is **model drift**, and because it is invisible to ordinary uptime and latency monitoring, it is the dominant failure mode of production ML.

`driftwatch` makes that decay observable. It monitors a real reference NLP classifier (topic classification on AG News; sentiment as an alternative track) and continuously asks: *is the data flowing into this model still the data it was trained for, and is the model still good?* When the answer is no, it reports *why*, *how bad*, and *what a human should do next*.

## What we mean by "drift"

Drift is not one thing. Decomposing the joint distribution `P(X, Y)` gives the taxonomy the system is built around:

| Type | What changes | Production example | Detector arm |
|---|---|---|---|
| **Covariate / feature shift** `P(X)` | Input distribution | New slang, longer inputs, topic mix moves | Embedding MMD + univariate KS/PSI on text features |
| **Label / prior shift** `P(Y)` | Output prior | One true class becomes more common | Prediction-distribution Chi-square + JS |
| **Concept drift** `P(Y\|X)` | Input-to-output mapping | Same text now means something different | Page-Hinkley on the error stream; delta-macro-F1 |
| **Data-schema bug** | Pipeline, not the world | Truncation, encoding, missing feature | Root-cause attribution (agent D5) |

## Who needs it (the job-to-be-done)

- **ML engineer / on-call** — the primary user. Needs a trustworthy alarm: *something changed, here is the evidence, it is (or is not) hurting the model.* Job-to-be-done: triage a production window in minutes, not a weekend of ad-hoc notebooks.
- **MLOps / platform** — needs drift checks wired into serving (FastAPI `/monitor`), logged metadata-only, and rolled up into an operational report tracking drift rate and severity over time.
- **Governance / risk** — needs an auditable, deterministic record of every monitoring decision and a system that **recommends to a human and never auto-retrains or auto-acts**.

## Why this is genuinely hard

Three operational truths drive every design choice:

1. **Statistically significant != problematic.** With large windows, *any* two-sample test fires on trivial shifts. A p-value alone produces alarm fatigue and trained-away alerts. The agent gates on significance x effect size x sustained-ness (K=3 windows) x performance impact — not on the p-value.
2. **~80% of "drift" alerts are actually pipeline bugs**, not real distribution change. Treating a truncation bug as concept drift triggers a pointless retrain. The agent's root-cause step separates `data_bug` from `real_drift`.
3. **Univariate tests miss semantic drift.** A per-feature KS test on surface statistics (length, punctuation) is blind to a topic mix that rotates while every surface feature stays put. The embedding-space MMD test is the arm that catches it — and the headline win over a single-KS baseline.

## Success metrics

We evaluate the **detector and agent themselves** on an induced, labelled set of drift windows (none/control, covariate-lexical, covariate-semantic, prior-shift, concept), at graded intensities:

- **Balanced Accuracy** across drift types — the headline number.
- **FPR on controls** — kept near the target alpha; alarm-fatigue defence.
- **Per-drift-type recall** and **detection delay** (windows-to-alarm).

The monitored classifier itself is reported by macro-F1. Verified offline seed run: full battery balanced-accuracy ~0.95 vs single-KS baseline ~0.72, FPR 0.0 for both, with the baseline blind to concept drift and prior shift. Run `driftwatch evaluate` for live numbers.

## Business value

The cost of undetected drift is silent, compounding prediction error in production — bad decisions made at scale before anyone notices. `driftwatch` converts that invisible risk into a graded, attributed, auditable signal that a human can act on, while a disciplined significance-and-severity gate keeps the signal trustworthy enough to stay believed.
