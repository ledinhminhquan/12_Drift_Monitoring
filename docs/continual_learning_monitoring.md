# Continual Learning & Monitoring

How `driftwatch` keeps a monitored NLP classifier healthy *after* deployment: detecting drift, reporting it operationally, and closing the loop with a drift-triggered (not calendar-triggered) retrain. The guiding principle is that the system **recommends for a human and never auto-acts** — every retrain is a proposal a person approves.

## The drift-triggered retrain loop

Retraining is fired by evidence, not by a clock. When the agent's D4 gate (severity x **sustained** drift over `K=3` windows x **performance** impact) recommends `retrain`, the continual-learning loop runs:

1. **Collect** a labelled slice from the recent drifted windows (D4 may first recommend `collect_labels` if labels are unavailable).
2. **Train** a candidate from the reference base, resume-safe so an interrupted run can continue.
3. **Shadow-eval** the candidate offline against both the held-out reference set and the fresh drifted slice — no production traffic is touched.
4. **Non-regression gate** (two-sided): promote only if there is **no forgetting** on the old reference (macro-F1 does not regress) **AND** measurable **improvement** on the fresh drifted slice. Either failure blocks promotion.
5. **Promote + re-baseline**: swap in the candidate **and rebuild the reference window** from current data. This step is mandatory — a promoted model against a stale baseline alarms forever.

## The operational monitor-log report

Every `/monitor` call logs **metadata only** (drift scores, severities, verdicts — never raw text) to `requests.jsonl`. A roll-up report turns that stream into operational signal:

| Signal | What it tracks | Why it matters |
|---|---|---|
| **Drift rate** | fraction of windows flagged over time | rising trend = environment moving |
| **Severity mix** | none/low/moderate/severe distribution | distinguishes noise from real shifts |
| **Meta-drift** | drift in the drift signal itself | detects gradual baseline erosion the per-window test misses |

## Alarm-fatigue management

Most production "drift" alerts are pipeline bugs, and over-alerting trains operators to ignore the monitor. `driftwatch` defends on four fronts:

- **D2 significance gate** — no statistically significant drift terminates as `OK`; nothing is escalated on noise.
- **FPR control by construction** — a feature drifts only on **both** corrected-KS significance (Bonferroni/BH-FDR) **and** PSI >= 0.1, holding the false-positive rate near alpha at any sample size (verified offline FPR = 0.0 on controls).
- **Sustained-drift requirement** — retrain needs drift across `K=3` windows, filtering transient blips.
- **D5 root-cause attribution** — separates `data_bug` from `real_drift` before a human is paged, since ~80% of alerts are schema/pipeline issues, not model decay.

## Monitoring vs observability

**Monitoring** answers a known question — *is this window drifting?* — via the predefined detector battery and severity thresholds. **Observability** is the ability to ask *why*: the metadata log, per-feature KS/PSI breakdowns, per-arm effect sizes (MMD-distance, JS, PSI), and the optional LLM incident summary let an engineer reconstruct an unanticipated failure after the fact. `driftwatch` ships both — the agent monitors; the logs and reports make it observable.

## Degenerate feedback loops

Closing the loop can poison it. Retraining on data the model itself shaped (predicted labels, confidence-filtered samples) drifts the reference toward the model's own biases. `driftwatch` mitigates this by: re-baselining from **observed** data rather than predictions; gating promotion on **fresh human-labelled** drifted slices, not self-labelled ones; and requiring the non-regression gate to prove no forgetting before any swap. The human-in-the-loop approval at D4 is the final circuit breaker.

> For live numbers (headline balanced accuracy ~0.95 vs single-KS baseline ~0.72, FPR, per-drift-type recall, detection delay), run `driftwatch evaluate`.
