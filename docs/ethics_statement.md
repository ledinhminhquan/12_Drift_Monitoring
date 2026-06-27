# Ethics & Responsible AI Statement — driftwatch (P12)

driftwatch is a drift-detection and monitoring layer for a production NLP classifier. It watches incoming text windows, decides whether the data or the model's behaviour has shifted, attributes a likely cause, and **recommends** an escalation tier to a human operator. Responsible-use considerations are not an appendix here — the central design choice (a tool that advises rather than acts) is itself an ethics decision.

## Intended use and dual-use

**Intended use.** Operational monitoring of a deployed text classifier (topic classification on AG News by default; sentiment as an alternative). driftwatch surfaces covariate, prior, and concept drift, distinguishes real drift from pipeline bugs, and produces an auditable incident record for an ML/ops engineer who remains in the loop.

**Out of scope / dual-use.** It is not a content-moderation oracle, not a person-level classifier, and not a fitness-for-deployment certifier. The reference task uses AG News, whose license is unverified — the repo carries a **research-only** flag, and outputs must not be repackaged as a production claim. Drift scores describe *distributions of text*, never individuals; they must not be used to score, gate, or profile users.

## The tool recommends — it never auto-acts

The agent is a deterministic finite-state machine (decisions D1–D5). Its terminal output is a **recommendation** (`none / collect_labels / shadow_eval / retrain`) plus a runbook. It **never** auto-retrains, auto-rolls-back, auto-promotes a model, or mutates the serving path. Continual learning is drift-*triggered* but gated by a non-regression check and an explicit human promotion step. This is deliberate: automated retraining on drifted-but-unlabelled traffic is the fastest route to silently degrading a live system.

## Key risks and mitigations

| Risk | Mitigation in driftwatch |
|---|---|
| **Alarm fatigue / over-alerting** | D2 significance gate terminates "no drift" early; feature drift requires **both** corrected-KS significance **and** PSI ≥ 0.1; FPR on controls held near α (verified ~0.0 in seed runs). |
| **Mistaking a pipeline bug for real drift** | D5 root-cause attribution separates `data_bug` from `real_drift` (≈80% of alerts are pipeline bugs), and abstains on insufficient data — preventing wasteful retrains on a broken ETL. |
| **Degenerate feedback loops** | Agent never closes its own loop; promotion **rebuilds the reference window** so a promoted model does not alarm forever; humans approve every model change. |
| **Subgroup / fairness drift masked in aggregate** | Aggregate balanced accuracy can hide per-slice harm; operators should run detectors per known subgroup/segment, not pooled. Documented as a standing limitation — driftwatch detects distributional shift, not fairness, and is not a bias audit. |
| **License hygiene** | Default stack is permissive (Apache/MIT); the AG News research-only flag is propagated to model and data cards; advisory LLM brain is OFF by default with a rule fallback. |
| **Cost / carbon of needless retrains** | The sustained-drift (K=3) × performance-impact gate exists precisely to avoid retraining on blips; recommending — not triggering — compute-heavy retrains keeps a human accountable for the spend. |

## Accountability

Every verdict is logged metadata-only (no raw user text retained in `requests.jsonl`). The optional LLM incident summariser is advisory narrative only and **never changes a decision**. For live, reproducible numbers rather than claims, run `driftwatch evaluate`.

*Author: Le Dinh Minh Quan (23127460).*
