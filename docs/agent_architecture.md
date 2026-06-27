# Agent Architecture

The `driftwatch` agent is the decision layer that turns raw drift-detector output into an operator-facing verdict. It is a **deterministic finite-state machine (FSM)**: the same window of text plus the same reference always produces the same path through the same five decisions. There is no sampling, no hidden state, and no model in the control path. This is a deliberate design choice for a monitoring system whose job is to be trusted: every alarm must be reproducible and auditable, and the agent must **recommend for a human, never auto-retrain or auto-act**.

## Uniform tool contract and ToolTrace audit

Each detector arm and decision step is exposed as a **tool** behind one contract: a tool takes a typed input (the current window, the reference, prior verdicts), returns a typed result, and appends a `ToolTrace` record. Every `ToolTrace` captures the tool name, inputs (metadata only — never raw text), outputs, effect sizes, thresholds applied, wall-clock timing, and the branch taken. The full ordered list of traces is the **audit log** attached to each drift report, so any verdict can be replayed and explained after the fact. Pure-numpy implementations are the always-available path; optional accelerators (alibi-detect / evidently / river) plug into the same contract.

## The five decisions (D1-D5)

| Decision | Question | Rule / thresholds | Outcomes |
|---|---|---|---|
| **D1 Detector routing** | Which arms run? | Abstain if `window < min_window=30`; otherwise route to embedding-MMD, univariate KS+PSI, prediction (chi-square/JS/KS), and concept/performance arms as inputs allow | set of arms, or `abstain` |
| **D2 Significance gate** | Did anything fire? | If no arm is significant -> terminal **OK**. This is the alarm-fatigue defence | `OK` (terminal) vs continue |
| **D3 Severity routing** | How bad? | From #detectors fired + effect sizes (MMD-distance, PSI, JS); **escalate one level** if the prediction arm fired | `none / low / moderate / severe` |
| **D4 Retrain-recommendation gate** | What should the human do? | Severity x **sustained** drift over `K=3` windows x **performance** impact | `none / collect_labels / shadow_eval / retrain` |
| **D5 Root-cause attribution** | Bug or real drift? | Distinguish `data_bug` vs `real_drift` (~80% of alerts are pipeline bugs); abstain on insufficient data | `data_bug / real_drift / abstain` |

D2 is the explicit defence against alarm fatigue: most windows are control windows, and the FSM must terminate cleanly on them. D4 never escalates to `retrain` on a single spike — it requires drift sustained across `K=3` consecutive windows **and** measurable performance impact, mirroring the continual-learning loop that only triggers on confirmed, sustained drift.

## Optional LLM incident brain (OFF by default)

An optional `anthropic`-backed brain can write a human-readable **incident summary** of the trace. It is **off by default**, has a deterministic rule-based fallback, and is strictly subordinate: it **may** narrate and prioritise; it **may not** change any D1-D5 outcome, thresholds, or severity. The decision is made by the FSM; the LLM only describes it.

## Recommends, never acts

The agent's terminal output is a recommendation plus its trace. Retraining, label collection, and shadow evaluation are all surfaced as suggestions for a human operator; `driftwatch` never auto-acts. See `driftwatch evaluate` for live balanced-accuracy / FPR / detection-delay numbers on the induced labelled-window set.
