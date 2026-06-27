"""Generate the submission report.pdf for the driftwatch drift-monitoring system.

A 10–15 page report covering every Section-I deliverable: problem & business value,
data + drift-injection, the monitored reference model + embedder, the drift detector
battery, the agent (decisions D1–D5), the detector evaluation (TPR / FPR / balanced
accuracy + per-drift-type recall, baseline vs full battery), deployment, continual
learning & monitoring, privacy & robustness, and ethics. Live numbers come from
``run_dir()`` artifacts via :mod:`artifact_loader`; missing metrics degrade to
placeholders. reportlab is lazy-imported; a Markdown fallback is written if absent.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_now_iso
from . import charts as charts_mod
from .artifact_loader import (base_model, beats_baseline, classifier_name, clf_metric,
                              clf_per_class, detector_metric, embedder_name, has_eval,
                              latency, load_artifacts, model_version, per_type_recall,
                              read_doc, reference_macro_f1, summary_stat)

logger = get_logger(__name__)

_SUBTITLE = ("Detecting model drift for NLP: a trainable reference classifier "
             "(topic classification) monitored by a detector battery — univariate "
             "feature drift (KS/PSI), semantic embedding drift (MMD), prediction & "
             "confidence drift, and concept/performance drift (Page–Hinkley) — driven "
             "by an agentic monitor (D1–D5) that recommends ok / watch / alert / retrain. "
             "It recommends, never auto-retrains. cf. SeldonIO/alibi-detect.")

_SECTIONS = [
    ("1. Problem Definition & Business Value", "problem_definition.md"),
    ("2. Data & Drift Injection", "data_description.md"),
    ("3. Reference Model & Embedder", "model_selection.md"),
    ("4. Drift Detector Battery", "architecture.md"),
    ("5. Agent Architecture (Decisions D1–D5)", "agent_architecture.md"),
    ("6. Evaluation Protocol & Baselines", "evaluation.md"),
    ("7. Deployment", "deployment.md"),
    ("8. Continual Learning & Monitoring", "continual_learning_monitoring.md"),
    ("9. Data Privacy & Robustness", "privacy_robustness.md"),
    ("10. Ethics & Responsible AI", "ethics_statement.md"),
]


def _builtin_sections(cfg: AppConfig, arts: Dict[str, Any]) -> Dict[str, str]:
    fb = detector_metric(arts, "full_battery", "balanced_accuracy")
    bb = detector_metric(arts, "baseline_single_ks", "balanced_accuracy")
    fsem = (per_type_recall(arts, "full_battery") or {}).get("covariate_semantic")
    bsem = (per_type_recall(arts, "baseline_single_ks") or {}).get("covariate_semantic")
    mf1 = clf_metric(arts, "macro_f1")
    if fb is not None and bb is not None:
        res_line = (f"In the latest detector eval the full battery reaches balanced accuracy "
                    f"**{fb:.3f}** vs the single-KS baseline **{bb:.3f}**"
                    + (f"; on semantic drift the battery's recall is **{fsem:.2f}** vs the baseline's "
                       f"**{bsem:.2f}** — the headline win." if (fsem is not None and bsem is not None) else ".")
                    + (f" The monitored classifier reaches macro-F1 **{mf1:.3f}**." if mf1 is not None else ""))
    else:
        res_line = "Run `driftwatch evaluate` to populate the live numbers here."
    return {
        "problem_definition.md": f"""
## What it does
A deployed NLP model degrades silently when production data drifts away from its
training distribution. **driftwatch** monitors a **reference NLP classifier** (topic
classification on AG-News) and answers, per window of traffic: *is the input still the
data the model was trained for, is the model still good, why, how bad, and what to do?*
It reports a drift verdict (none / low / moderate / severe), a recommended action
(none / collect_labels / shadow_eval / retrain) with full evidence, and **recommends
for a human — it never auto-retrains or auto-acts.**

## The job-to-be-done
- **ML engineer / on-call** — "tell me when my model's inputs or behaviour shifted,
  before users notice, with the evidence already gathered."
- **MLOps platform** — "an auditable drift signal + retrain trigger for the
  continual-learning loop."
- **Risk / governance** — "a reproducible record that the deployed model is being watched."

## Why it is hard (and why this design helps)
A statistically-significant shift is not automatically a problem, and **~80% of drift
alerts are data-pipeline bugs, not real distribution change**. Univariate statistics
also miss *semantic* drift (a topic change with unchanged length/punctuation). So the
system (a) combines univariate + **embedding (MMD)** detectors to catch semantic drift,
(b) gates on **significance × severity × sustained-ness × performance impact** (not
p-value alone) to fight alarm fatigue, and (c) attributes root cause (real drift vs
bug vs insufficient data). Reference: **SeldonIO/alibi-detect**.

## Success metrics
- **Business:** caught-drift rate (TPR), **false-alarm rate (FPR)** — the alarm-fatigue
  cost — and detection delay; analyst time saved by attribution.
- **Technical:** **Balanced Accuracy (headline) + FPR** over a labelled induced-drift
  benchmark; **per-drift-type recall** (esp. semantic); the monitored model's macro-F1.
{res_line}
""",
        "data_description.md": """
## Reference task data (the monitored model)
- **`fancyzhx/ag_news`** — topic classification, 4 classes (World / Sports / Business /
  Sci-Tech), `text` + `label`, 120k train / 7.6k test. **License flag: unknown on the
  Hub (AG-News original terms = non-commercial research) — flagged research-only.**
- Sentiment alternative: **`stanfordnlp/imdb`** (license "other" — flagged).

## Domain-shift corpus (real covariate drift)
- **`cardiffnlp/tweet_eval`** — a stylistically different corpus (short, informal,
  emoji/hashtag) used as the out-of-distribution pool to induce **semantic/covariate
  drift** the embedding detector should catch and univariate stats should miss.

## Drift injection (no canonical NLP drift benchmark exists -> we INDUCE it)
From the held-out reference pool we generate fixed-size windows labelled
`(is_drift, drift_type, intensity)`: **none** (i.i.d. control — the FPR probe),
**covariate_lexical** (typos / truncation / case-strip — surface features move),
**covariate_semantic** (mix in the OOD corpus — only embeddings move),
**prior_shift** (skew the class prior — predicted-label distribution moves), and
**concept** (keep the text, remap the true label — only performance/Δmacro-F1 catches it).
Equal numbers of controls make FPR measurable.

## Offline seed
A small in-repo labelled corpus (sober topic news) + a stylistically different
social-media set (`data/samples.py`) + a deterministic per-index drift generator, so
the whole pipeline — TF-IDF model + hashing embedder + numpy detectors — is testable
with **no network and no GPU**.
""",
        "model_selection.md": f"""
## The monitored reference model
A **transformer topic classifier** is the production model whose drift is monitored.
- **Base:** `{base_model(arts)}` (default `distilbert-base-uncased`, Apache, 67M,
  T4-light; `num_labels={cfg.reference.num_labels}`, max length {cfg.reference.max_length}).
  Upgrades: `roberta-base` (MIT), `answerdotai/ModernBERT-base` (long context),
  `microsoft/deberta-v3-base` (MIT, top accuracy).
- **Baseline / offline fallback:** TF-IDF + Logistic Regression (sklearn) — also the
  floor the transformer must beat and the model that runs the pipeline without torch.

## The embedder (semantic-drift detector)
- `{embedder_name(arts)}` — default `BAAI/bge-small-en-v1.5` (MIT, 384-dim);
  fallback `sentence-transformers/all-MiniLM-L6-v2` (Apache, 384-dim). Offline, a
  deterministic **hashing embedder** (sklearn) substitutes so embedding-MMD still runs.

## Optimization
HF Trainer, {cfg.reference.num_train_epochs} epochs, lr {cfg.reference.learning_rate:g},
batch {cfg.reference.per_device_train_batch_size}, weight-decay {cfg.reference.weight_decay},
warmup {cfg.reference.warmup_ratio}; bf16+tf32 on Ampere+, fp16 on T4; selected on
**macro-F1**. The reference macro-F1 is baked into the reference-window artifact as the
performance baseline the concept/performance detectors compare against.
{res_line}
""",
        "architecture.md": f"""
## The detector battery (the core)
Each detector compares a **current** window against the cached **reference** window and
returns a uniform dict; the battery aggregates them. Optional accelerators
(`alibi-detect` / `evidently` / `river`) are used when installed; otherwise the
self-contained numpy implementations run.

- **Embedding / semantic drift — RBF-MMD permutation test.** Embed both windows; compute
  the unbiased MMD² with a median-heuristic bandwidth; a permutation test gives the
  p-value. Catches meaning shifts univariate features miss (maps to `MMDDrift`).
- **Univariate feature drift — KS + PSI per feature.** Ten interpretable text features
  (length, word count, type-token ratio, OOV rate, punctuation / uppercase / digit /
  non-ASCII ratios, ...); two-sample KS + PSI per feature, with **{cfg.drift.correction}**
  multiple-testing correction. PSI bands 0.1 / 0.25.
- **Prediction / confidence drift.** Chi-square on the predicted-label distribution +
  Jensen–Shannon distance + a KS test on the max-softmax confidence — a label-free proxy
  for degradation (no gold labels needed).
- **Concept drift & performance degradation.** When labels arrive: Δmacro-F1 vs the
  reference + a **Page–Hinkley** change test on the error stream (δ={cfg.drift.ph_delta},
  λ={cfg.drift.ph_lambda}).
- **Classifier two-sample test (C2ST, optional).** Train a discriminator on
  reference-vs-current embeddings; AUC > 0.5 with p < α ⇒ drift.

The battery only **measures**; the agent decides severity + action.
""",
        "agent_architecture.md": f"""
## FSM
A deterministic finite-state machine; every tool returns a uniform dict and every
transition is logged to a trace. States: `INGEST_WINDOW -> D1 route -> run detectors ->
D2 significance -> D3 severity -> D4 retrain-gate -> D5 root-cause/abstain -> EMIT`.
An optional LLM **brain** (`{cfg.agent.llm_model}`, OFF by default) only narrates the
rule verdict into an incident summary; rules win and the agent runs with **zero paid
API calls** by default.

## Five decisions (each acts on the detectors' own outputs)
- **D1 — detector routing.** Pick the valid arms for the window: covariate + prediction
  always; concept only when labels are present. If the window < {cfg.drift.min_window}
  items -> route to D5 abstain.
- **D2 — significance gate.** Significant drift only if a multivariate detector's p-value
  < α, OR a feature survives correction, OR a streaming detector fires. No drift ->
  terminal **OK** (the primary alarm-fatigue defence).
- **D3 — severity routing.** none / low / moderate / severe from how many detectors fired
  + effect sizes (MMD distance, PSI, JS); **escalated one level when the prediction arm
  fires** (output drift > input-only drift).
- **D4 — retrain-recommendation gate.** Combine severity, **sustained drift over the last
  {cfg.agent.sustained_windows} windows**, and **performance impact** -> none /
  collect_labels / shadow_eval / **retrain**. A confirmed performance breach
  (Δmacro-F1 <= -{cfg.agent.retrain_on_perf_drop}) is the strongest trigger. Never auto-acts.
- **D5 — root-cause + abstain.** Abstain on insufficient data; else attribute to
  **data_bug** (a single degenerate feature) vs **real_drift**, rank the top drifted
  features, and hypothesise the drift type (covariate / prior / concept).

The agent emits `{{status, drift_detected, severity, recommendation, root_cause,
drift_type, top_features, sustained, perf_breach, incident, decisions[], trace[]}}`.
""",
        "evaluation.md": f"""
## Protocol — you cannot ship a monitor you have not measured
Two things are evaluated: (a) the **monitored classifier** (macro-F1) and (b) **the
detectors themselves** (the headline). From the held-out reference pool we induce a
**balanced** set of windows labelled `(is_drift, drift_type, intensity)` and run the
full battery + a single-KS baseline on each.

## Metrics
- **Balanced Accuracy = (TPR + TNR)/2** (headline) over the balanced drift/control set.
- **FPR / false-alarm rate** measured **only on `none` control windows** — accept the
  detector only if FPR stays near α; calibrate thresholds on the no-drift control first.
- **Per-drift-type recall** — exposes the semantic blind spot of univariate baselines.
- **Monitored model:** accuracy, **macro-F1 (headline)**, per-class F1.

## Baseline vs full battery (the story)
The single-univariate baseline (KS on text length) is competitive on lexical / length /
prior drift but **fails on semantic drift** (length barely moves when topic shifts),
which **embedding-MMD detects** — the justification for the embedding cost. Concept drift
is invisible to all input-only detectors; only the **performance signal** catches it.
{res_line}
""",
        "deployment.md": f"""
## Serving
A single FastAPI process (`{cfg.serving.api_title}`, {cfg.serving.api_version}) loads the
reference-window artifact + model at startup; each request supplies the current window.
Heavy deps are lazy-imported so it answers in degraded mode (TF-IDF + hashing embedder +
numpy detectors) without GPU libraries or a network.

## Endpoints
- `POST /monitor` — `{{texts[], labels?, window_id}}` -> the full drift report + agent
  verdict (severity, recommendation, root cause, decisions trace).
- `POST /predict` — run the monitored classifier (label + probs).
- `GET /healthz` — readiness (model + reference loaded). `GET /version` — pinned
  `model_version`, reference size, embedder.

## UI / packaging
A Gradio **drift dashboard** (paste-a-window tab + an induced-drift demo-stream tab
showing severity over windows). CLI `driftwatch monitor / evaluate / serve`. Multi-stage
Docker (CPU default) + an HF Space (Docker SDK). Drift checks are logged
(metadata-only) to `{cfg.serving.request_log_subdir}/requests.jsonl` for the operational
monitor-log report.
""",
        "continual_learning_monitoring.md": """
## Continual learning (drift-triggered, not calendar-triggered)
A `severity >= high` or a confirmed performance breach raises an alert that drives the
loop: **collect** a freshly labelled slice (active learning on low-confidence /
high-drift items) -> **train** a candidate from the current champion (resume-safe) ->
**shadow-eval** the candidate on the fresh slice AND replayed production windows ->
**non-regression gate** (no catastrophic forgetting on the old reference AND improvement
on the fresh drifted slice) -> **promote** + bump `model_version` + **rebuild the
reference-window artifact** (critical: a promoted model needs a fresh baseline or it
alarms forever).

## Monitoring (the monitor of the monitor)
The operational `monitor-log` report rolls up the drift-check request log: window
volume, the status mix, the **drift rate**, severity + recommended-action distributions,
latency, and a *meta-drift* signal (a rising drift rate / escalating severity vs an
earlier window -> investigate). Alarm fatigue is managed by only firing **actionable**
alerts and gating on sustained-ness + performance, not raw significance.
""",
        "privacy_robustness.md": """
## Data privacy
- The monitor processes **aggregate statistics over windows**, not individuals; the
  request log stores **metadata only** (counts, p-values, severity), never raw texts.
- The core path is local / no-network; the optional LLM incident brain is opt-in, OFF by
  default, auto-disabled without an API key.

## Robustness
- **~80% of drift alerts are pipeline bugs** -> D5 distinguishes `data_bug` from
  `real_drift` so a schema/extraction fault is not mistaken for distribution change.
- **Alarm fatigue** -> gate on significance × severity × **sustained over K windows** ×
  **performance impact**; controls keep FPR near α (calibrated on a no-drift bootstrap).
- **KS/PSI sample-size sensitivity** -> fixed quantile bins + reference edges; multiple-
  testing correction across features; MMD numerics prefer bf16.
- **Graceful degradation** -> every heavy dep has a numpy/sklearn fallback, so the monitor
  answers even without torch / sentence-transformers / a network.
""",
        "ethics_statement.md": """
## Intended use & dual-use
driftwatch is a **monitoring aid**: it produces a drift signal + a recommended action for
a human to **review and act on**, and it **recommends — it never auto-retrains, auto-rolls-
back, or auto-acts.** Treating a `severe` verdict as an automatic trigger would be a
misuse: the output is a prompt for investigation, not a verdict of record.

## Key risks & mitigations
- **Alarm fatigue / over-alerting** -> gate on severity + sustained-ness + performance, not
  raw p-values; only actionable alerts with a runbook; FPR held near α.
- **Mistaking a pipeline bug for drift** -> explicit `data_bug` attribution (D5) routes to a
  data-incident, not a needless retrain (cost + carbon).
- **Degenerate feedback loops** -> promotion re-baselines the reference window; monitoring
  notes that model outputs can shape future training data.
- **Fairness of the monitored model** -> drift on a subgroup can be masked in an aggregate;
  the per-feature + per-class breakdown surfaces where the shift concentrates.
- **License hygiene** -> AG-News (unknown) / IMDB (other) flagged research-only; the
  detector libraries (alibi-detect / evidently / river) are permissive (Apache / BSD).

The default configuration is offline-capable, abstains on insufficient data, attaches the
evidence (which detectors fired, top features) to every verdict, and **only ever recommends
an action for human review.**
""",
    }


def _esc(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", s)
    s = s.replace("&", "&amp;").replace("<b>", "\x00b\x00").replace("</b>", "\x00/b\x00")
    s = s.replace("<font face='Courier'>", "\x00f\x00").replace("</font>", "\x00/f\x00")
    s = s.replace("<", "&lt;").replace(">", "&gt;")
    s = (s.replace("\x00b\x00", "<b>").replace("\x00/b\x00", "</b>")
          .replace("\x00f\x00", "<font face='Courier'>").replace("\x00/f\x00", "</font>"))
    return s


def _md_to_flowables(md: str, styles, max_lines: int = 280):
    from reportlab.platypus import Paragraph, Preformatted, Spacer
    flow, lines, in_code, code, bullet = [], md.splitlines()[:max_lines], False, [], []

    def flush():
        nonlocal bullet
        for b in bullet:
            flow.append(Paragraph("• " + _esc(b), styles["Body"]))
        bullet = []

    for ln in lines:
        if ln.strip().startswith("```"):
            if in_code:
                flow.append(Preformatted("\n".join(code), styles["Code"])); code = []
            in_code = not in_code
            continue
        if in_code:
            code.append(ln); continue
        s = ln.rstrip()
        if not s:
            flush(); flow.append(Spacer(1, 5)); continue
        if s.startswith("#"):
            flush()
            level = len(s) - len(s.lstrip("#"))
            flow.append(Paragraph(_esc(s.lstrip("#").strip()), styles["H2" if level <= 2 else "H3"]))
        elif s.lstrip().startswith(("- ", "* ")):
            bullet.append(s.lstrip()[2:])
        else:
            flush(); flow.append(Paragraph(_esc(s), styles["Body"]))
    flush()
    return flow


def _results_tables(arts: Dict[str, Any], styles):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle

    flow = [Paragraph("Results — drift detector (induced-drift benchmark)", styles["H3"])]
    rows = [["Metric", "single-KS baseline", "full battery"]]
    if has_eval(arts):
        for key, label in [("balanced_accuracy", "Balanced Acc ↑"), ("tpr", "TPR ↑"),
                           ("fpr", "FPR ↓"), ("precision", "Precision ↑")]:
            bv = detector_metric(arts, "baseline_single_ks", key)
            fv = detector_metric(arts, "full_battery", key)
            rows.append([label, f"{bv:.3f}" if bv is not None else "—",
                         f"{fv:.3f}" if fv is not None else "—"])
    else:
        rows.append(["run `evaluate`", "—", "—"])
    t = Table(rows, hAlign="LEFT", colWidths=[150, 130, 110])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b6cb0")),
                           ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 9),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")])]))
    flow += [t, Spacer(1, 6),
             Paragraph("Lower FPR is better (alarm-fatigue cost)."
                       + ("  Full battery >= baseline." if beats_baseline(arts) else ""), styles["Body"]),
             Spacer(1, 8)]

    # per-type recall table
    flow.append(Paragraph("Results — per-drift-type recall (baseline vs battery)", styles["H3"]))
    full = per_type_recall(arts, "full_battery") or {}
    base = per_type_recall(arts, "baseline_single_ks") or {}
    types = [t for t in (full.keys() if full else []) if t != "none"]
    prows = [["Drift type", "baseline", "full battery"]]
    if types:
        for ty in types:
            prows.append([ty, f"{base.get(ty, 0):.2f}", f"{full.get(ty, 0):.2f}"])
    else:
        prows.append(["run `evaluate`", "—", "—"])
    pt = Table(prows, hAlign="LEFT", colWidths=[180, 100, 110])
    pt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#553c9a")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 9),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0ecf8")])]))
    flow += [pt, Spacer(1, 4),
             Paragraph("<b>covariate_semantic</b> is the headline: embedding-MMD catches what "
                       "univariate length/word-count miss. <b>concept</b> needs the performance signal.",
                       styles["Body"]), Spacer(1, 8)]

    # monitored classifier table
    flow.append(Paragraph("Results — monitored classifier (held-out)", styles["H3"]))
    frows = [["Metric", "value"]]
    for key, label in [("accuracy", "Accuracy ↑"), ("macro_f1", "Macro-F1 ↑")]:
        v = clf_metric(arts, key)
        frows.append([label, f"{v:.3f}" if v is not None else "—"])
    rf = reference_macro_f1(arts)
    frows.append(["Reference macro-F1 (baseline)", f"{rf:.3f}" if rf is not None else "—"])
    ft = Table(frows, hAlign="LEFT", colWidths=[220, 120])
    ft.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f855a")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 9),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eaf5ee")])]))
    flow += [ft, Spacer(1, 6)]
    lat = latency(arts, "p50")
    if lat is not None:
        flow.append(Paragraph(f"Monitor latency: per-window p50 ≈ {lat:.0f} ms "
                              f"(p95 ≈ {latency(arts, 'p95') or 0:.0f} ms).", styles["Body"]))
    flow.append(Spacer(1, 8))
    return flow


def generate_report(cfg: AppConfig, title: Optional[str] = None, author: Optional[str] = None,
                    out_path: Optional[str] = None) -> str:
    title = title or cfg.project_title
    author = author or cfg.author
    arts = load_artifacts(cfg)
    out = Path(out_path) if out_path else run_dir() / "report" / "report.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    builtins = _builtin_sections(cfg, arts)

    def section_md(fname: str) -> str:
        doc = read_doc(fname)
        if doc.strip():
            lines = doc.splitlines()
            return "\n".join(lines[:42]) if len(lines) > 42 else doc
        return builtins.get(fname, "")

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer)
    except Exception as exc:
        logger.warning("reportlab unavailable (%s); writing markdown report", exc)
        md = f"# {title}\n\n{author} (Student {cfg.student_id})\n\n{_SUBTITLE}\n\n"
        for hd, fn in _SECTIONS:
            md += f"\n\n# {hd}\n" + section_md(fn)
        alt = out.with_suffix(".md")
        alt.write_text(md, encoding="utf-8")
        return str(alt)

    base = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle("T", parent=base["Title"], fontSize=22, leading=26),
        "H2": ParagraphStyle("H2", parent=base["Heading2"], textColor="#1a365d", spaceBefore=10),
        "H3": ParagraphStyle("H3", parent=base["Heading3"], textColor="#2b6cb0"),
        "Body": ParagraphStyle("B", parent=base["BodyText"], fontSize=9.5, leading=13),
        "Code": ParagraphStyle("C", parent=base["Code"], fontSize=7.5, leading=9, backColor="#f4f6f8"),
        "Meta": ParagraphStyle("M", parent=base["BodyText"], fontSize=11, leading=15),
    }
    try:
        built = dict(charts_mod.build_all(arts, out.parent / "charts", cfg.data.label_names))
    except Exception as exc:
        logger.info("charts skipped (%s)", exc)
        built = {}

    story: List[Any] = [
        Spacer(1, 5 * cm), Paragraph(title, styles["Title"]), Spacer(1, 1 * cm),
        Paragraph(f"<b>{author}</b> — Student {cfg.student_id}", styles["Meta"]),
        Paragraph("NLP in Industry — Final Assignment (P12)", styles["Meta"]),
        Paragraph(_SUBTITLE, styles["Meta"]),
        Paragraph(f"Generated {utc_now_iso()}", styles["Body"]),
        Paragraph(f"Monitored model: <b>{model_version(arts)}</b> (base {base_model(arts)}); "
                  f"embedder {embedder_name(arts)}", styles["Body"]),
    ]
    story.append(PageBreak())
    story += _results_tables(arts, styles)
    for name in ("detector", "per_type", "classifier", "errors"):
        if name in built:
            story += [Image(str(built[name]), width=13 * cm, height=7.0 * cm), Spacer(1, 6)]
    story.append(PageBreak())

    for heading, fname in _SECTIONS:
        story.append(Paragraph(heading, styles["H2"]))
        story += _md_to_flowables(section_md(fname), styles)
        story.append(Spacer(1, 10))

    try:
        SimpleDocTemplate(str(out), pagesize=A4, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                          leftMargin=1.8 * cm, rightMargin=1.8 * cm, title=title, author=author).build(story)
    except Exception as exc:
        logger.warning("reportlab build failed (%s); writing markdown report", exc)
        md = f"# {title}\n\n{author} (Student {cfg.student_id})\n\n{_SUBTITLE}\n\n"
        for hd, fn in _SECTIONS:
            md += f"\n\n# {hd}\n" + section_md(fn)
        alt = out.with_suffix(".md")
        alt.write_text(md, encoding="utf-8")
        return str(alt)
    logger.info("Report -> %s", out)
    return str(out)


__all__ = ["generate_report"]
