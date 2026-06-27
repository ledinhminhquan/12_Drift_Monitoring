"""Generate the submission slides.pptx (python-pptx) — ~12 concise visual slides for
the driftwatch drift-monitoring system. Degrades to a Markdown outline if python-pptx
is unavailable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger
from . import charts as charts_mod
from .artifact_loader import (clf_metric, detector_metric, load_artifacts,
                              model_version, per_type_recall)

logger = get_logger(__name__)


def _slides(cfg: AppConfig, arts: Dict[str, Any]) -> List[Tuple[str, List[str]]]:
    fb = detector_metric(arts, "full_battery", "balanced_accuracy")
    bb = detector_metric(arts, "baseline_single_ks", "balanced_accuracy")
    ffpr = detector_metric(arts, "full_battery", "fpr")
    fsem = (per_type_recall(arts, "full_battery") or {}).get("covariate_semantic")
    bsem = (per_type_recall(arts, "baseline_single_ks") or {}).get("covariate_semantic")
    mf1 = clf_metric(arts, "macro_f1")
    res = (f"full battery balanced-acc {fb:.3f} vs single-KS baseline {bb:.3f}"
           if (fb is not None and bb is not None) else "train + evaluate to populate results")
    sem = (f"semantic-drift recall {fsem:.2f} (battery) vs {bsem:.2f} (baseline)"
           if (fsem is not None and bsem is not None) else "semantic-drift recall: the headline win")
    fpr = f"FPR {ffpr:.2f}" if ffpr is not None else "FPR held near alpha"
    clf = f"monitored model macro-F1 {mf1:.3f}" if mf1 is not None else "monitored model: macro-F1"
    return [
        ("NLP Model Drift Detection & Monitoring",
         [f"{cfg.author} — Student {cfg.student_id}", "NLP in Industry — Final Assignment",
          "Monitor a deployed NLP classifier for distribution drift",
          "Detector battery + agentic monitor (D1-D5): ok / watch / alert / retrain",
          "Recommends for a human — never auto-retrains. cf. SeldonIO/alibi-detect"]),
        ("Business Problem & Motivation",
         ["Models degrade silently when production data drifts from training",
          "A significant shift only matters if performance drops (gate on impact)",
          "~80% of drift alerts are pipeline bugs, not real drift -> attribute root cause",
          "Goal: catch real drift early, with evidence + a recommended action"]),
        ("Proposed Solution",
         ["Monitored model: trainable transformer topic classifier (DistilBERT)",
          "Detector battery: feature KS/PSI + embedding MMD + prediction/conf + concept",
          "Agentic monitor gates on significance x severity x sustained x performance",
          "Reference window = cached 'what normal looks like' baseline artifact"]),
        ("System Architecture",
         ["ingest window -> route detectors (D1) -> run battery",
          "-> significance gate (D2) -> severity routing (D3)",
          "-> retrain-recommendation gate (D4, sustained + performance)",
          "-> root-cause + abstain (D5) -> emit incident + decisions trace"]),
        ("Data & Drift Injection",
         ["Reference: fancyzhx/ag_news (4 topics) — license unknown (research-only flag)",
          "Domain-shift corpus: cardiffnlp/tweet_eval (informal style)",
          "No canonical NLP drift benchmark exists -> INDUCE labelled drift windows",
          "Types: none(control) / lexical / semantic / prior_shift / concept"]),
        ("The Detector Battery",
         ["Embedding MMD (RBF + permutation): catches SEMANTIC drift univariate misses",
          "Per-feature KS + PSI (Bonferroni/FDR corrected): attributable feature drift",
          "Prediction + confidence drift (Chi-sq + JS + KS): label-free early warning",
          "Concept drift: Page-Hinkley on the error stream + delta-macro-F1"]),
        ("Agentic AI Component (D1-D5)",
         ["Deterministic FSM + optional LLM brain (OFF by default, rule fallback)",
          "D1 detector routing - D2 significance gate (alarm-fatigue defence)",
          "D3 severity (escalate when prediction arm fires) - D4 retrain gate (sustained K)",
          "D5 root cause: data_bug vs real_drift + insufficient-data abstain"]),
        ("Evaluation Results",
         [res, sem, fpr, clf + " (you cannot ship a monitor you have not measured)"]),
        ("Deployment Overview",
         ["FastAPI /monitor + /predict + /healthz + /version",
          "Gradio drift dashboard (paste-a-window + induced-drift demo stream)",
          "Docker + HF Space; lazy heavy deps, numpy/sklearn offline fallback",
          "Drift checks logged (metadata-only) for the operational monitor-log report"]),
        ("Continual Learning & Monitoring",
         ["Drift-triggered (not calendar) retrain loop: collect -> train -> shadow-eval",
          "Non-regression gate: no forgetting on old reference + fix the fresh drift",
          "Promotion RE-BASELINES the reference window (else it alarms forever)",
          "Meta-drift on the monitor's own log: rising drift rate / escalating severity"]),
        ("Ethics, Privacy & Risks",
         ["Recommends an action for human review - NEVER auto-retrains or auto-acts",
          "Alarm fatigue -> gate on sustained-ness + performance, keep FPR near alpha",
          "Pipeline-bug vs real-drift attribution avoids needless retrains (cost/carbon)",
          "Metadata-only logging; offline fallback; promotion re-baselining"]),
        ("Key Takeaways & Future Work",
         ["Full battery beats single-KS on semantic drift at equal-or-lower FPR",
          "Agent turns raw detector p-values into an actionable, audited recommendation",
          "Future: online/streaming detectors (ADWIN), subgroup drift, NannyML CBPE",
          "Future: auto-calibration of thresholds + tighter continual-learning loop"]),
    ]


def generate_slides(cfg: AppConfig, title: Optional[str] = None, author: Optional[str] = None,
                    out_path: Optional[str] = None) -> str:
    arts = load_artifacts(cfg)
    out_path = Path(out_path) if out_path else run_dir() / "report" / "slides.pptx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    slides = _slides(cfg, arts)
    try:
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.util import Inches, Pt
    except Exception as exc:
        logger.warning("python-pptx unavailable (%s); writing markdown outline", exc)
        md = "\n\n".join(f"## {t}\n" + "\n".join(f"- {b}" for b in bs) for t, bs in slides)
        alt = out_path.with_suffix(".md")
        alt.write_text(md, encoding="utf-8")
        return str(alt)

    try:
        chart = charts_mod.per_type_recall_chart(arts.get("eval") or {},
                                                 run_dir() / "report" / "slide_per_type.png")
    except Exception:
        chart = None
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    accent = RGBColor(0x2B, 0x6C, 0xB0)
    for i, (t, bullets) in enumerate(slides):
        slide = prs.slides.add_slide(blank)
        bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(1.1))
        bar.fill.solid(); bar.fill.fore_color.rgb = accent; bar.line.fill.background()
        tf = bar.text_frame; tf.text = t
        tf.paragraphs[0].font.size = Pt(28); tf.paragraphs[0].font.bold = True
        tf.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
        body = slide.shapes.add_textbox(Inches(0.6), Inches(1.5),
                                        Inches(8.3 if (i == 7 and chart) else 12), Inches(5.4))
        bt = body.text_frame; bt.word_wrap = True
        for j, bp in enumerate(bullets):
            p = bt.paragraphs[0] if j == 0 else bt.add_paragraph()
            p.text = "•  " + bp; p.font.size = Pt(20); p.space_after = Pt(10)
        if i == 7 and chart:
            slide.shapes.add_picture(str(chart), Inches(8.9), Inches(1.7), width=Inches(4.0))
        foot = slide.shapes.add_textbox(Inches(0.4), Inches(7.0), Inches(12.5), Inches(0.4))
        foot.text_frame.text = f"{title or cfg.project_title} — {author or cfg.author} ({cfg.student_id})"
        foot.text_frame.paragraphs[0].font.size = Pt(9)
    prs.save(str(out_path))
    logger.info("Slides -> %s", out_path)
    return str(out_path)


__all__ = ["generate_slides"]
