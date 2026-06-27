"""Command-line interface — the single entrypoint for the driftwatch system.

    driftwatch <command> [options]

Commands: data, train-reference, train-baseline, build-reference, tune, evaluate,
predict, monitor, demo-agent, serve, benchmark, error-analysis, monitor-log,
generate-report, generate-slides, autopilot, grade.

All console output is ASCII-only (Windows cp1252 safe); stdout stays pipeable JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .config import AppConfig, ensure_dirs, load_config
from .logging_utils import get_logger

logger = get_logger(__name__)

TITLE = "NLP Model Drift Detection & Monitoring System"
AUTHOR = "Le Dinh Minh Quan"


def _load(args) -> AppConfig:
    cfg = load_config(args.config) if getattr(args, "config", None) else AppConfig()
    ensure_dirs()
    return cfg


def _read_lines(val: str) -> List[str]:
    """A window of texts: a file (one per line) or a single inline text."""
    if not val:
        return []
    p = Path(val)
    if p.exists():
        return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [val]


def cmd_data(args):
    from .data.download_dataset import download_all
    print(json.dumps(download_all(_load(args)), indent=2, ensure_ascii=False))


def cmd_train_reference(args):
    from .training.train_reference import train_reference
    print(json.dumps(train_reference(_load(args), limit=args.limit, base_model=args.base_model), indent=2))


def cmd_train_baseline(args):
    from .training.train_baseline import train_baseline
    print(json.dumps(train_baseline(_load(args), limit=args.limit), indent=2))


def cmd_build_reference(args):
    from .training.build_reference import build_reference
    print(json.dumps(build_reference(_load(args), load_model=not args.fast), indent=2))


def cmd_tune(args):
    from .training.tune import tune
    print(json.dumps(tune(_load(args)), indent=2))


def cmd_evaluate(args):
    from .training.evaluate import evaluate
    print(json.dumps(evaluate(_load(args), load_model=not args.fast).get("summary", {}), indent=2))


def cmd_predict(args):
    from .agent.drift_agent import DriftMonitorAgent
    agent = DriftMonitorAgent(_load(args), load_model=not args.fast)
    texts = _read_lines(args.text)
    labels, conf, _ = agent.battery.model.predict_batch(texts)
    out = [{"text": t[:80], "label": int(l), "confidence": round(float(c), 4)}
           for t, l, c in zip(texts, labels, conf)]
    print(json.dumps(out, indent=2, ensure_ascii=False))


def cmd_monitor(args):
    from .agent.drift_agent import DriftMonitorAgent
    agent = DriftMonitorAgent(_load(args), load_model=not args.fast)
    texts = _read_lines(args.window)
    labels = None
    if args.labels:
        labels = [int(x) for x in args.labels.replace(",", " ").split()]
        if len(labels) != len(texts):
            labels = None
    job = agent.run(texts, labels, window_id=args.window_id or "cli", save=not args.no_save)
    print(json.dumps(job.to_dict(), indent=2, ensure_ascii=False))


def cmd_demo_agent(args):
    from .agent.drift_agent import DriftMonitorAgent
    from .data.dataset import load_eval_pool, items_to_pool, load_ood_texts
    from .data import drift_inject, samples
    cfg = _load(args)
    agent = DriftMonitorAgent(cfg, load_model=not args.fast)
    pool = items_to_pool(load_eval_pool(cfg))
    ood = (load_ood_texts(cfg) if cfg.data.use_hf else None) or samples.ood_texts()
    wsize = drift_inject.eval_window_size(cfg, len(pool))
    windows = drift_inject.build_eval_windows(cfg, pool, ood, n_per_type=2,
                                              window_size=wsize, seed=cfg.data.seed)
    agent.reset_history()
    for i, w in enumerate(windows[:12]):
        job = agent.run(w["texts"], w.get("labels"), window_id=f"w{i:02d}", save=False)
        print(f"[true={w['drift_type']:>18}] status={job.status.value:<17} "
              f"severity={job.severity:<8} action={job.recommendation:<14} "
              f"hypo={job.drift_type_hypothesis}")


def cmd_serve(args):
    import os
    import uvicorn
    if args.config:
        os.environ["DRIFTWATCH_INFER_CONFIG"] = str(args.config)
    target = "driftwatch.api.app_combined:app" if args.ui else "driftwatch.api.main:app"
    uvicorn.run(target, host=args.host, port=args.port, reload=False)


def cmd_benchmark(args):
    from .analysis.latency import benchmark
    print(json.dumps(benchmark(_load(args), n=args.n, warmup=args.warmup), indent=2))


def cmd_error_analysis(args):
    from .analysis.error_analysis import error_analysis
    print(json.dumps(error_analysis(_load(args)), indent=2, ensure_ascii=False))


def cmd_monitor_log(args):
    from .monitoring.drift_report import monitoring_report
    print(json.dumps(monitoring_report(_load(args), log_path=args.log), indent=2))


def cmd_generate_report(args):
    from .autoreport.report_pdf import generate_report
    print("Report ->", generate_report(_load(args), title=args.title, author=args.author))


def cmd_generate_slides(args):
    from .autoreport.slides_pptx import generate_slides
    print("Slides ->", generate_slides(_load(args), title=args.title, author=args.author))


def cmd_autopilot(args):
    from .automation.autopilot import run_autopilot
    print(json.dumps(run_autopilot(_load(args), title=args.title, author=args.author,
                                   train=not args.no_train, limit=args.limit), indent=2))


def cmd_grade(args):
    from .grading.checklist import build_checklist
    repo = Path(args.repo) if args.repo else Path(__file__).resolve().parents[2]
    print(json.dumps(build_checklist(repo), indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="driftwatch", description=TITLE)
    p.add_argument("--config", help="Path to a YAML config")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("data", help="prefetch/sanity-check the datasets (streaming probes)")
    sp.set_defaults(func=cmd_data)
    sp = sub.add_parser("train-reference", help="fine-tune the monitored reference classifier (macro-F1)")
    sp.add_argument("--limit", type=int, default=None); sp.add_argument("--base-model", default=None)
    sp.set_defaults(func=cmd_train_reference)
    sp = sub.add_parser("train-baseline", help="train the TF-IDF + LogReg reference baseline (no GPU)")
    sp.add_argument("--limit", type=int, default=None); sp.set_defaults(func=cmd_train_baseline)
    sp = sub.add_parser("build-reference", help="build + cache the reference-window baseline artifact")
    sp.add_argument("--fast", action="store_true"); sp.set_defaults(func=cmd_build_reference)
    sp = sub.add_parser("tune", help="calibrate alpha vs the no-drift control (target FPR)")
    sp.set_defaults(func=cmd_tune)
    sp = sub.add_parser("evaluate", help="evaluate the detectors (TPR/FPR/balanced-acc) + monitored model")
    sp.add_argument("--fast", action="store_true"); sp.set_defaults(func=cmd_evaluate)
    sp = sub.add_parser("predict", help="classify texts with the monitored model")
    sp.add_argument("--text", default=""); sp.add_argument("--fast", action="store_true")
    sp.set_defaults(func=cmd_predict)
    sp = sub.add_parser("monitor", help="run a drift check on a current window (file or inline text)")
    sp.add_argument("--window", required=True); sp.add_argument("--labels", default="")
    sp.add_argument("--window-id", default="cli"); sp.add_argument("--no-save", action="store_true")
    sp.add_argument("--fast", action="store_true"); sp.set_defaults(func=cmd_monitor)
    sp = sub.add_parser("demo-agent", help="play the induced-drift windows through the agent")
    sp.add_argument("--fast", action="store_true"); sp.set_defaults(func=cmd_demo_agent)
    sp = sub.add_parser("serve", help="start the FastAPI server (+ --ui for the Gradio dashboard)")
    sp.add_argument("--host", default="0.0.0.0"); sp.add_argument("--port", type=int, default=8000)
    sp.add_argument("--ui", action="store_true"); sp.set_defaults(func=cmd_serve)
    sp = sub.add_parser("benchmark", help="latency benchmark of the monitor agent")
    sp.add_argument("--n", type=int, default=20); sp.add_argument("--warmup", type=int, default=2)
    sp.set_defaults(func=cmd_benchmark)
    sp = sub.add_parser("error-analysis", help="per-drift-type detector confusion (missed / false alarm)")
    sp.set_defaults(func=cmd_error_analysis)
    sp = sub.add_parser("monitor-log", help="production monitoring report from the request log")
    sp.add_argument("--log", default=None); sp.set_defaults(func=cmd_monitor_log)
    sp = sub.add_parser("generate-report", help="generate the PDF report")
    sp.add_argument("--title", default=TITLE); sp.add_argument("--author", default=AUTHOR)
    sp.set_defaults(func=cmd_generate_report)
    sp = sub.add_parser("generate-slides", help="generate the PPTX slides")
    sp.add_argument("--title", default=TITLE); sp.add_argument("--author", default=AUTHOR)
    sp.set_defaults(func=cmd_generate_slides)
    sp = sub.add_parser("autopilot", help="one-button: train -> build-ref -> eval -> analysis -> report+slides")
    sp.add_argument("--title", default=TITLE); sp.add_argument("--author", default=AUTHOR)
    sp.add_argument("--no-train", action="store_true"); sp.add_argument("--limit", type=int, default=None)
    sp.set_defaults(func=cmd_autopilot)
    sp = sub.add_parser("grade", help="rubric completeness self-check")
    sp.add_argument("--repo", default=None); sp.set_defaults(func=cmd_grade)
    return p


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
