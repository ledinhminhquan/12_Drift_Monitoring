"""Gradio drift-monitoring dashboard (lazy-imported).

A "paste a current window" tab (one text per line, optional labels) → the agent's
drift verdict + the per-detector report, and a "run the demo stream" tab that plays
the induced drift windows through the agent and shows severity over time. Gradio is
imported lazily so the package imports without it.
"""

from __future__ import annotations

from typing import Any, Optional

from ..config import AppConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)


def _agent(cfg: Optional[AppConfig] = None):
    from ..agent.drift_agent import DriftMonitorAgent
    return DriftMonitorAgent(cfg or AppConfig(), load_model=True)


def build_demo(cfg: Optional[AppConfig] = None):
    import gradio as gr
    cfg = cfg or AppConfig()
    agent = _agent(cfg)

    def monitor_window(text_block: str, label_block: str):
        texts = [t.strip() for t in (text_block or "").splitlines() if t.strip()]
        labels = None
        if label_block and label_block.strip():
            try:
                labels = [int(x) for x in label_block.replace(",", " ").split()]
                if len(labels) != len(texts):
                    labels = None
            except Exception:
                labels = None
        if not texts:
            return {"error": "paste at least one text (one per line)"}, "", {}
        job = agent.run(texts, labels, window_id="ui", save=False)
        sd = job.to_dict()
        head = {"status": sd["status"], "drift_detected": sd["drift_detected"],
                "severity": sd["severity"], "recommendation": sd["recommendation"],
                "root_cause": sd["root_cause"], "drift_type": sd["drift_type_hypothesis"],
                "top_features": sd["top_features"], "sustained": sd["sustained"],
                "perf_breach": sd["perf_breach"]}
        return head, sd["incident"], sd["report"]

    def run_demo_stream():
        from ..data.dataset import load_eval_pool, items_to_pool, load_ood_texts
        from ..data import drift_inject, samples
        pool = items_to_pool(load_eval_pool(cfg))
        ood = (load_ood_texts(cfg) if cfg.data.use_hf else None) or samples.ood_texts()
        wsize = drift_inject.eval_window_size(cfg, len(pool))
        windows = drift_inject.build_eval_windows(cfg, pool, ood, n_per_type=2,
                                                  window_size=wsize, seed=cfg.data.seed)
        agent.reset_history()
        rows = []
        for i, w in enumerate(windows[:16]):
            job = agent.run(w["texts"], w.get("labels"), window_id=f"w{i:02d}", save=False)
            rows.append([i, w["drift_type"], job.status.value, job.severity,
                         job.recommendation, job.drift_type_hypothesis])
        return rows

    with gr.Blocks(title=cfg.serving.api_title) as demo:
        gr.Markdown(f"# {cfg.serving.api_title}\n"
                    "Detect drift between the **reference** (training) distribution and a "
                    "**current** window. The agent recommends an action — it never auto-retrains.")
        with gr.Tab("Monitor a window"):
            txt = gr.Textbox(label="Current window — one text per line", lines=8)
            lab = gr.Textbox(label="Optional gold labels (space/comma-separated, 0..3)", lines=1)
            btn = gr.Button("Run drift check", variant="primary")
            verdict = gr.JSON(label="Verdict")
            incident = gr.Textbox(label="Incident summary")
            report = gr.JSON(label="Detector report")
            btn.click(monitor_window, [txt, lab], [verdict, incident, report])
        with gr.Tab("Demo stream (induced drift)"):
            run_btn = gr.Button("Play induced drift windows")
            table = gr.Dataframe(headers=["#", "true_type", "status", "severity",
                                          "recommendation", "hypothesis"],
                                 label="Severity over windows")
            run_btn.click(run_demo_stream, None, table)
    return demo


def launch(cfg: Optional[AppConfig] = None, host: str = "0.0.0.0", port: int = 7860):
    demo = build_demo(cfg)
    demo.launch(server_name=host, server_port=port)


__all__ = ["build_demo", "launch"]
