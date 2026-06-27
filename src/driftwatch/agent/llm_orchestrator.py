"""Optional LLM incident-summary brain (anthropic), with rule fallback.

Advisory only: turns the structured FSM verdict (severity, fired detectors, top
drifted features, recommendation, root cause) into a concise human-readable incident
note. Disabled by default; validates its own output and on any problem the caller
keeps the deterministic rule template. Default deployment makes zero paid API calls
and is fully deterministic. **Never changes a decision, invents a number, or triggers
an action** — it only narrates the rule verdict (the trace is the source of truth).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from ..config import AgentConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)


def rule_incident(verdict: Dict[str, Any]) -> str:
    """Deterministic incident summary from the FSM verdict (always available)."""
    if verdict.get("status") == "insufficient_data":
        return (f"[INSUFFICIENT DATA] window {verdict.get('window_id')} has "
                f"{verdict.get('n_current')} items — below the minimum to judge drift. "
                f"Gathering more data; no alert raised.")
    if not verdict.get("drift_detected"):
        return (f"[OK] window {verdict.get('window_id')}: no significant drift "
                f"({', '.join(verdict.get('active_detectors', [])) or 'no detectors'} clear). No action.")
    feats = ", ".join(verdict.get("top_features", []) or []) or "n/a"
    return (f"[DRIFT - {verdict.get('severity','?').upper()}] window {verdict.get('window_id')}: "
            f"{verdict.get('drift_type_hypothesis','drift')} detected by "
            f"{', '.join(verdict.get('report',{}).get('fired', []))}; root cause "
            f"'{verdict.get('root_cause')}'; top features [{feats}]. "
            f"Recommended action: {verdict.get('recommendation')} "
            f"(sustained={verdict.get('sustained')}, perf_breach={verdict.get('perf_breach')}). "
            f"Advisory only - a human reviews before any retrain.")


class LLMBrain:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self._client = None
        self._tried = False

    def available(self) -> bool:
        return bool(self.cfg.llm_fallback_enabled and os.environ.get(self.cfg.llm_api_key_env))

    def _get_client(self):
        if self._tried:
            return self._client
        self._tried = True
        try:
            import anthropic
            key = os.environ.get(self.cfg.llm_api_key_env)
            self._client = anthropic.Anthropic(api_key=key) if key else None
        except Exception as exc:
            logger.info("anthropic client unavailable (%s)", exc)
            self._client = None
        return self._client

    def summarize(self, verdict: Dict[str, Any]) -> str:
        """A human-readable incident note. Falls back to the rule template."""
        fallback = rule_incident(verdict)
        if not self.available():
            return fallback
        client = self._get_client()
        if client is None:
            return fallback
        prompt = (
            "You are an MLOps on-call assistant. Given a STRUCTURED drift-monitoring "
            "verdict, write a concise (2-3 sentence) incident summary + one runbook step. "
            "Use ONLY the fields given; do not invent numbers, features, or thresholds; do "
            "not change the recommendation. Label it advisory.\n\n"
            f"Verdict: severity={verdict.get('severity')}, drift_type={verdict.get('drift_type_hypothesis')}, "
            f"fired={verdict.get('report',{}).get('fired')}, root_cause={verdict.get('root_cause')}, "
            f"top_features={verdict.get('top_features')}, recommendation={verdict.get('recommendation')}, "
            f"sustained={verdict.get('sustained')}, perf_breach={verdict.get('perf_breach')}.\n\n"
            "Return ONLY the summary text.")
        try:
            msg = client.messages.create(model=self.cfg.llm_model, max_tokens=220, temperature=0.0,
                                         messages=[{"role": "user", "content": prompt}])
            text = "".join(getattr(b, "text", "") for b in msg.content).strip()
            return text or fallback
        except Exception as exc:
            logger.info("LLM summarize failed (%s)", exc)
            return fallback


__all__ = ["LLMBrain", "rule_incident"]
