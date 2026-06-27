"""The drift-monitoring agent + battery run offline: control vs induced drift, D1-D5."""

from __future__ import annotations

import random

from driftwatch.agent.drift_agent import DriftMonitorAgent
from driftwatch.agent import policy
from driftwatch.config import AppConfig
from driftwatch.data.dataset import items_to_pool, load_seed_items
from driftwatch.data import drift_inject, samples


def _agent(cfg):
    return DriftMonitorAgent(cfg, load_model=False)


def test_agent_offline_stack(cfg):
    agent = _agent(cfg)
    assert agent.battery.model.name == "tfidf-logreg"
    assert agent.battery.embedder.name == "hashing"
    assert agent.reference is not None and len(agent.reference.texts) > 0


def test_control_no_false_alarm(cfg):
    agent = _agent(cfg)
    pool = items_to_pool(load_seed_items())
    fa = 0
    for i in range(8):
        t, l = drift_inject.window_none(pool, 120, random.Random(i))
        if agent.run(t, l, save=False).drift_detected:
            fa += 1
    assert fa <= 1            # control should rarely (here never) false-alarm


def test_semantic_drift_detected_all_decisions(cfg):
    agent = _agent(cfg)
    pool = items_to_pool(load_seed_items())
    t, l = drift_inject.window_covariate_semantic(pool, samples.ood_texts(), 120, 1.0, random.Random(0))
    job = agent.run(t, l, save=False)
    sd = job.to_dict()
    assert sd["drift_detected"] is True
    assert "embedding" in sd["report"]["fired"]          # MMD catches semantic drift
    assert {d["id"] for d in sd["decisions"]} >= {"D1", "D2", "D3", "D4", "D5"}
    assert all(t["ok"] for t in sd["trace"])


def test_concept_drift_perf_breach(cfg):
    agent = _agent(cfg)
    pool = items_to_pool(load_seed_items())
    t, l = drift_inject.window_concept(pool, 120, {2: 3, 3: 2}, random.Random(1))
    job = agent.run(t, l, save=False)
    sd = job.to_dict()
    assert sd["drift_detected"] is True
    assert sd["perf_breach"] is True                      # only the performance signal catches concept drift
    assert "concept" in sd["report"]["fired"]


def test_insufficient_data_abstains(cfg):
    agent = _agent(cfg)
    job = agent.run(["one short text", "another one"], None, save=False)
    assert job.status.value == "insufficient_data"
    assert job.drift_detected is False


def test_policy_severity_and_retrain():
    cfg = AppConfig()
    # a report with embedding + prediction fired, broad feature drift -> severe
    report = {"available": True, "is_drift": True, "fired": ["feature", "embedding", "prediction"],
              "n_fired": 3, "frac_features_drifted": 0.5,
              "detectors": {"embedding": {"drift": True, "distance": 0.3},
                            "prediction": {"drift": True, "js_distance": 0.3, "label_drift": True},
                            "feature": {"drift": True, "n_features": 10, "n_drifted": 5,
                                        "drifted_features": ["char_length"], "per_feature": {}},
                            "concept": {"available": True, "delta_macro_f1": -0.2,
                                        "performance_severity": "alert", "drift": True}}}
    gate = policy.significance_gate(report, cfg.agent)
    assert gate["significant"] is True
    sev = policy.severity_routing(report, gate, cfg.drift)
    assert sev["severity"] == "severe"
    rec = policy.retrain_gate(report, "severe", [True, True, True], cfg.drift, cfg.agent)
    assert rec["recommendation"] == "retrain" and rec["perf_breach"] is True
    rc = policy.root_cause(report, gate, cfg.agent)
    assert rc["root_cause"] == "real_drift"
