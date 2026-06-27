"""Pytest fixtures — force everything offline + a temp artifacts dir.

No network, no torch, no model downloads: the package degrades to the TF-IDF
reference model + hashing embedder + numpy detectors over the built-in seed.
"""

from __future__ import annotations

import os
import tempfile

import pytest

# point all artifacts at a temp dir + stay offline BEFORE any driftwatch import
_TMP = tempfile.mkdtemp(prefix="driftwatch-test-")
os.environ.setdefault("DRIFTWATCH_ARTIFACTS_DIR", _TMP)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture
def cfg():
    from driftwatch.config import AppConfig
    c = AppConfig()
    c.data.use_hf = False
    return c
