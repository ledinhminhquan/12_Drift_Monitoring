"""Drift-injection engine — the single source of labelled drift windows.

No canonical real-world NLP drift benchmark exists, so we *induce* drift of known
type and intensity from a clean labelled pool. The same engine feeds the dashboard
demo and the §6 detector-evaluation benchmark (which needs ground-truth
``(is_drift, drift_type, intensity)`` per window to measure TPR / FPR / delay).

Drift types
-----------
* ``none`` — i.i.d. bootstrap of the reference (the false-alarm control).
* ``covariate_lexical`` — char-level corruption: typos, truncation, case/punct
  stripping (surface features move; KS/PSI should fire).
* ``covariate_semantic`` — mix in stylistically/topically different text (the OOD
  pool); the headline case where embedding-MMD wins and univariate stats miss.
* ``prior_shift`` — resample to a skewed class prior (predicted-label dist moves).
* ``concept`` — keep the text but remap the *true* label (the model's concept is now
  wrong); only performance/Δmacro-F1 catches it — feature detectors are blind by design.

Everything is deterministic given a seed.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..config import AppConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)

Item = Dict[str, Any]   # {"text": str, "label": int}

_KEYBOARD_NEIGHBORS = {
    "a": "qsz", "b": "vgn", "c": "xdv", "d": "sfe", "e": "wrd", "f": "dgr",
    "g": "fht", "h": "gjy", "i": "ujo", "j": "hkn", "k": "jlm", "l": "ko",
    "m": "nk", "n": "bm", "o": "ipl", "p": "ol", "q": "wa", "r": "etf",
    "s": "adw", "t": "rgy", "u": "yhi", "v": "cb", "w": "qse", "x": "zc",
    "y": "tuh", "z": "xa",
}
_EMOJI = ["🔥", "😭", "💀", "🚀", "😤", "🙄", "📈", "📉", "🤡", "✨", "😅", "💸"]


# ─────────────────────────────────────────────────────────────────────────────
# Text corruption (covariate_lexical)
# ─────────────────────────────────────────────────────────────────────────────

def corrupt_text(text: str, severity: float, rng: random.Random) -> str:
    """Apply char-level noise + truncation + case/emoji at the given severity in [0,1]."""
    if not text:
        return text
    chars = list(text)
    out: List[str] = []
    for ch in chars:
        r = rng.random()
        if ch.lower() in _KEYBOARD_NEIGHBORS and r < severity * 0.15:
            out.append(rng.choice(_KEYBOARD_NEIGHBORS[ch.lower()]))  # adjacent-key typo
            continue
        if r < severity * 0.18:
            continue                                                 # deletion
        if r < severity * 0.20:
            out.append(ch); out.append(ch)                           # duplication
            continue
        out.append(ch)
    s = "".join(out)
    if severity >= 0.5:
        s = s.lower()
    if severity >= 0.25 and rng.random() < severity:
        s = s + " " + "".join(rng.choice(_EMOJI) for _ in range(rng.randint(1, 3)))
    if severity >= 0.5:  # truncate to a fraction of the words
        words = s.split()
        keep = max(3, int(len(words) * (1.0 - 0.5 * severity)))
        s = " ".join(words[:keep])
    return s


# ─────────────────────────────────────────────────────────────────────────────
# Window builders (each returns (texts, labels))
# ─────────────────────────────────────────────────────────────────────────────

def eval_window_size(cfg: AppConfig, pool_len: int) -> int:
    """A window size that works both offline (tiny seed) and on Colab (large pool).

    Capped at ``cfg.drift.window_size``; offline it tracks the pool size (no huge
    bootstrap of a 48-item seed) while staying above ``min_window``.
    """
    return int(min(cfg.drift.window_size, max(cfg.drift.min_window + 20, pool_len)))


def _sample(pool: Sequence[Item], size: int, rng: random.Random) -> List[Item]:
    if not pool:
        return []
    if len(pool) >= size:
        return rng.sample(list(pool), size)
    return [rng.choice(pool) for _ in range(size)]   # bootstrap with replacement


def window_none(pool: Sequence[Item], size: int, rng: random.Random) -> Tuple[List[str], List[int]]:
    s = _sample(pool, size, rng)
    return [x["text"] for x in s], [int(x["label"]) for x in s]


def window_covariate_lexical(pool: Sequence[Item], size: int, severity: float,
                             rng: random.Random) -> Tuple[List[str], List[int]]:
    s = _sample(pool, size, rng)
    return ([corrupt_text(x["text"], severity, rng) for x in s],
            [int(x["label"]) for x in s])


def window_covariate_semantic(pool: Sequence[Item], ood_texts: Sequence[str], size: int,
                              ratio: float, rng: random.Random) -> Tuple[List[str], List[int]]:
    """Mix ``ratio`` of OOD text into the window (OOD items keep the reference labels
    of the slot they replace — the input distribution shifts, not the label set)."""
    s = _sample(pool, size, rng)
    texts = [x["text"] for x in s]
    labels = [int(x["label"]) for x in s]
    if ood_texts:
        k = int(round(size * ratio))
        idx = rng.sample(range(size), min(k, size))
        for i in idx:
            texts[i] = rng.choice(list(ood_texts))
    return texts, labels


def window_prior_shift(pool: Sequence[Item], size: int, target_dist: Sequence[float],
                       num_labels: int, rng: random.Random) -> Tuple[List[str], List[int]]:
    by_label: Dict[int, List[Item]] = {c: [] for c in range(num_labels)}
    for x in pool:
        c = int(x["label"])
        if c in by_label:
            by_label[c].append(x)
    texts: List[str] = []
    labels: List[int] = []
    for c in range(num_labels):
        n_c = int(round(size * target_dist[c])) if c < len(target_dist) else 0
        bucket = by_label.get(c) or []
        if not bucket:
            continue
        for _ in range(n_c):
            x = rng.choice(bucket)
            texts.append(x["text"]); labels.append(c)
    if not texts:  # degenerate target -> fall back to i.i.d.
        return window_none(pool, size, rng)
    order = list(range(len(texts)))
    rng.shuffle(order)
    return [texts[i] for i in order], [labels[i] for i in order]


def window_concept(pool: Sequence[Item], size: int, mapping: Dict[int, int],
                   rng: random.Random) -> Tuple[List[str], List[int]]:
    """Keep the text, remap the TRUE label (concept drift). The reference model still
    predicts the old concept, so performance collapses while inputs look unchanged."""
    s = _sample(pool, size, rng)
    texts = [x["text"] for x in s]
    labels = [int(mapping.get(int(x["label"]), int(x["label"]))) for x in s]
    return texts, labels


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark builder
# ─────────────────────────────────────────────────────────────────────────────

def build_eval_windows(cfg: AppConfig, pool: Sequence[Item], ood_texts: Sequence[str],
                       *, n_per_type: int = 5, window_size: Optional[int] = None,
                       intensities: Sequence[float] = (0.25, 0.5, 1.0),
                       seed: Optional[int] = None) -> List[Dict[str, Any]]:
    """Build a balanced labelled set of drift windows for detector evaluation.

    Returns a list of ``{texts, labels, drift_type, is_drift, intensity}``. Equal
    numbers of ``none`` control windows are emitted so FPR is measurable.
    """
    size = window_size or cfg.drift.window_size
    num_labels = cfg.data.num_labels
    rng = random.Random(seed if seed is not None else cfg.data.seed)
    windows: List[Dict[str, Any]] = []

    def add(dtype: str, is_drift: bool, texts: List[str], labels: List[int], intensity: float):
        if texts:
            windows.append({"texts": texts, "labels": labels, "drift_type": dtype,
                            "is_drift": is_drift, "intensity": round(intensity, 3)})

    n_drift_types = 4  # lexical, semantic, prior, concept
    n_controls = n_per_type * n_drift_types
    for _ in range(n_controls):
        t, y = window_none(pool, size, rng)
        add("none", False, t, y, 0.0)

    for inten in intensities:
        for _ in range(n_per_type):
            t, y = window_covariate_lexical(pool, size, inten, rng)
            add("covariate_lexical", True, t, y, inten)
            t, y = window_covariate_semantic(pool, ood_texts, size, inten, rng)
            add("covariate_semantic", True, t, y, inten)
            # prior shift: concentrate mass on class 2 (Business) scaled by intensity
            base = 1.0 / num_labels
            heavy = base + (1.0 - base) * inten
            rest = (1.0 - heavy) / max(1, num_labels - 1)
            dist = [heavy if c == 2 else rest for c in range(num_labels)]
            t, y = window_prior_shift(pool, size, dist, num_labels, rng)
            add("prior_shift", True, t, y, inten)
        # concept: swap Business(2) <-> Sci/Tech(3) (intensity-independent flip)
        t, y = window_concept(pool, size, {2: 3, 3: 2}, rng)
        add("concept", True, t, y, 1.0)

    rng.shuffle(windows)
    logger.info("built %d eval windows (%d controls)", len(windows), n_controls)
    return windows


__all__ = ["corrupt_text", "window_none", "window_covariate_lexical",
           "window_covariate_semantic", "window_prior_shift", "window_concept",
           "build_eval_windows", "Item"]
