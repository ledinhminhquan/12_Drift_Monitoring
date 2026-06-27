"""Unit tests for the statistical primitives + the individual detectors."""

from __future__ import annotations

import numpy as np

from driftwatch.drift import stats as S
from driftwatch.drift import features as F


def test_ks_2samp_same_vs_shifted():
    rng = np.random.RandomState(0)
    a = rng.normal(0, 1, 500)
    b = rng.normal(0, 1, 500)
    c = rng.normal(3, 1, 500)
    d_same, p_same = S.ks_2samp(a, b)
    d_shift, p_shift = S.ks_2samp(a, c)
    assert p_same > 0.05          # same distribution -> not significant
    assert p_shift < 0.01         # shifted -> significant
    assert d_shift > d_same


def test_chi_square_homogeneity():
    chi2, p, dof = S.chi_square_test([50, 50, 50, 50], [50, 50, 50, 50])
    assert p > 0.5 and dof == 3
    chi2b, pb, _ = S.chi_square_test([10, 10, 10, 70], [25, 25, 25, 25])
    assert pb < 0.05 and chi2b > chi2


def test_psi_bands():
    rng = np.random.RandomState(1)
    ref = rng.normal(0, 1, 1000)
    same = rng.normal(0, 1, 1000)
    shifted = rng.normal(2, 1, 1000)
    assert S.psi(ref, same) < 0.1
    assert S.psi(ref, shifted) > 0.25
    assert S.psi_band(0.3) == "major" and S.psi_band(0.15) == "moderate" and S.psi_band(0.05) == "none"


def test_mmd_permutation():
    rng = np.random.RandomState(2)
    X = rng.normal(0, 1, (120, 8))
    Y = rng.normal(0, 1, (120, 8))
    Z = rng.normal(2, 1, (120, 8))
    same = S.mmd_permutation_test(X, Y, n_permutations=100)
    diff = S.mmd_permutation_test(X, Z, n_permutations=100)
    assert same["p_value"] > 0.05
    assert diff["p_value"] < 0.05
    assert diff["distance"] > same["distance"]


def test_correct_pvalues():
    pv = [0.001, 0.2, 0.04, 0.5, 0.9]
    bonf = S.correct_pvalues(pv, method="bonferroni", alpha=0.05)
    fdr = S.correct_pvalues(pv, method="fdr_bh", alpha=0.05)
    assert bonf["reject"][0] is True
    assert sum(fdr["reject"]) >= sum(bonf["reject"])  # FDR at least as powerful


def test_page_hinkley_detects_increase():
    ph = S.PageHinkley(delta=0.005, lambda_=5.0, min_instances=20)
    stream = [0.0] * 100 + [1.0] * 100        # error rate jumps mid-stream
    res = ph.run(stream)
    assert res["changed"] is True and res["change_index"] > 100
    ph2 = S.PageHinkley(delta=0.005, lambda_=5.0, min_instances=20)
    res2 = ph2.run([0.0] * 200)               # no change
    assert res2["changed"] is False


def test_features_shape_and_signal():
    mat, names = F.feature_matrix(["A sober factual sentence about the economy.",
                                   "OMG this is INSANE!!! 🔥🔥"])
    assert mat.shape == (2, len(F.FEATURE_NAMES))
    # the second text has higher non-ascii + uppercase ratios
    nai = names.index("non_ascii_ratio")
    assert mat[1, nai] > mat[0, nai]
