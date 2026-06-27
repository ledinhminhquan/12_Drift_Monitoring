"""The drift-detection battery — the core of driftwatch.

Univariate feature drift (KS / Chi-square / PSI), multivariate embedding drift
(MMD with a permutation test), prediction / confidence drift, concept drift &
performance degradation (Page–Hinkley), and a classifier two-sample test (C2ST),
orchestrated by a :class:`DriftBattery` over reference vs current windows.
"""
