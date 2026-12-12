"""Drift statistics: Population Stability Index and two-sample Kolmogorov-Smirnov test."""
from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp

PSI_MODERATE = 0.10
PSI_MAJOR = 0.25


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """PSI = sum (cur% - ref%) * ln(cur% / ref%) over quantile bins of the reference sample."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)constant reference
        edges = np.array([reference.min() - 1e-9, reference.max() + 1e-9])
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(reference, edges)[0] / len(reference)
    c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_level(value: float) -> str:
    if value >= PSI_MAJOR:
        return "major"
    if value >= PSI_MODERATE:
        return "moderate"
    return "stable"


def drift_report(reference: dict[str, np.ndarray], current: dict[str, np.ndarray], alpha: float = 0.01) -> dict:
    """PSI + KS for every monitored feature; KS uses a Bonferroni-corrected threshold."""
    out = {}
    thr = alpha / max(len(reference), 1)
    for name in reference:
        ks = ks_2samp(reference[name], current[name])
        p = psi(reference[name], current[name])
        out[name] = {"psi": p, "psi_level": psi_level(p), "ks_stat": float(ks.statistic),
                     "ks_pvalue": float(ks.pvalue), "ks_drift": bool(ks.pvalue < thr)}
    return out
