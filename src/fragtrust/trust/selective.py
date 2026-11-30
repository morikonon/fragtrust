"""Selective classification: risk-coverage curves, AURC and accuracy-targeted abstention thresholds."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import binom

GRID_LEVELS = 1000
GRID_SOURCE = "val_a quantiles"
# The first (strictest) hypothesis must have an accepted calibration set of at least m_min, or the
# fixed sequence ends at once; asking for twice m_min in expectation makes a shortfall negligible.
START_MARGIN = 2


def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coverage and error rate when accepting the k most confident samples, k = 1..n."""
    order = np.argsort(-conf, kind="stable")
    accepted = np.arange(1, len(conf) + 1)
    return accepted / len(conf), np.cumsum(~correct[order]) / accepted


def aurc(conf: np.ndarray, correct: np.ndarray) -> float:
    return float(risk_coverage(conf, correct)[1].mean())


def ltt_min_size(target_acc: float, delta: float) -> int:
    """Smallest accepted set that can pass the binomial test at all (only with zero errors)."""
    if not 0 < target_acc < 1:
        raise ValueError("target_acc must be in (0, 1)")
    return int(np.ceil(np.log(delta) / np.log1p(-(1.0 - target_acc))))


def meets_target(selective_accuracy: float | None, target_acc: float) -> bool:
    """Abstaining on everything answers nothing, so it does not meet a target."""
    return selective_accuracy is not None and selective_accuracy >= target_acc


def threshold_grid(ref_conf: np.ndarray, n_cal: int, target_acc: float, delta: float, levels: int = GRID_LEVELS) -> np.ndarray:
    """Candidate thresholds, strictest first, fixed before the calibration data are seen.

    Quantiles of reference confidences (a split independent of the calibration set) at accepted
    shares k / levels; shares whose expected calibration set is below START_MARGIN * m_min are left
    out. Depends only on the reference split, the calibration size, the target and delta.
    """
    shares = np.arange(1, levels + 1) / levels
    shares = shares[shares * n_cal >= START_MARGIN * ltt_min_size(target_acc, delta)]
    ranked = np.sort(ref_conf)[::-1]
    return np.unique(ranked[np.ceil(shares * len(ranked)).astype(np.int64) - 1])[::-1]


def ltt_threshold(conf: np.ndarray, correct: np.ndarray, grid: np.ndarray, target_acc: float, delta: float) -> float | None:
    """Learn-then-Test fixed-sequence testing (Angelopoulos et al., Theorem 1 with Proposition 3).

    H_j: the selective error at threshold grid[j] exceeds 1 - target. p_j is the exact binomial tail
    of the errors among the n_j calibration samples with confidence >= grid[j] (valid given n_j).
    The grid is tested in order and the scan stops at the first p_j > delta; the last rejected
    threshold is returned, so it depends on the calibration data only through the test outcomes.
    None means no hypothesis was rejected: abstain on everything.
    """
    order = np.argsort(-conf, kind="stable")
    errors = np.r_[0, np.cumsum(~correct[order])]
    n = np.searchsorted(-conf[order], -grid, side="right")
    rejected = binom.cdf(errors[n], n, 1.0 - target_acc) <= delta
    passed = len(grid) if rejected.all() else int(np.argmin(rejected))
    return float(grid[passed - 1]) if passed else None


def empirical_threshold(conf: np.ndarray, correct: np.ndarray, target_acc: float) -> float | None:
    """Lowest threshold whose empirical selective accuracy reaches the target (no guarantee)."""
    order = np.argsort(-conf, kind="stable")
    ok = np.flatnonzero(np.cumsum(~correct[order]) / np.arange(1, len(conf) + 1) <= 1.0 - target_acc)
    return float(conf[order][ok[-1]]) if len(ok) else None


def apply_threshold(conf: np.ndarray, correct: np.ndarray, threshold: float | None) -> dict[str, Any]:
    accepted = conf >= threshold if threshold is not None else np.zeros(len(conf), dtype=bool)
    n_accepted = int(accepted.sum())
    return {
        "threshold": threshold,
        "answered": n_accepted,
        "coverage": n_accepted / len(conf),
        "selective_accuracy": float(correct[accepted].mean()) if n_accepted else None,
    }


def selective_report(
    ref_conf: np.ndarray,
    cal_conf: np.ndarray,
    cal_correct: np.ndarray,
    test_conf: np.ndarray,
    test_correct: np.ndarray,
    targets: tuple[float, ...],
    delta: float,
) -> dict[str, Any]:
    """Thresholds fitted on calibration data (LTT grid from the reference split), evaluated once on test."""
    report: dict[str, Any] = {
        "aurc": aurc(test_conf, test_correct),
        "aurc_oracle": aurc(test_correct.astype(np.float64), test_correct),
        "n_cal": len(cal_conf),
        "ltt_grid": {"source": GRID_SOURCE, "levels": GRID_LEVELS},
        "targets": {},
    }
    for target in targets:
        grid = threshold_grid(ref_conf, len(cal_conf), target, delta)
        thresholds = {
            "empirical": empirical_threshold(cal_conf, cal_correct, target),
            "ltt": ltt_threshold(cal_conf, cal_correct, grid, target, delta),
        }
        entry = {}
        for method, threshold in thresholds.items():
            result = apply_threshold(test_conf, test_correct, threshold)
            entry[method] = {**result, "meets_target": meets_target(result["selective_accuracy"], target)}
        entry["ltt"] |= {"m_min": ltt_min_size(target, delta), "grid_size": len(grid)}
        report["targets"][f"{target:.2f}"] = entry
    return report
