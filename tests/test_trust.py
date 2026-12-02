import numpy as np
import pytest
from helpers import calibrated_sample
from scipy.special import softmax
from scipy.stats import binom

from fragtrust.trust.calibration import brier, ece, fit_temperature, reliability
from fragtrust.trust.analyze import duplicate_effect, entropy_bin_selective
from fragtrust.trust.conformal import METHODS, ConformalPredictor, conformal_quantile, set_metrics
from fragtrust.trust.ood import anomaly_score, auroc
from fragtrust.trust.selective import (
    apply_threshold,
    aurc,
    empirical_threshold,
    ltt_min_size,
    ltt_threshold,
    selective_report,
    threshold_grid,
)


def _bernoulli_confidence(n, rng):
    conf = rng.uniform(0.3, 1.0, n)
    return conf, rng.random(n) < conf


def test_ece_is_small_when_calibrated_and_large_when_overconfident():
    rng = np.random.default_rng(0)
    conf, correct = _bernoulli_confidence(200_000, rng)
    assert ece(conf, correct) < 0.01
    assert ece(conf, correct, adaptive=True) < 0.01
    overconfident = np.full(100_000, 0.9)
    assert ece(overconfident, rng.random(100_000) < 0.6) == pytest.approx(0.3, abs=0.01)


def test_adaptive_bins_have_equal_mass():
    conf = np.random.default_rng(1).beta(5, 1, 1500)
    counts = reliability(conf, conf > 0.5, n_bins=15, adaptive=True)["count"]
    assert counts.min() == counts.max() == 100


def test_temperature_scaling_recovers_true_temperature():
    rng = np.random.default_rng(2)
    logits = rng.normal(0, 3, (50_000, 10))
    p = softmax(logits / 2.0, axis=1)
    y = (p.cumsum(axis=1) > rng.random((len(p), 1))).argmax(axis=1)
    assert fit_temperature(logits, y) == pytest.approx(2.0, rel=0.05)


def test_brier_bounds():
    y = np.array([0, 1, 2])
    assert brier(np.eye(3), y) == pytest.approx(0.0)
    assert brier(np.full((3, 4), 0.25), y) == pytest.approx(0.75)


def test_aurc_is_minimal_for_perfect_ranking():
    rng = np.random.default_rng(3)
    correct = rng.random(10_000) < 0.8
    assert aurc(correct.astype(float), correct) < aurc(rng.random(10_000), correct)


def test_ltt_threshold_meets_target_on_fresh_data():
    rng = np.random.default_rng(4)
    ref_conf, _ = _bernoulli_confidence(20_000, rng)
    cal_conf, cal_correct = _bernoulli_confidence(20_000, rng)
    test_conf, test_correct = _bernoulli_confidence(200_000, rng)
    grid = threshold_grid(ref_conf, len(cal_conf), 0.95, 0.05)
    tau_ltt = ltt_threshold(cal_conf, cal_correct, grid, 0.95, 0.05)
    tau_emp = empirical_threshold(cal_conf, cal_correct, 0.95)
    assert tau_ltt is not None and tau_ltt >= tau_emp
    result = apply_threshold(test_conf, test_correct, tau_ltt)
    assert result["selective_accuracy"] >= 0.95
    assert 0 < result["coverage"] < 1


def test_threshold_is_none_when_target_is_unreachable():
    conf = np.linspace(0, 1, 1000)
    wrong = np.zeros(1000, dtype=bool)
    assert ltt_threshold(conf, wrong, threshold_grid(conf, 1000, 0.9, 0.05), 0.9, 0.05) is None
    assert empirical_threshold(conf, wrong, 0.9) is None
    assert apply_threshold(conf, wrong, None)["coverage"] == 0


def test_grid_is_fixed_by_the_reference_split_and_strictest_first():
    rng = np.random.default_rng(8)
    ref = rng.uniform(0.3, 1.0, 5_000)
    grid = threshold_grid(ref, 10_000, 0.99, 0.05)
    assert (np.diff(grid) < 0).all() and np.isin(grid, ref).all()
    # strictest candidate accepts about 2 * m_min of 10,000 calibration blocks
    assert (ref >= grid[0]).mean() == pytest.approx(2 * 299 / 10_000, abs=1e-3)
    assert grid[-1] == ref.min()
    assert len(threshold_grid(ref, 2 * 299 - 1, 0.99, 0.05)) == 0


def test_ltt_threshold_depends_on_calibration_data_only_through_test_outcomes():
    rng = np.random.default_rng(9)
    ref, _ = _bernoulli_confidence(5_000, rng)
    conf, correct = _bernoulli_confidence(5_000, rng)
    grid = threshold_grid(ref, len(conf), 0.95, 0.05)
    tau = ltt_threshold(conf, correct, grid, 0.95, 0.05)
    assert tau in grid
    # moving every confidence to the lower edge of its grid cell keeps n_j and the errors of every
    # hypothesis, so the outcome cannot change, although every calibration value does
    edge = np.searchsorted(-grid, -conf, side="left")
    moved = np.where(edge < len(grid), grid[np.minimum(edge, len(grid) - 1)], conf / 2)
    assert not np.isin(conf, moved).all()
    assert ltt_threshold(moved, correct, grid, 0.95, 0.05) == tau


def test_ltt_selective_error_exceeds_target_in_at_most_delta_of_repetitions():
    rng = np.random.default_rng(10)
    target, delta, reps = 0.95, 0.05, 300
    population = calibrated_sample(400_000, 3, rng)[0].max(axis=1)
    descending = np.sort(population)[::-1]
    # calibrated: P(correct | confidence c) = c, so the selective error above a threshold is mean(1 - c)
    error_above = np.cumsum(1 - descending) / np.arange(1, len(descending) + 1)

    def true_error(tau: float) -> float:
        return float(error_above[np.searchsorted(-descending, -tau, side="right") - 1])

    violations = {"ltt": 0, "empirical": 0}
    found = 0
    for _ in range(reps):
        ref = calibrated_sample(2_000, 3, rng)[0].max(axis=1)
        p, y = calibrated_sample(2_000, 3, rng)
        conf, correct = p.max(axis=1), p.argmax(axis=1) == y
        tau = ltt_threshold(conf, correct, threshold_grid(ref, len(conf), target, delta), target, delta)
        found += tau is not None
        violations["ltt"] += tau is not None and true_error(tau) > 1 - target
        violations["empirical"] += true_error(empirical_threshold(conf, correct, target)) > 1 - target
    assert found > 0.9 * reps
    assert violations["ltt"] / reps <= delta + 2.33 * np.sqrt(delta * (1 - delta) / reps)
    assert violations["empirical"] / reps > 0.25


@pytest.mark.parametrize(("target", "expected"), [(0.95, 59), (0.99, 299)])
def test_ltt_min_size_is_the_smallest_set_passing_with_zero_errors(target, expected):
    m = ltt_min_size(target, 0.05)
    assert m == expected
    assert binom.cdf(0, m, 1 - target) <= 0.05 < binom.cdf(0, m - 1, 1 - target)


def test_target_is_not_met_without_answers():
    rng = np.random.default_rng(7)
    conf, correct = _bernoulli_confidence(200, rng)
    split = {s: conf for s in ("val_a", "val_b", "test")}
    report = selective_report(split, {s: correct for s in split}, (0.99,), 0.05)
    ltt = report["targets"]["0.99"]["ltt"]
    assert report["n_cal"] == 200 < ltt["m_min"] == 299
    assert ltt["threshold"] is None and ltt["answered"] == 0
    assert ltt["meets_target"] is False
    assert ltt["val_b"] == {"answered": 0, "coverage": 0.0, "selective_accuracy": None}
    assert ltt["grid_size"] == 0 and report["ltt_grid"] == {"source": "val_a quantiles", "levels": 1000}


def test_thresholds_record_validation_accuracy_and_coverage():
    rng = np.random.default_rng(8)
    conf, correct = {}, {}
    for split, n in (("val_a", 20_000), ("val_b", 20_000), ("test", 30_000)):
        conf[split], correct[split] = _bernoulli_confidence(n, rng)
    report = selective_report(conf, correct, (0.95,), 0.05)
    for method, entry in report["targets"]["0.95"].items():
        assert entry["threshold"] is not None, method
        for split in ("val_a", "val_b"):
            expected = apply_threshold(conf[split], correct[split], entry["threshold"])
            assert entry[split] == {k: expected[k] for k in ("answered", "coverage", "selective_accuracy")}
    assert report["targets"]["0.95"]["empirical"]["val_b"]["selective_accuracy"] >= 0.95
    assert report["targets"]["0.95"]["ltt"]["val_b"]["selective_accuracy"] >= 0.95


def test_conformal_sets_reach_nominal_coverage():
    rng = np.random.default_rng(5)
    cal_p, cal_y = calibrated_sample(5_000, 10, rng)
    test_p, test_y = calibrated_sample(40_000, 10, rng)
    for method in METHODS:
        cp = ConformalPredictor(method, alpha=0.1).fit(cal_p, cal_y, rng)
        metrics, per_class = set_metrics(cp.predict(test_p, rng), test_y, 0.9)
        assert 0.885 <= metrics["coverage"] <= 0.92, (method, metrics)
        assert len(per_class) == 10


def test_conformal_quantile_is_infinite_for_tiny_calibration_sets():
    assert conformal_quantile(np.array([0.1, 0.2, 0.3]), alpha=0.05) == float("inf")


def test_ood_scores_separate_confident_from_flat_logits():
    rng = np.random.default_rng(6)
    confident = rng.normal(0, 1, (500, 5))
    confident[:, 0] += 8
    flat = rng.normal(0, 0.1, (500, 5))
    for kind in ("msp", "entropy", "energy"):
        assert auroc(anomaly_score(confident, 1.0, kind), anomaly_score(flat, 1.0, kind)) > 0.99


def test_duplicate_effect_splits_test_metrics_by_duplicate_mask():
    y = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([0, 0, 1, 1, 2, 0])
    conf = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.5])
    masks = {"official_train": np.array([1, 1, 1, 1, 0, 0], bool), "subset_train": np.zeros(6, bool)}
    report = duplicate_effect(y, pred, conf, masks, n_bins=10)

    official = report["official_train"]
    assert official["duplicated"] == {"n": 4, "accuracy": 1.0, "macro_f1": 1.0, "ece": 0.0}
    assert official["without"]["n"] == 2 and official["without"]["accuracy"] == 0.5
    assert official["without"]["macro_f1"] == pytest.approx(2 / 3)
    assert official["all"]["accuracy"] == pytest.approx(5 / 6)
    assert official["all_minus_without"]["accuracy"] == pytest.approx(5 / 6 - 0.5)
    subset = report["subset_train"]
    assert subset["duplicated"] == {"n": 0, "accuracy": None, "macro_f1": None, "ece": None}
    assert subset["without"] == subset["all"] and subset["all_minus_without"]["accuracy"] == 0.0
    with pytest.raises(ValueError):
        duplicate_effect(y, pred, conf, {"official_train": np.zeros(5, bool)}, n_bins=10)


def test_entropy_bins_report_what_the_ltt_threshold_labels_inside_each_bin():
    entropy = np.array([0.5, 0.5, 7.96, 7.97, 7.98, 8.0, 7.95])
    conf = np.array([0.99, 0.4, 0.99, 0.99, 0.2, 0.99, 0.99])
    correct = np.array([1, 0, 1, 0, 0, 0, 1], bool)
    report = entropy_bin_selective(entropy, conf, correct, (0, 1, 7.95, 8.001), {"0.99": 0.9, "0.95": None})
    assert list(report) == ["0", "7.95"]  # the empty bin [1, 7.95) is left out
    top = report["7.95"]
    assert (top["lower"], top["upper"], top["n"], top["accuracy"]) == (7.95, 8.001, 5, 0.4)
    assert top["ltt"]["0.99"] == {"answered": 4, "coverage": 0.8, "selective_accuracy": 0.5}
    assert top["ltt"]["0.95"] == {"answered": 0, "coverage": 0.0, "selective_accuracy": None}
    assert report["0"]["ltt"]["0.99"]["selective_accuracy"] == 1.0
