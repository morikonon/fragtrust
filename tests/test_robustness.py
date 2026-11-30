import numpy as np
import pytest
from scipy.stats import binom
from sklearn.metrics import roc_auc_score

from fragtrust.runtime import read_json
from fragtrust.trust.calibration import ece
from fragtrust.trust.robustness import (
    METHODS,
    RankedScores,
    RobustnessOptions,
    _violation_summary,
    bootstrap,
    clopper_pearson,
    difficulty,
    ece_bins,
    holm,
    margin_threshold,
    prior_weights,
    resample_thresholds,
    robustness,
    shortfall,
    summary_table,
    sweep_table,
    weighted_ece,
    zipf_prior,
)
from fragtrust.trust.selective import empirical_threshold


def _scores(n, seed):
    """Calibrated confidences in [0.5, 1] with random class labels."""
    rng = np.random.default_rng(seed)
    conf = rng.uniform(0.5, 1.0, n)
    return conf, rng.random(n) < conf, rng.integers(0, 10, n)


def test_clopper_pearson_matches_closed_form_at_zero_and_contains_the_estimate():
    assert clopper_pearson(0, 100) == [0.0, pytest.approx(1 - 0.025 ** (1 / 100))]
    lo, hi = clopper_pearson(30, 100)
    assert lo < 0.3 < hi
    assert binom.sf(29, 100, lo) == pytest.approx(0.025)


def test_margin_threshold_is_stricter_than_empirical_and_its_lower_bound_reaches_the_target():
    conf, correct, _ = _scores(20_000, 0)
    target, delta = 0.95, 0.05
    margin = margin_threshold(conf, correct, target, delta)
    assert margin > empirical_threshold(conf, correct, target)
    accepted = conf >= margin
    errors, n = int((~correct[accepted]).sum()), int(accepted.sum())
    assert clopper_pearson(errors, n, 1 - 2 * delta)[1] <= 1 - target  # one-sided (1 - delta) error bound
    assert margin_threshold(conf[:10], correct[:10], 0.99, delta) is None


def test_holm_rejects_step_down():
    p = np.array([0.001, 0.04, 0.012, 0.5])
    assert holm(p, 0.05).tolist() == [True, False, True, False]
    assert not holm(np.array([0.03, 0.03]), 0.05).any()


def test_shortfall_counts_only_classes_significantly_below_target():
    n = np.array([10_000, 10_000, 10_000, 0])
    hits = np.array([9_490, 9_000, 9_600, 0])
    result = shortfall(hits, n, 0.95, 0.05, ["a", "b", "c", "d"])
    assert (result["classes"], result["naive"], result["significant"]) == (3, 2, 1)
    assert result["significant_classes"] == ["b"]
    assert result["worst"] == {"class": "b", "rate": 0.9, "n": 10_000}


def test_ranked_auroc_matches_sklearn_with_ties_and_reweighting_equals_repetition():
    rng = np.random.default_rng(1)
    neg, pos = rng.integers(0, 20, 300).astype(float), rng.integers(5, 25, 200).astype(float)
    labels = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    assert RankedScores(neg, pos).auroc() == pytest.approx(roc_auc_score(labels, np.r_[neg, pos]))
    w_neg, w_pos = rng.integers(0, 3, len(neg)).astype(float), rng.integers(0, 3, len(pos)).astype(float)
    repeated = roc_auc_score(np.r_[np.zeros(int(w_neg.sum())), np.ones(int(w_pos.sum()))],
                             np.r_[np.repeat(neg, w_neg.astype(int)), np.repeat(pos, w_pos.astype(int))])
    assert RankedScores(neg, pos).auroc(w_neg, w_pos) == pytest.approx(repeated)


def test_weighted_ece_with_unit_weights_is_the_ece_and_bootstrap_ci_contains_it():
    conf, correct, _ = _scores(5_000, 2)
    bins = ece_bins(conf, 15)
    assert weighted_ece(bins, conf, correct, np.ones(len(conf)), 15) == pytest.approx(ece(conf, correct, 15))
    result = bootstrap(lambda w: {"accuracy": float(w @ correct / w.sum())}, len(conf), 200, np.random.default_rng(0))
    lo, hi = result["accuracy"]["ci"]
    assert result["accuracy"]["value"] == pytest.approx(correct.mean())
    assert lo < correct.mean() < hi


def test_resampling_ltt_violates_at_most_delta_while_the_empirical_threshold_often_does():
    ref, cal, test = _scores(20_000, 3), _scores(20_000, 4), _scores(400_000, 5)
    result = resample_thresholds(ref[0], cal, test, (0.95,), 0.05, (5_000, 50_000), 60, np.random.default_rng(0))
    assert list(result) == ["5000", "20000"]
    for n, targets in result.items():
        entry = targets["0.95"]
        assert set(entry) == set(METHODS)
        assert entry["ltt"]["violation_rate"] <= 0.12
        assert entry["empirical"]["violation_rate"] >= 0.3
        assert entry["ltt"]["mean_coverage"] < entry["empirical"]["mean_coverage"]
        assert entry["ltt"]["violation_ci"][0] <= entry["ltt"]["violation_rate"] <= entry["ltt"]["violation_ci"][1]
        assert entry["empirical"]["test_shortfall_rate"] >= 0.3


def test_violation_is_judged_on_the_pool_and_the_test_shortfall_on_the_test_split():
    # draws: pool above target but test below; both below; no answers
    counts = np.array([[1000, 1000, 0], [991, 980, 0], [800, 800, 0], [791, 780, 0]])
    result = _violation_summary(counts, 1000, 0.99, 0.95)
    assert result["violation_rate"] == pytest.approx(1 / 3)
    assert result["test_shortfall_rate"] == pytest.approx(2 / 3)
    assert result["no_answers"] == pytest.approx(1 / 3)


def test_prior_weights_give_the_prior_as_class_mass():
    y = np.repeat(np.arange(5), [10, 20, 30, 40, 50])
    prior = zipf_prior(5, 1.0, np.random.default_rng(0))
    assert prior.sum() == pytest.approx(1.0) and sorted(prior)[-1] / sorted(prior)[0] == pytest.approx(5.0)
    assert np.bincount(y, prior_weights(y, prior)) == pytest.approx(prior)


def test_difficulty_reports_split_accuracy_and_a_two_proportion_test():
    correct = {"val_a": np.r_[np.ones(900), np.zeros(100)].astype(bool), "val_b": np.r_[np.ones(900), np.zeros(100)].astype(bool),
               "test": np.r_[np.ones(800), np.zeros(200)].astype(bool)}
    conf = {s: np.linspace(1, 0, len(c)) for s, c in correct.items()}
    result = difficulty(conf, correct, np.zeros(1000, dtype=int), {"0.95": 0.15, "0.99": None})
    assert result["val_a"]["accuracy"] == 0.9 and result["test"]["accuracy"] == 0.8
    assert result["val_minus_test"]["difference"] == pytest.approx(0.1) and result["val_minus_test"]["p_value"] < 1e-6
    assert list(result["at_ltt"]) == ["0.95"]
    assert result["at_ltt"]["0.95"]["val_b"]["accuracy"] == 1.0
    assert result["at_ltt"]["0.95"]["test"]["accuracy"] == pytest.approx(800 / 850)


def test_robustness_runs_on_an_analysed_run_and_builds_tables(trained):
    run = trained.run("cnn_s0")
    report = robustness(run, RobustnessOptions(reps=5, zipf_seeds=(0, 1)))
    assert read_json(run / "analysis" / "robustness.json")["run"] == "cnn_s0"
    trust = read_json(run / "analysis" / "trust.json")
    for key, methods in report["fixed_split"].items():
        for method in ("ltt", "empirical"):
            assert methods[method]["threshold"] == trust["selective"]["msp"]["targets"][key][method]["threshold"]
    assert list(report["resampling"]) == [str(trust["selective"]["msp"]["n_cal"])]
    assert report["ciphertext"]["references"]["all"]["msp"]["auroc"] == pytest.approx(trust["ood"]["ood_aes_ctr"]["auroc"]["msp"])
    expected = {k: v["classes_below_target"] for k, v in trust["conformal"].items()}
    assert {k: v["naive"] for k, v in report["shortfall"]["conformal"].items()} == expected
    assert len(summary_table([report])) == 1
    assert len(sweep_table([report])) == len(METHODS) * 2
