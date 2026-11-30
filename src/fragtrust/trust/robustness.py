"""Robustness of the trust results of one analysed run, from its saved logits (CPU only).

resampling   val_b and test pooled and redrawn per class (val_a, hence temperature and LTT grid, fixed):
             how often LTT, the empirical threshold and a Clopper-Pearson margin violate their target
             (on the pool, and as observed on the redrawn test split), at several calibration sizes
shortfall    classes below target by a one-sided binomial test with Holm correction, vs the naive count
ciphertext   AES-CTR probe against high-entropy test blocks only, MSP and byte entropy, bootstrap CIs
prior_shift  test reweighted to Zipf type mixes: realised accuracy of the answered blocks
bootstrap    95 % CIs over test blocks for accuracy, ECE and coverage / accuracy at the thresholds
difficulty   accuracy of val_a, val_b and test, two-proportion test val vs test
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta, binom, norm

from ..config import RunDir
from ..data.store import FragmentStore
from ..features import block_entropy
from ..report.numbers import rounded
from ..runtime import read_json, setup_logging, write_json
from .analyze import AnalysisOptions
from .calibration import probs
from .selective import empirical_threshold, ltt_threshold, threshold_grid

log = logging.getLogger(__name__)

METHODS = ("ltt", "empirical", "margin")
PROBE = "ood_aes_ctr"
# FFT-75 types whose blocks are compressed (archives, zip containers, compressed media, pdf streams),
# i.e. the in-distribution data a ciphertext detector must not flag.
COMPRESSED_TYPES = (
    "7z", "bz2", "gz", "xz", "zip", "rar", "deb", "rpm", "pkg", "dmg", "apk", "jar",
    "docx", "xlsx", "pptx", "epub", "pdf",
    "jpg", "heic", "png", "mp4", "mov", "mkv", "webm", "3gp", "ogv",
    "mp3", "m4a", "ogg", "flac", "wma",
)  # fmt: skip


@dataclass(frozen=True)
class RobustnessOptions:
    reps: int = 1000
    cal_sizes: tuple[int, ...] = (1_000, 5_000, 20_000, 75_000)
    entropy_floors: tuple[float, ...] = (7.9, 7.95)
    zipf_exponent: float = 1.0
    zipf_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    alpha: float = 0.05
    level: float = 0.95
    seed: int = 0


def clopper_pearson(k: int, n: int, level: float = 0.95) -> list[float]:
    """Exact two-sided confidence interval for a binomial proportion k / n."""
    a = (1 - level) / 2
    lo = float(beta.ppf(a, k, n - k + 1)) if k > 0 else 0.0
    hi = float(beta.ppf(1 - a, k + 1, n - k)) if k < n else 1.0
    return [lo, hi]


def margin_threshold(conf: np.ndarray, correct: np.ndarray, target_acc: float, delta: float) -> float | None:
    """Lowest threshold whose one-sided (1 - delta) Clopper-Pearson lower bound on the selective accuracy
    reaches the target.

    The bound reaches the target exactly when P(Bin(n, 1 - target) <= errors) <= delta. Every threshold
    is tested on its own, without correcting for the scan over all of them: a practitioner's margin,
    not a guarantee.
    """
    order = np.argsort(-conf, kind="stable")
    errors = np.cumsum(~correct[order])
    ok = np.flatnonzero(binom.cdf(errors, np.arange(1, len(conf) + 1), 1.0 - target_acc) <= delta)
    return float(conf[order][ok[-1]]) if len(ok) else None


def fit_thresholds(conf: np.ndarray, correct: np.ndarray, grid: np.ndarray, target_acc: float, delta: float) -> dict[str, float | None]:
    return {
        "ltt": ltt_threshold(conf, correct, grid, target_acc, delta),
        "empirical": empirical_threshold(conf, correct, target_acc),
        "margin": margin_threshold(conf, correct, target_acc, delta),
    }


class _Above:
    """Count of blocks and of correct blocks with confidence >= a threshold, in O(log n)."""

    def __init__(self, conf: np.ndarray, correct: np.ndarray):
        order = np.argsort(-conf, kind="stable")
        self._neg = -conf[order]
        self._hits = np.r_[0, np.cumsum(correct[order])]

    def __call__(self, threshold: float | None) -> tuple[int, int]:
        if threshold is None:
            return 0, 0
        n = int(np.searchsorted(self._neg, -threshold, side="right"))
        return n, int(self._hits[n])


def _accuracy_of_answers(answered: np.ndarray, hits: np.ndarray) -> np.ndarray:
    return np.divide(hits, answered, out=np.full(len(answered), np.nan), where=answered > 0)


def _violation_summary(counts: np.ndarray, n_test: int, target: float, level: float) -> dict[str, Any]:
    """counts: (4, reps) answered and correct blocks on the pool, then on the test split.

    A violation is a threshold whose selective accuracy on the pool, the population every draw comes
    from, is below the target: what LTT bounds by delta. The test shortfall is the same on the redrawn
    test split, i.e. what an evaluation sees; it is larger for thresholds just above the target,
    because val_b and test split one finite pool (a val_b with fewer errors leaves more in test).
    Abstaining on everything is neither (LTT's fallback when nothing can be certified) and is counted
    separately."""
    pool_acc, acc = _accuracy_of_answers(*counts[:2]), _accuracy_of_answers(*counts[2:])
    answered = counts[2]
    violated, short = (counts[0] > 0) & (pool_acc < target), (answered > 0) & (acc < target)
    answered_acc = acc[answered > 0]
    return {
        "reps": len(violated),
        "violation_rate": float(violated.mean()),
        "violation_ci": clopper_pearson(int(violated.sum()), len(violated), level),
        "test_shortfall_rate": float(short.mean()),
        "test_shortfall_ci": clopper_pearson(int(short.sum()), len(short), level),
        "no_answers": float((answered == 0).mean()),
        "mean_coverage": float(answered.mean() / n_test),
        "mean_selective_accuracy": float(answered_acc.mean()) if len(answered_acc) else None,
        "q05_selective_accuracy": float(np.quantile(answered_acc, 0.05)) if len(answered_acc) else None,
    }


def resample_thresholds(
    ref_conf: np.ndarray,
    cal: tuple[np.ndarray, np.ndarray, np.ndarray],
    test: tuple[np.ndarray, np.ndarray, np.ndarray],
    targets: tuple[float, ...],
    delta: float,
    sizes: tuple[int, ...],
    reps: int,
    rng: np.random.Generator,
    level: float = 0.95,
) -> dict[str, Any]:
    """Miss rates over redraws of the calibration/test partition of the pooled (conf, correct, y) splits.

    Every draw keeps the per-class sizes of both splits. A calibration size below the full one is a
    uniform subsample of the drawn calibration split; the test split stays the full complement, so all
    sizes are scored on the same test blocks. The grid is the one of `threshold_grid` (reference split only).
    """
    conf, correct, y = (np.r_[c, t] for c, t in zip(cal, test))
    members = [np.flatnonzero(y == c) for c in np.unique(y)]
    per_class = [int((cal[2] == c).sum()) for c in np.unique(y)]
    n_full, n_test = len(cal[0]), len(test[0])
    sizes = tuple(n for n in sorted(set(sizes)) if n < n_full) + (n_full,)
    grids = {(n, t): threshold_grid(ref_conf, n, t, delta) for n in sizes for t in targets}
    above_pool = _Above(conf, correct)
    counts = np.zeros((len(sizes), len(targets), len(METHODS), 4, reps), dtype=np.int64)
    start = time.monotonic()
    for r in range(reps):
        idx = np.concatenate([rng.choice(m, k, replace=False) for m, k in zip(members, per_class)])
        drawn = _Above(conf[idx], correct[idx])
        for i, n in enumerate(sizes):
            sub = idx if n == n_full else rng.choice(idx, n, replace=False)
            for j, t in enumerate(targets):
                for k, threshold in enumerate(fit_thresholds(conf[sub], correct[sub], grids[n, t], t, delta).values()):
                    pool = above_pool(threshold)
                    counts[i, j, k, :, r] = (*pool, *np.subtract(pool, drawn(threshold)))
        if (r + 1) % max(1, reps // 10) == 0:
            log.info("resampling: %d/%d draws (%.0f s)", r + 1, reps, time.monotonic() - start)
    return {
        str(n): {
            f"{t:.2f}": {
                method: _violation_summary(counts[i, j, k], n_test, t, level)
                for k, method in enumerate(METHODS)
            }
            for j, t in enumerate(targets)
        }
        for i, n in enumerate(sizes)
    }


def holm(p: np.ndarray, alpha: float) -> np.ndarray:
    """Holm step-down: which hypotheses are rejected at family-wise level alpha."""
    order = np.argsort(p, kind="stable")
    passed = p[order] <= alpha / (len(p) - np.arange(len(p)))
    k = len(p) if passed.all() else int(np.argmin(passed))
    reject = np.zeros(len(p), dtype=bool)
    reject[order[:k]] = True
    return reject


def shortfall(hits: np.ndarray, n: np.ndarray, target: float, alpha: float, names: list[str]) -> dict[str, Any]:
    """Classes below target: naive (point estimate below) vs significant (H0 rate >= target rejected by
    an exact one-sided binomial test, Holm-corrected over the classes). Classes with n = 0 are left out."""
    present = np.flatnonzero(n > 0)
    rate = hits[present] / n[present]
    significant = holm(binom.cdf(hits[present], n[present], target), alpha)
    worst = present[np.argmin(rate)] if len(present) else None
    return {
        "classes": len(present),
        "naive": int((rate < target).sum()),
        "significant": int(significant.sum()),
        "significant_classes": [names[c] for c in present[significant]],
        "worst": None if worst is None else {"class": names[worst], "rate": float(hits[worst] / n[worst]), "n": int(n[worst])},
    }


def _weights(n: int, rng: np.random.Generator) -> np.ndarray:
    """Multiplicities of one bootstrap resample of n items."""
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)


def _finite(value: float) -> float | None:
    return None if np.isnan(value) else float(value)


def _percentile_ci(values: np.ndarray, level: float) -> list[float | None]:
    """Percentile interval over the finite values (NaN: a resample where the statistic is undefined)."""
    values = values[~np.isnan(values)]
    if not len(values):
        return [None, None]
    a = 100 * (1 - level) / 2
    return [float(v) for v in np.percentile(values, [a, 100 - a])]


class RankedScores:
    """Negatives and positives on one shared sorted scale, so a bootstrap draw is only a reweighting."""

    def __init__(self, neg: np.ndarray, pos: np.ndarray):
        values, inverse = np.unique(np.r_[neg, pos], return_inverse=True)
        self.neg, self.pos, self.size = inverse[: len(neg)], inverse[len(neg) :], len(values)

    def auroc(self, w_neg: np.ndarray | None = None, w_pos: np.ndarray | None = None) -> float:
        neg = np.bincount(self.neg, w_neg, self.size)
        pos = np.bincount(self.pos, w_pos, self.size)
        below = np.cumsum(neg) - neg
        return float((pos * (below + 0.5 * neg)).sum() / (neg.sum() * pos.sum()))


def auroc_ci(neg: np.ndarray, pos: np.ndarray, reps: int, rng: np.random.Generator, level: float = 0.95) -> dict[str, Any]:
    """AUROC (positives score higher) with a percentile bootstrap resampling both groups separately."""
    ranked = RankedScores(neg, pos)
    draws = np.array([ranked.auroc(_weights(len(neg), rng), _weights(len(pos), rng)) for _ in range(reps)])
    return {"n_neg": len(neg), "n_pos": len(pos), "auroc": ranked.auroc(), "ci": _percentile_ci(draws, level)}


def ece_bins(conf: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-width (lo, hi] bin of every confidence, as in `calibration.reliability`."""
    return np.clip(np.ceil(conf * n_bins).astype(np.int64) - 1, 0, n_bins - 1)


def weighted_ece(bins: np.ndarray, conf: np.ndarray, correct: np.ndarray, w: np.ndarray, n_bins: int) -> float:
    gap = np.bincount(bins, w * (correct - conf), n_bins)
    return float(np.abs(gap).sum() / w.sum())


def bootstrap(stat: Callable[[np.ndarray], dict[str, float]], n: int, reps: int, rng: np.random.Generator, level: float = 0.95) -> dict[str, Any]:
    """Point value (unit weights) and percentile CI of every statistic of a weighted sample of n items."""
    point = stat(np.ones(n))
    draws = [stat(_weights(n, rng)) for _ in range(reps)]
    return {k: {"value": _finite(v), "ci": _percentile_ci(np.array([d[k] for d in draws]), level)} for k, v in point.items()}


def _selective(accepted: np.ndarray, correct: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Weighted coverage and accuracy of the accepted blocks (NaN when nothing is accepted)."""
    answered = w[accepted].sum()
    return float(answered / w.sum()), float(w[accepted & correct].sum() / answered) if answered else float("nan")


def zipf_prior(n_classes: int, exponent: float, rng: np.random.Generator) -> np.ndarray:
    """Type frequencies proportional to rank**-exponent, ranks assigned to classes at random."""
    prior = (rng.permutation(n_classes) + 1.0) ** -exponent
    return prior / prior.sum()


def prior_weights(y: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Per-block weights that turn the test class mix into `prior`."""
    return prior[y] / np.bincount(y, minlength=len(prior))[y]


def two_proportions(k1: int, n1: int, k2: int, n2: int) -> dict[str, float]:
    """Pooled two-proportion z-test, two-sided."""
    pooled = (k1 + k2) / (n1 + n2)
    diff = k1 / n1 - k2 / n2
    z = diff / np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    return {"difference": float(diff), "z": float(z), "p_value": float(2 * norm.sf(abs(z)))}


def _accuracy(correct: np.ndarray, level: float) -> dict[str, Any]:
    k = int(correct.sum())
    return {"n": len(correct), "accuracy": k / len(correct), "ci": clopper_pearson(k, len(correct), level)}


def difficulty(
    conf: dict[str, np.ndarray], correct: dict[str, np.ndarray], y_test: np.ndarray, ltt: dict[str, float | None], level: float = 0.95
) -> dict[str, Any]:
    """Accuracy of val_a, val_b and test; val (both halves) vs test over all blocks and over the blocks
    answered at each LTT threshold."""

    def compare(val_ok: np.ndarray, test_ok: np.ndarray) -> dict[str, float]:
        return two_proportions(int(val_ok.sum()), len(val_ok), int(test_ok.sum()), len(test_ok))

    report: dict[str, Any] = {s: _accuracy(ok, level) for s, ok in correct.items()}
    report["test_balanced_accuracy"] = float(np.mean([correct["test"][y_test == c].mean() for c in np.unique(y_test)]))
    report["val_minus_test"] = compare(np.r_[correct["val_a"], correct["val_b"]], correct["test"])
    report["at_ltt"] = {}
    for key, threshold in ltt.items():
        answered = {s: ok[conf[s] >= threshold] for s, ok in correct.items()} if threshold is not None else {}
        if answered and all(len(a) for a in answered.values()):
            report["at_ltt"][key] = {s: _accuracy(a, level) for s, a in answered.items()}
            report["at_ltt"][key]["val_minus_test"] = compare(np.r_[answered["val_a"], answered["val_b"]], answered["test"])
    return report


def robustness(run_path: Path, opts: RobustnessOptions = RobustnessOptions(), base: AnalysisOptions = AnalysisOptions()) -> dict[str, Any]:
    run = RunDir(run_path)
    out = run.path / "analysis"
    setup_logging(out / "robustness.log")
    trust = read_json(out / "trust.json")
    data = FragmentStore(run.config()["data"]["dir"])
    names = data.class_names
    rng = np.random.default_rng(opts.seed)
    temperature = trust["temperature"]
    targets, delta = base.targets, base.delta
    log.info("%s: robustness analysis, temperature %.4f from trust.json, %d draws", run.id, temperature, opts.reps)

    y = {s: data.y(s) for s in ("val_a", "val_b", "test")}
    conf, correct = {}, {}
    for s in (*y, PROBE):
        p = probs(run.logits(s), temperature)
        conf[s] = p.max(axis=1)
        if s in y:
            correct[s] = p.argmax(axis=1) == y[s]
    del p
    raw_test = probs(run.logits("test"))
    raw_conf, raw_correct = raw_test.max(axis=1), raw_test.argmax(axis=1) == y["test"]
    del raw_test
    report: dict[str, Any] = {"run": run.id, "temperature": temperature, "reps": opts.reps, "level": opts.level}

    thresholds = {
        f"{t:.2f}": fit_thresholds(conf["val_b"], correct["val_b"], threshold_grid(conf["val_a"], len(y["val_b"]), t, delta), t, delta)
        for t in targets
    }
    report["fixed_split"] = {}
    for key, fitted in thresholds.items():
        report["fixed_split"][key] = {}
        for method, threshold in fitted.items():
            accepted = conf["test"] >= threshold if threshold is not None else np.zeros(len(y["test"]), dtype=bool)
            coverage, accuracy = _selective(accepted, correct["test"], np.ones(len(accepted)))
            report["fixed_split"][key][method] = {"threshold": threshold, "coverage": coverage, "selective_accuracy": _finite(accuracy)}
        log.info("%s: fixed split, target %s: %s", run.id, key, ", ".join(
            f"{m} coverage {v['coverage']:.4f}" for m, v in report["fixed_split"][key].items()))

    log.info("%s: resampling val_b/test (%d draws, calibration sizes %s + full)", run.id, opts.reps, list(opts.cal_sizes))
    report["resampling"] = resample_thresholds(
        conf["val_a"], (conf["val_b"], correct["val_b"], y["val_b"]), (conf["test"], correct["test"], y["test"]),
        targets, delta, opts.cal_sizes, opts.reps, rng, opts.level,
    )
    for t in targets:
        full = report["resampling"][str(len(y["val_b"]))][f"{t:.2f}"]
        log.info("%s: at %.0f%% (full val_b) violation rate / test shortfall rate: %s", run.id, 100 * t,
                 ", ".join(f"{m} {v['violation_rate']:.3f} / {v['test_shortfall_rate']:.3f}" for m, v in full.items()))

    n_class = np.bincount(y["test"], minlength=len(names))
    class_coverage = pd.read_csv(out / "conformal_class_coverage.csv")
    n_listed = n_class[[names.index(c) for c in class_coverage["class"]]]
    report["shortfall"] = {"conformal": {}, "selective": {}}
    for name in class_coverage.columns[1:]:
        hits = np.zeros(len(names), dtype=np.int64)
        hits[[names.index(c) for c in class_coverage["class"]]] = np.rint(class_coverage[name].to_numpy() * n_listed)
        report["shortfall"]["conformal"][name] = shortfall(hits, n_class, float(name.split("@")[1]), opts.alpha, names)
    for key, fitted in thresholds.items():
        threshold = fitted["ltt"]
        accepted = conf["test"] >= threshold if threshold is not None else np.zeros(len(y["test"]), dtype=bool)
        hits = np.bincount(y["test"][accepted & correct["test"]], minlength=len(names))
        report["shortfall"]["selective"][f"ltt@{key}"] = shortfall(hits, np.bincount(y["test"][accepted], minlength=len(names)), float(key), opts.alpha, names)
    for kind, entries in report["shortfall"].items():
        log.info("%s: %s classes below target, naive / significant (Holm): %s", run.id, kind,
                 ", ".join(f"{k} {v['naive']}/{v['significant']}" for k, v in entries.items()))

    log.info("%s: AES-CTR probe vs high-entropy test blocks, %d bootstrap draws", run.id, opts.reps)
    entropy = {"test": data.test_entropy(), PROBE: block_entropy(data.x(PROBE))}
    scores = {"msp": {s: -conf[s] for s in ("test", PROBE)}, "byte_entropy": entropy}
    references = {"all": np.ones(len(y["test"]), dtype=bool)}
    compressed = [names.index(c) for c in COMPRESSED_TYPES if c in names]
    if compressed:
        references["compressed_types"] = np.isin(y["test"], compressed)
    references |= {f"entropy>={floor}": entropy["test"] >= floor for floor in opts.entropy_floors}
    report["ciphertext"] = {"probe": PROBE, "compressed_types": [names[c] for c in compressed], "references": {}}
    for ref, mask in references.items():
        if not mask.any():
            continue
        report["ciphertext"]["references"][ref] = {
            score: auroc_ci(s["test"][mask], s[PROBE], opts.reps, rng, opts.level) for score, s in scores.items()
        }
        log.info("%s: AUROC vs %s (%d blocks): %s", run.id, ref, int(mask.sum()), ", ".join(
            f"{k} {v['auroc']:.4f}" for k, v in report["ciphertext"]["references"][ref].items()))

    report["prior_shift"] = {"exponent": opts.zipf_exponent, "seeds": list(opts.zipf_seeds), "targets": {}}
    priors = [zipf_prior(len(names), opts.zipf_exponent, np.random.default_rng(s)) for s in opts.zipf_seeds]
    report["prior_shift"]["top_types"] = [[names[c] for c in np.argsort(-p)[:3]] for p in priors]
    for key, fitted in thresholds.items():
        report["prior_shift"]["targets"][key] = {}
        for method, threshold in fitted.items():
            accepted = conf["test"] >= threshold if threshold is not None else np.zeros(len(y["test"]), dtype=bool)
            realised = [_selective(accepted, correct["test"], prior_weights(y["test"], p)) for p in priors]
            accuracy = [_finite(a) for _, a in realised]
            answered = [a for a in accuracy if a is not None]
            report["prior_shift"]["targets"][key][method] = {
                "coverage": [c for c, _ in realised],
                "selective_accuracy": accuracy,
                "min_selective_accuracy": min(answered) if answered else None,
                "met": sum(a >= float(key) for a in answered),
            }
        log.info("%s: Zipf priors at %s: LTT accuracy of answers %s", run.id, key,
                 report["prior_shift"]["targets"][key]["ltt"]["selective_accuracy"])

    log.info("%s: bootstrap CIs over %d test blocks, %d draws", run.id, len(y["test"]), opts.reps)
    bins, raw_bins = ece_bins(conf["test"], base.ece_bins), ece_bins(raw_conf, base.ece_bins)
    accepted = {
        (key, method): conf["test"] >= t if t is not None else np.zeros(len(y["test"]), dtype=bool)
        for key, fitted in thresholds.items() for method, t in fitted.items()
    }

    def test_stats(w: np.ndarray) -> dict[str, float]:
        stats = {
            "accuracy": float(w @ correct["test"] / w.sum()),
            "ece": weighted_ece(bins, conf["test"], correct["test"], w, base.ece_bins),
            "ece_uncalibrated": weighted_ece(raw_bins, raw_conf, raw_correct, w, base.ece_bins),
        }
        for (key, method), acc in accepted.items():
            stats[f"{method}@{key}/coverage"], stats[f"{method}@{key}/selective_accuracy"] = _selective(acc, correct["test"], w)
        return stats

    report["bootstrap"] = bootstrap(test_stats, len(y["test"]), opts.reps, rng, opts.level)

    report["difficulty"] = difficulty(conf, correct, y["test"], {k: f["ltt"] for k, f in thresholds.items()}, opts.level)
    d = report["difficulty"]
    log.info("%s: accuracy val_a %.4f, val_b %.4f, test %.4f; val - test %.4f (p = %.2g)", run.id, d["val_a"]["accuracy"],
             d["val_b"]["accuracy"], d["test"]["accuracy"], d["val_minus_test"]["difference"], d["val_minus_test"]["p_value"])
    for key, at in d["at_ltt"].items():
        log.info("%s: answered at LTT %s: accuracy val_a %.4f, val_b %.4f, test %.4f; val - test p = %.2g", run.id, key,
                 at["val_a"]["accuracy"], at["val_b"]["accuracy"], at["test"]["accuracy"], at["val_minus_test"]["p_value"])

    write_json(out / "robustness.json", report)
    log.info("%s: wrote %s", run.id, out / "robustness.json")
    return report


def _pct(value: float | None, digits: int = 2) -> str:
    return "–" if value is None or np.isnan(value) else rounded(value, digits, 100)


def _pct_ci(value: float | None, ci: list[float], digits: int = 2) -> str:
    return f"{_pct(value, digits)} [{_pct(ci[0], digits)}, {_pct(ci[1], digits)}]"


def summary_table(reports: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per run: the headline number of every analysis (percent unless stated)."""
    rows = []
    for r in reports:
        full = r["resampling"][max(r["resampling"], key=int)]
        boot, diff = r["bootstrap"], r["difficulty"]
        row = {
            "Run": r["run"],
            "Val acc": _pct(np.mean([diff["val_a"]["accuracy"], diff["val_b"]["accuracy"]])),
            "Test acc [95% CI]": _pct_ci(boot["accuracy"]["value"], boot["accuracy"]["ci"]),
            "Val − test (pp), p": f"{_pct(diff['val_minus_test']['difference'])}, {diff['val_minus_test']['p_value']:.1g}",
            **{
                f"Val − test at LTT {_pct(float(k), 0)}% (pp), p": f"{_pct(v['val_minus_test']['difference'])}, {v['val_minus_test']['p_value']:.1g}"
                for k, v in diff["at_ltt"].items()
            },
            "ECE TS [95% CI]": f"{boot['ece']['value']:.4f} [{boot['ece']['ci'][0]:.4f}, {boot['ece']['ci'][1]:.4f}]",
        }
        for key, methods in full.items():
            for rate, label in (("violation_rate", "Violations"), ("test_shortfall_rate", "Test shortfall")):
                row[f"{label} {_pct(float(key), 0)}% (" + " / ".join(METHODS) + ")"] = " / ".join(
                    _pct(methods[m][rate], 1) for m in METHODS)
        aps = r["shortfall"]["conformal"].get("aps@0.95")
        if aps:
            row["APS 95% types below: naive / Holm"] = f"{aps['naive']} / {aps['significant']}"
        refs = r["ciphertext"]["references"]
        ref = next((k for k in refs if k.startswith("entropy>=")), "all")
        for score in ("msp", "byte_entropy"):
            a = refs[ref][score]
            row[f"AUROC AES vs {ref}, {score}"] = f"{a['auroc']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}]"
        for key, methods in r["prior_shift"]["targets"].items():
            row[f"Zipf worst LTT acc {_pct(float(key), 0)}%"] = _pct(methods["ltt"]["min_selective_accuracy"])
        rows.append(row)
    return pd.DataFrame(rows)


def sweep_table(reports: list[dict[str, Any]]) -> pd.DataFrame:
    """Calibration-size sweep: violation rate over redraws, mean coverage and mean accuracy of answers."""
    rows = []
    for r in reports:
        for n, targets in sorted(r["resampling"].items(), key=lambda kv: int(kv[0])):
            for key, methods in targets.items():
                for method in METHODS:
                    m = methods[method]
                    rows.append({
                        "Run": r["run"], "Target": f"{_pct(float(key), 0)}%", "n_cal": f"{int(n):,}", "Method": method,
                        "Violation rate [95% CI]": _pct_ci(m["violation_rate"], m["violation_ci"], 1),
                        "Test shortfall rate [95% CI]": _pct_ci(m["test_shortfall_rate"], m["test_shortfall_ci"], 1),
                        "No answers": _pct(m["no_answers"], 1),
                        "Mean coverage": _pct(m["mean_coverage"]),
                        "Mean acc of answers": _pct(m["mean_selective_accuracy"]),
                    })
    return pd.DataFrame(rows)
