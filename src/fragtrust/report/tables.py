"""Paper tables (markdown + CSV), mean±std over seeds, built only from files under results/.

Cells and headers are short so that the widest tables fit the 122 mm LNCS text width at 8 pt."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from ..runtime import read_json
from .collect import lookup, mean_std
from .figures import Context
from .numbers import rounded

Table = tuple[pd.DataFrame, list[str]]

PCT, DEC3, DEC2, INT, MB = "pct", "dec3", "dec2", "int", "mb"
NO_ANSWERS = "no answers"
STD_ZERO = 1e-12  # float noise of np.std over equal values


def _missing(value: float | None) -> bool:
    return value is None or math.isnan(value)


def _std_text(std: float, digits: int, scale: float) -> str:
    """The std at the mean's precision, or at its first significant digit if that rounds to zero:
    "0.032±0.000" would read as identical seeds."""
    exponent = math.floor(math.log10(std * scale))
    return rounded(std, max(digits, -exponent), scale)


def fmt(mean: float | None, std: float | None = None, kind: str = PCT) -> str:
    """mean±std; no std for one seed or identical values (a model-free score is the same for every run)."""
    if _missing(mean):
        return "–"
    if kind == INT:
        return f"{mean:,.0f}"
    scale, digits = {PCT: (100, 2), DEC3: (1, 3), DEC2: (1, 2), MB: (1e-6, 2)}[kind]
    text = rounded(mean, digits, scale)
    return text if _missing(std) or std <= STD_ZERO else f"{text}±{_std_text(std, digits, scale)}"


def fmt_answers(accuracy: float | None, std: float | None = None) -> str:
    """Accuracy of answers; None/NaN there means the threshold answered nothing."""
    return NO_ANSWERS if _missing(accuracy) else fmt(accuracy, std)


def to_markdown(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def _with_runs(ctx: Context) -> dict[str, str]:
    return {m: label for m, label in ctx.models.items() if ctx.results.first(m)}


def _models(ctx: Context) -> dict[str, str]:
    models = {m: label for m, label in ctx.models.items() if ctx.results.runs(m)}
    models |= {m: label for m, label in ctx.cfg.get("capacity", {}).items() if ctx.results.runs(m) and m not in models}
    return models


def _trust_sources(ctx: Context, models) -> list[str]:
    return [str(r.path / "analysis" / "trust.json") for m in models for r in ctx.results.runs(m)]


def _cell(ctx: Context, model: str, source: str, path: tuple[str, ...], kind: str = PCT) -> str:
    return fmt(*ctx.results.stat(model, source, path), kind=kind)


def dataset(ctx: Context) -> Table | None:
    base = ctx.results.root / "data" / str(ctx.cfg.get("dataset"))
    if not (base / "manifest.json").exists():
        return None
    manifest = read_json(base / "manifest.json")
    balance = pd.read_csv(base / "class_balance.csv")
    use = {"train": "fitting", "val_a": "early stopping, grid, temperature", "val_b": "thresholds, conformal quantiles", "test": "all reported numbers"}
    rows = [{"Split": s, "Blocks": f"{manifest['splits'][s]['rows']:,}", "Per class": f"{balance[s].min():,}–{balance[s].max():,}", "Used for": use[s]} for s in use]
    rows += [{"Split": name, "Blocks": f"{info['rows']:,}", "Per class": "–", "Used for": info["description"]} for name, info in manifest["probes"].items()]
    return pd.DataFrame(rows), [str(base / "manifest.json"), str(base / "class_balance.csv")]


def leakage(ctx: Context) -> Table | None:
    path = ctx.results.root / "data" / str(ctx.cfg.get("dataset")) / "leakage.json"
    if not path.exists():
        return None
    report = read_json(path)
    rows = []
    for name, label in (("official_train_vs_test", "official train vs test"), ("subset_train_vs_test", "our train subset vs test")):
        r = report[name]
        rows.append({
            "Comparison": label,
            "Test blocks": f"{r['n_test']:,}",
            "Also in train": f"{r['test_in_train']:,} ({fmt(r['test_in_train_frac'])} %)",
            "Same label": f"{r['test_in_train_same_label']:,}",
            "Other label only": f"{r['test_in_train_other_label_only']:,}",
            "Constant blocks": f"{r['test_in_train_constant_blocks']:,}",
        })
    return pd.DataFrame(rows), [str(path)]


def duplicates(ctx: Context) -> Table | None:
    """Does accuracy depend on test blocks that also occur in train? Runs analysed with duplicate masks only."""
    models = {m: label for m, label in _with_runs(ctx).items() if "duplicates" in ctx.results.doc(ctx.results.first(m), "trust")}
    if not models:
        return None
    rows = []
    for model, label in models.items():
        for side, side_label in (("official_train", "official train"), ("subset_train", "our train subset")):
            base = ("duplicates", side)
            rows.append({
                "Model": label,
                "Duplicated in": side_label,
                "Duplicated test blocks": _cell(ctx, model, "trust", base + ("duplicated", "n"), INT),
                "Accuracy all (%)": _cell(ctx, model, "trust", base + ("all", "accuracy")),
                "Accuracy duplicated (%)": _cell(ctx, model, "trust", base + ("duplicated", "accuracy")),
                "Accuracy without (%)": _cell(ctx, model, "trust", base + ("without", "accuracy")),
                "All − without (pp)": _cell(ctx, model, "trust", base + ("all_minus_without", "accuracy")),
                "Macro-F1 without (%)": _cell(ctx, model, "trust", base + ("without", "macro_f1")),
                "ECE (TS) duplicated": _cell(ctx, model, "trust", base + ("duplicated", "ece"), DEC3),
                "ECE (TS) without": _cell(ctx, model, "trust", base + ("without", "ece"), DEC3),
            })
    return pd.DataFrame(rows), _trust_sources(ctx, models)


def main_results(ctx: Context) -> Table | None:
    """CPU columns only when at least one model has a benchmark."""
    models = _models(ctx)
    if not models:
        return None
    benches = {m: ctx.results.benchmark(ctx.results.runs(m)[0].id, ctx.cfg.get("benchmark_host")) for m in models}
    rows = []
    for model, label in models.items():
        row = {
            "Model": label,
            "Seeds": len(ctx.results.runs(model)),
            "Acc. (%)": _cell(ctx, model, "metrics", ("accuracy",)),
            "Macro-F1 (%)": _cell(ctx, model, "metrics", ("macro_f1",)),
            "Params": _cell(ctx, model, "meta", ("params",), INT),
            "Size (MB)": fmt(mean_std(ctx.results.values(model, "meta", ("model_bytes",)))[0], kind=MB),
            "Train (min, GPU; LightGBM CPU)": fmt(mean_std([v / 60 if v else None for v in ctx.results.values(model, "meta", ("train_seconds",))])[0], kind=DEC2),
        }
        if any(benches.values()):
            speeds = sorted(benches[model]["results"], key=lambda r: r["threads"]) if benches[model] else []
            row |= {
                "CPU MB/s (1 thr.)": f"{speeds[0]['mb_per_s']:.1f}" if speeds else "–",
                "CPU MB/s (all thr.)": f"{speeds[-1]['mb_per_s']:.1f} ({speeds[-1]['threads']})" if speeds else "–",
            }
        rows.append(row)
    sources = [str(r.path / f) for m in models for r in ctx.results.runs(m) for f in ("metrics.json", "meta.json")]
    return pd.DataFrame(rows), sources


def calibration(ctx: Context) -> Table | None:
    models = _with_runs(ctx)
    if not models:
        return None
    rows = []
    for model, label in models.items():
        c = ("calibration",)
        rows.append({
            "Model": label,
            "T": _cell(ctx, model, "trust", ("temperature",), DEC2),
            "ECE": _cell(ctx, model, "trust", c + ("uncalibrated", "ece"), DEC3),
            "ECE (TS)": _cell(ctx, model, "trust", c + ("temperature_scaled", "ece"), DEC3),
            "aECE (TS)": _cell(ctx, model, "trust", c + ("temperature_scaled", "ece_adaptive"), DEC3),
            "NLL": _cell(ctx, model, "trust", c + ("uncalibrated", "nll"), DEC3),
            "NLL (TS)": _cell(ctx, model, "trust", c + ("temperature_scaled", "nll"), DEC3),
            "Brier (TS)": _cell(ctx, model, "trust", c + ("temperature_scaled", "brier"), DEC3),
        })
    return pd.DataFrame(rows), _trust_sources(ctx, models)


def selective(ctx: Context) -> Table | None:
    models = _with_runs(ctx)
    if not models:
        return None
    rows = []
    for model, label in models.items():
        row = {"Model": label, "AURC": _cell(ctx, model, "trust", ("selective", "msp", "aurc"), DEC3)}
        for target in ("0.95", "0.99"):
            base = ("selective", "msp", "targets", target)
            pct = target[2:]
            row |= {
                f"LTT cov. {pct}%": _cell(ctx, model, "trust", base + ("ltt", "coverage")),
                f"LTT acc. {pct}%": fmt_answers(*ctx.results.stat(model, "trust", base + ("ltt", "selective_accuracy"))),
                f"Met {pct}%": _met(ctx, model, base + ("ltt",)),
                f"Emp. cov. {pct}%": _cell(ctx, model, "trust", base + ("empirical", "coverage")),
            }
        rows.append(row)
    return pd.DataFrame(rows), _trust_sources(ctx, models)


def _met(ctx: Context, model: str, path: tuple[str, ...]) -> str:
    """Seeds meeting the target out of all seeds; seeds that answered nothing are counted apart."""
    met = ctx.results.values(model, "trust", path + ("meets_target",))
    silent = sum(v == 0 for v in ctx.results.values(model, "trust", path + ("answered",)))
    text = f"{sum(bool(v) for v in met)}/{len(met)}"
    return f"{text} ({silent} {NO_ANSWERS})" if silent else text


def conformal(ctx: Context) -> Table | None:
    models = _with_runs(ctx)
    if not models:
        return None
    first = ctx.results.doc(ctx.results.first(next(iter(models))), "trust")["conformal"]
    methods = sorted({name.split("@")[0] for name in first}, key=["lac", "aps", "raps"].index)
    levels = sorted({name.split("@")[1] for name in first})
    rows = []
    for model, label in models.items():
        for method in methods:
            row = {"Model": label, "Method": method.upper()}
            for level in levels:
                path = ("conformal", f"{method}@{level}")
                pct = f"{float(level):.0%}"
                row |= {
                    f"Cov. {pct}": _cell(ctx, model, "trust", path + ("coverage",)),
                    f"Size {pct}": _cell(ctx, model, "trust", path + ("mean_size",), DEC2),
                    f"Worst {pct}": _cell(ctx, model, "trust", path + ("worst_class_coverage",)),
                }
            rows.append(row)
    return pd.DataFrame(rows), _trust_sources(ctx, models)


def ood(ctx: Context) -> Table | None:
    models = _with_runs(ctx)
    if not models:
        return None
    names = {"ood_aes_ctr": "AES-CTR", "ood_random": "random"}
    rows = []
    for model, label in models.items():
        for probe, probe_label in names.items():
            base = ("ood", probe)
            top = lookup(ctx.results.doc(ctx.results.first(model), "trust"), base + ("top_predicted",)) or {}
            top_class = next(iter(top), None)
            rows.append({
                "Model": label,
                "Probe": probe_label,
                "AUROC (MSP)": _cell(ctx, model, "trust", base + ("auroc", "msp"), DEC3),
                "AUROC (entropy)": _cell(ctx, model, "trust", base + ("auroc", "entropy"), DEC3),
                "AUROC (energy)": _cell(ctx, model, "trust", base + ("auroc", "energy"), DEC3),
                "AUROC (byte entropy)": _cell(ctx, model, "trust", base + ("auroc", "byte_entropy"), DEC3),
                "Abst. 99% (%)": _cell(ctx, model, "trust", base + ("abstained", "0.99")),
                "APS 95% size": _cell(ctx, model, "trust", base + ("aps@0.95_sets", "mean_size"), DEC2),
                "Top prediction": f"{top_class} ({fmt(top[top_class])} %)" if top_class else "–",
            })
    return pd.DataFrame(rows), _trust_sources(ctx, models)


VIOLATION_METHODS = {"ltt": "LTT", "margin": "Margin", "empirical": "Emp."}


def _pct1(value: float) -> str:
    return rounded(value, 1, 100)


def violations(ctx: Context) -> Table | None:
    """Redraws of the val_b/test partition at the full calibration size (robustness.json): how often each
    threshold misses the target on the pool (Clopper-Pearson CI) and on the redrawn test split."""
    rows, sources = [], []
    for model, label in _with_runs(ctx).items():
        reports = [(run, ctx.results.doc(run, "robustness")) for run in ctx.results.runs(model)]
        reports = [(run, report) for run, report in reports if report]
        for run, report in reports:
            full = report["resampling"][max(report["resampling"], key=int)]
            name = f"{label} s{ctx.results.doc(run, 'meta').get('seed', 0)}" if len(reports) > 1 else label
            for method, method_label in VIOLATION_METHODS.items():
                row = {"Model": name, "Method": method_label}
                for target, rates in full.items():
                    m, pct = rates[method], f"{float(target):.0%}"
                    low, high = m["violation_ci"]
                    row |= {
                        f"Viol. {pct} [CI]": f"{_pct1(m['violation_rate'])} [{_pct1(low)}, {_pct1(high)}]",
                        f"Short. {pct}": _pct1(m["test_shortfall_rate"]),
                        f"Cov. {pct}": _pct1(m["mean_coverage"]),
                    }
                rows.append(row)
            sources.append(str(run.path / "analysis" / "robustness.json"))
    if not rows:
        return None
    return pd.DataFrame(rows), sources


def _case_reports(ctx: Context) -> list[tuple[str, dict, str]]:
    spec = ctx.cfg.get("case_study") or {}
    base = ctx.results.root / "case_study" / str(spec.get("image"))
    out = []
    for run_id, label in (spec.get("runs") or {}).items():
        path = base / run_id / "case_study.json"
        if path.exists():
            out.append((label, read_json(path), str(path)))
    return out


def case_study(ctx: Context) -> Table | None:
    reports = _case_reports(ctx)
    if not reports:
        return None
    rows = []
    for label, r, _ in reports:
        t = r["transferred"]
        rows.append({
            "Method": label,
            "Accuracy, all blocks (%)": fmt(t["all"]["accuracy"]),
            "Answered (%)": fmt(t["all"]["coverage@0.99"]),
            "Accuracy of answers (%)": fmt_answers(t["all"]["selective_accuracy@0.99"]),
            "Answered, middle blocks (%)": fmt(lookup(t, ("middle", "coverage@0.99"))),
            "Accuracy, fragmented files (%)": fmt(lookup(t, ("fragmented", "accuracy"))),
            "APS 95% coverage (%)": fmt(t["all"]["aps@0.95_coverage"]),
            "APS 95% set size": fmt(t["all"]["aps@0.95_size"], kind=DEC2),
        })
    sig = reports[0][1]["signatures"]
    for variant, name in (("header", "Signatures, header only"), ("propagated", "Signatures + contiguous carving")):
        s = sig[variant]
        rows.append({
            "Method": name,
            "Accuracy, all blocks (%)": fmt(s["all"]["correct_overall"]),
            "Answered (%)": fmt(s["all"]["coverage"]),
            "Accuracy of answers (%)": fmt_answers(s["all"]["accuracy_answered"]),
            "Answered, middle blocks (%)": fmt(lookup(s, ("middle", "coverage"))),
            "Accuracy, fragmented files (%)": fmt(lookup(s, ("fragmented", "correct_overall"))),
            "APS 95% coverage (%)": "–",
            "APS 95% set size": "–",
        })
    return pd.DataFrame(rows), [src for _, _, src in reports]


def _split_stat(summary: dict, key: str, kind: str = PCT) -> str:
    stat = summary[key]
    return fmt(stat["mean"], stat["std"], kind)


def recalibration(ctx: Context) -> Table | None:
    reports = [(label, r, src) for label, r, src in _case_reports(ctx) if "transferred" in r["recalibration"]]
    if not reports:
        return None
    rows = []
    for label, r, _ in reports:
        rec = r["recalibration"]
        for params in ("transferred", "recalibrated"):
            m = rec[params]
            rows.append({
                "Model": label,
                "Fitted on": "FFT-75 (transferred)" if params == "transferred" else f"{rec['cal_fraction']:.0%} of image files",
                "T": _split_stat(m, "temperature", DEC2),
                "Answered at 99% (%)": _split_stat(m, "coverage@0.99"),
                "Accuracy of answers (%)": fmt_answers(m["selective_accuracy@0.99"]["mean"], m["selective_accuracy@0.99"]["std"]),
                "Splits meeting 99% (%)": fmt(m["meets@0.99"]["mean"]),
                "Splits with no answers at 99% (%)": fmt(lookup(m, ("no_answers@0.99", "mean"))),
                "APS 95% coverage (%)": _split_stat(m, "aps@0.95_coverage"),
                "APS 95% set size": _split_stat(m, "aps@0.95_size", DEC2),
            })
    return pd.DataFrame(rows), [src for _, _, src in reports]


TABLES: dict[str, Callable[[Context], Table | None]] = {
    "dataset": dataset,
    "leakage": leakage,
    "duplicates": duplicates,
    "main_results": main_results,
    "calibration": calibration,
    "selective": selective,
    "violations": violations,
    "conformal": conformal,
    "ood": ood,
    "case_study": case_study,
    "recalibration": recalibration,
}


def write_table(df: pd.DataFrame, out_dir: Path, name: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    (out_dir / f"{name}.md").write_text(to_markdown(df))
    return [str(out_dir / f"{name}.md"), str(out_dir / f"{name}.csv")]
