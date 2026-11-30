"""Runs of external pretrained models: logits on our splits from a published checkpoint, no training.

The run directory results/runs/<name>_pre/ holds the same files as a trained run (config.yaml, meta.json,
best.pt, logits, metrics, DONE), so analyze, summarize, report, benchmark and case-scan treat it like any
other run. A run whose test accuracy misses the published one by more than the tolerance is left
without DONE: a failed reproduction must not reach the paper tables.
"""

from __future__ import annotations

import logging
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import RunDir, save_yaml
from .data.prepare import load_class_names, sha256_file
from .data.store import EVAL_SPLITS, FragmentStore
from .experiment import _write_test_metrics
from .models import build_net, count_params
from .models.byteresnet import published_state_dict
from .runtime import git_commit, hardware_info, resolve_device, setup_logging, utc_now
from .training.trainer import predict_logits

log = logging.getLogger(__name__)

CHUNK_ROWS = 1 << 16
BATCH_SIZE = 512


class NotReproducedError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExternalModel:
    model: dict[str, Any]
    class_names: str
    source: dict[str, Any]
    min_test_accuracy: float
    load_state: Callable[[Path, torch.nn.Module], dict[str, torch.Tensor]]


EXTERNAL: dict[str, ExternalModel] = {
    "byteresnet": ExternalModel(
        model={"type": "byteresnet"},
        # identical to NUMBER_OF_LABELS["1"] in the source's train_resnet_4k.py (checked 2026-11-30)
        class_names="configs/data/fft75_s1_classes.json",
        source={
            "paper": "Liu et al., Byte2Image: A Novel Approach to File Fragment Classification, AICAS 2023, arXiv:2304.06983",
            "code": "https://github.com/wenyang001/Byte2Image",
            "licence": "MIT",
            "weights": "checkpoints.tar.gz (Google Drive file 1e_Ou7UDajOGCLaCy-KYgmSOYcjFQnj3g), 4k scenario 1 ResNet, model_50",
            "trained_on": "official FFT-75 scenario-1 train split (4096 B), by the source authors",
            "published_test_accuracy": 0.821,
        },
        min_test_accuracy=0.815,
        load_state=published_state_dict,
    ),
}


def _predict(model: torch.nn.Module, x: np.ndarray, device: torch.device, split: str) -> np.ndarray:
    parts, t0 = [], time.perf_counter()
    for a in range(0, len(x), CHUNK_ROWS):
        parts.append(predict_logits(model, x[a : a + CHUNK_ROWS], device, BATCH_SIZE))
        done = a + len(parts[-1])
        log.info("%s: %s / %s blocks (%.0f blocks/s)", split, f"{done:,}", f"{len(x):,}", done / (time.perf_counter() - t0))
    return np.concatenate(parts)


def _open(run: RunDir, force: bool) -> bool:
    """True if the run has to be (re)computed; an unfinished run is redone from scratch."""
    if run.done and not force:
        log.info("%s is done, skipping (use --force to redo)", run.id)
        return False
    if run.path.exists():
        shutil.rmtree(run.path)
    run.path.mkdir(parents=True)
    return True


def external_run(name: str, checkpoint: Path, data_dir: Path, results: Path, device: str = "auto", force: bool = False) -> RunDir:
    spec = EXTERNAL[name]
    data = FragmentStore(data_dir)
    if data.class_names != load_class_names(spec.class_names, data.n_classes)[0]:
        raise ValueError(f"{data_dir}: class order differs from {spec.class_names}, the order {name} was trained with")
    run = RunDir(results / "runs" / f"{name}_pre")
    if not _open(run, force):
        return run
    setup_logging(run.path / "inference.log")
    cfg = {
        "name": name,
        "data": {"dir": str(data_dir)},
        "model": spec.model,
        "external": {"pretrained": True, **spec.source, "checkpoint": str(checkpoint)},
    }
    save_yaml(cfg, run.path / "config.yaml")
    log.info("run %s | external pretrained %s | dataset %s | config %s", run.id, name, data.name, run.path / "config.yaml")

    log.info("sha256 of %s", checkpoint)
    digest = sha256_file(checkpoint)
    model = build_net(spec.model, data.n_classes, data.block_size)
    model.load_state_dict(spec.load_state(checkpoint, model))
    torch.save(model.state_dict(), run.path / "best.pt")
    torch_device = resolve_device(device)
    model.to(torch_device).eval()
    log.info("loaded %s (sha256 %s), %s parameters, on %s; weights copied to %s", checkpoint, digest, f"{count_params(model):,}", torch_device, run.path / "best.pt")
    run.update_meta(
        run_id=run.id,
        model=name,
        seed=None,
        dataset=data.name,
        started=utc_now(),
        git_commit=git_commit(),
        hardware=hardware_info(),
        external=True,
        checkpoint=str(checkpoint),
        checkpoint_sha256=digest,
        logits_kind="logits",
        params=count_params(model),
        model_bytes=(run.path / "best.pt").stat().st_size,
    )

    t0 = time.perf_counter()
    for split in EVAL_SPLITS:
        run.save_logits(split, _predict(model, data.x(split), torch_device, split))
    log.info("saved logits for %s to %s", ", ".join(EVAL_SPLITS), run.path)
    summary = _write_test_metrics(run, data)
    run.update_meta(finished=utc_now(), inference_seconds=round(time.perf_counter() - t0, 1))

    accuracy, published = summary["accuracy"], spec.source["published_test_accuracy"]
    log.info("%s test accuracy %.4f (published %.4f) | macro-F1 %.4f", run.id, accuracy, published, summary["macro_f1"])
    if accuracy < spec.min_test_accuracy:
        raise NotReproducedError(
            f"{run.id}: test accuracy {accuracy:.4f} < {spec.min_test_accuracy} (published {published}); "
            f"not reproduced, run left without DONE: check the checkpoint and class order before using it"
        )
    run.mark_done()
    log.info("%s done -> %s", run.id, run.path)
    return run
