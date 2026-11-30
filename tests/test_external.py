"""ByteResNet: Byte2Image transform against the published numpy code, the vendored model, external runs."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from fragtrust import external
from fragtrust.config import RunDir
from fragtrust.data.prepare import load_class_names, write_derived
from fragtrust.data.store import EVAL_SPLITS, SPLITS, write_split
from fragtrust.experiment import train
from fragtrust.external import NotReproducedError, external_run
from fragtrust.inference import predict_blocks
from fragtrust.models.byteresnet import byte2image
from fragtrust.report.collect import Results
from fragtrust.runtime import read_json, write_json
from fragtrust.summarize import summarize
from fragtrust.trust.analyze import analyze

CLASSES = Path(__file__).parents[1] / "configs" / "data" / "fft75_s1_classes.json"
NGRAM = 16
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


# Direct port of FIFTY_DATASET.getshift / data_add_bit (github.com/wenyang001/Byte2Image, MIT).
def getshift(shift, arr):
    arr_s = np.roll(arr, -1)
    arr_s[len(arr_s) - 1] = 0
    arr = arr << shift & 255
    arr_s = arr_s >> (8 - shift) & 255
    return arr + arr_s


def data_add_bit(data):
    data = np.array([getshift(shift_bit, data).astype(np.uint8) for shift_bit in range(8)])
    re = data
    for i in range(1, NGRAM):
        re = np.concatenate((re, np.roll(data, -i)), axis=0)
    return np.expand_dims(re[:, :-NGRAM], 2).astype(np.uint8)


def to_tensor_normalized(image_hwc: np.ndarray) -> torch.Tensor:
    """ToPILImage(mode='L') -> ToTensor -> Normalize((0.5,), (0.5,)) without PIL."""
    return (torch.from_numpy(image_hwc).permute(2, 0, 1).float().div(255) - 0.5) / 0.5


def reference_image(block: np.ndarray) -> torch.Tensor:
    """FIFTY_DATASET.__getitem__ for block_size '4k', then the test loader's second Normalize."""
    planes = [to_tensor_normalized(data_add_bit(block[512 * i : 512 * (i + 1)])) for i in range(8)]
    return (torch.cat(planes, dim=0) - 0.5) / 0.5


def random_blocks(n: int, seed: int = 0) -> np.ndarray:
    blocks = np.random.default_rng(seed).integers(0, 256, (n, 4096), dtype=np.uint8)
    blocks[0, :] = 255
    blocks[1, ::2] = 0
    return blocks


@pytest.mark.parametrize("device", DEVICES)
def test_byte2image_matches_published_numpy_code(device):
    blocks = random_blocks(4)
    ours = byte2image(torch.from_numpy(blocks).to(device)).cpu()
    assert ours.shape == (4, 8, 128, 496)
    expected = torch.stack([reference_image(b) for b in blocks])
    torch.testing.assert_close(ours, expected, rtol=0, atol=1e-6)


def test_reference_port_matches_torchvision_pipeline():
    transforms = pytest.importorskip("torchvision.transforms")
    image = data_add_bit(random_blocks(2)[1, :512])
    pipeline = transforms.Compose([transforms.ToPILImage(mode="L"), transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    torch.testing.assert_close(to_tensor_normalized(image), pipeline(image), rtol=0, atol=0)


# SimpleRes_4k as published in wide_deep.py (github.com/wenyang001/Byte2Image, MIT), for the equivalence test.
def published_model(timm):
    class SimpleRes_4k(nn.Module):
        def __init__(self, *, image_size, num_classes, dim, channels=1, model_name="resnet18"):
            super().__init__()
            last_layer_num = 512
            image_height, image_width = image_size
            self.CL1_ = nn.Linear(4096, 128)
            self.act_ = nn.ReLU(inplace=True)
            self.Conv1 = nn.Conv2d(channels, dim, (image_height, 1), padding=(0, 0))
            self.Res = timm.create_model(model_name, num_classes=0, in_chans=8)
            self.CL2_ = nn.Linear(128 + last_layer_num, num_classes)

        def forward(self, img_1d, img_2d):
            img_1d = self.act_(self.CL1_(img_1d))
            img_2d_per_c = torch.split(img_2d, 1, 1)
            input_x = [self.Conv1(img_2d_per_c[i]).permute(0, 2, 1, 3) for i in range(8)]
            img_2d = self.Res(torch.cat(input_x, dim=1))
            return self.CL2_(torch.cat((img_1d, img_2d), dim=1))

    return SimpleRes_4k(image_size=(16 * 8, 512 - 16), num_classes=75, dim=16 * 6, model_name="resnet18")


def save_published_checkpoint(model: nn.Module, path: Path) -> Path:
    """Like train_resnet_4k.py: state dict of a DataParallel wrapper, keys prefixed with 'module.'."""
    torch.save({f"module.{k}": v for k, v in model.state_dict().items()}, path)
    return path


def test_vendored_model_reproduces_published_model(tmp_path):
    timm = pytest.importorskip("timm")
    from fragtrust.models.byteresnet import ByteResNet, published_state_dict

    torch.manual_seed(0)
    original = published_model(timm).eval()
    ours = ByteResNet(75, 4096).eval()
    ours.load_state_dict(published_state_dict(save_published_checkpoint(original, tmp_path / "model_50"), ours))
    blocks = random_blocks(2)
    images = torch.stack([reference_image(b) for b in blocks])
    with torch.no_grad():
        expected = original(torch.from_numpy(blocks).float(), images)
        torch.testing.assert_close(ours(torch.from_numpy(blocks)), expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("change", ["missing", "unexpected", "shape"])
def test_checkpoint_key_check_names_the_mismatch(tmp_path, change):
    pytest.importorskip("timm")
    from fragtrust.models.byteresnet import ByteResNet, published_state_dict

    model = ByteResNet(75, 4096)
    state = {f"module.{k}": v for k, v in model.state_dict().items()}
    if change == "missing":
        del state["module.CL2_.weight"]
    elif change == "unexpected":
        state["module.head.weight"] = torch.zeros(1)
    else:
        state["module.CL2_.bias"] = torch.zeros(11)
    torch.save(state, tmp_path / "model_50")
    with pytest.raises(ValueError, match="does not match ByteResNet") as error:
        published_state_dict(tmp_path / "model_50", model)
    assert {"missing": "CL2_.weight", "unexpected": "head.weight", "shape": "CL2_.bias"}[change] in str(error.value)


def fft75_like_store(root: Path, per_class: int = 1) -> Path:
    """Random 4096-byte blocks with the FFT-75 scenario-1 class names, in the processed layout."""
    rng = np.random.default_rng(0)
    names = load_class_names(CLASSES, 75)[0]
    for split in SPLITS:
        y = np.repeat(np.arange(75), per_class)
        write_split(root, split, rng.integers(0, 256, (len(y), 4096), dtype=np.uint8), y)
    probes = write_derived(root, 8, 0)
    write_json(root / "manifest.json", {"name": "fft75_like", "block_size": 4096, "class_names": names, "probes": probes})
    return root


@pytest.fixture(scope="module")
def pretrained(tmp_path_factory):
    pytest.importorskip("timm")
    from fragtrust.models.byteresnet import ByteResNet

    root = tmp_path_factory.mktemp("external")
    torch.manual_seed(0)
    checkpoint = save_published_checkpoint(ByteResNet(75, 4096), root / "model_50")
    return fft75_like_store(root / "data"), checkpoint


def test_external_run_below_published_accuracy_is_not_done(pretrained, tmp_path):
    data, checkpoint = pretrained
    with pytest.raises(NotReproducedError, match="not reproduced"):
        external_run("byteresnet", checkpoint, data, tmp_path, device="cpu")
    run = RunDir(tmp_path / "runs" / "byteresnet_pre")
    assert not run.done
    assert (run.path / "metrics.json").exists()


def test_external_run_is_a_normal_run(pretrained, tmp_path, monkeypatch):
    data, checkpoint = pretrained
    monkeypatch.setitem(external.EXTERNAL, "byteresnet", dataclasses.replace(external.EXTERNAL["byteresnet"], min_test_accuracy=0.0))
    run = external_run("byteresnet", checkpoint, data, tmp_path, device="cpu")

    assert run.done and run.id == "byteresnet_pre"
    cfg, meta = run.config(), run.meta()
    assert cfg["external"]["pretrained"] and cfg["external"]["licence"] == "MIT"
    assert meta["model"] == "byteresnet" and meta["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert meta["params"] > 11_000_000
    for split in EVAL_SPLITS:
        assert run.logits(split).shape[1] == 75
    np.testing.assert_allclose(predict_blocks(run, np.load(data / "test_x.npy"), device="cpu"), run.logits("test"), atol=1e-4)
    analyze(run.path)
    assert (run.path / "analysis" / "trust.json").exists()
    assert Results(tmp_path).runs("byteresnet")[0].path == run.path
    assert summarize(tmp_path).loc["byteresnet", "n_runs"] == 1


def test_train_refuses_an_external_config(tmp_path):
    with pytest.raises(ValueError, match="external-run"):
        train({"name": "byteresnet", "model": {"type": "byteresnet"}, "external": {"pretrained": True}}, 0, tmp_path)
    assert not (tmp_path / "runs").exists()


def test_external_run_refuses_other_class_order(pretrained, tmp_path):
    data, checkpoint = pretrained
    other = tmp_path / "data"
    fft75_like_store(other)
    manifest = read_json(other / "manifest.json")
    manifest["class_names"] = manifest["class_names"][::-1]
    write_json(other / "manifest.json", manifest)
    with pytest.raises(ValueError, match="class order"):
        external_run("byteresnet", checkpoint, other, tmp_path, device="cpu")
