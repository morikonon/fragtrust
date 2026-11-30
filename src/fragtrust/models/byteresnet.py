"""ByteResNet (Byte2Image + ResNet-18) for 4096-byte blocks, for the published pretrained checkpoint.

Vendored from Liu et al., "Byte2Image: A Novel Approach to File Fragment Classification", AICAS 2023
(arXiv:2304.06983), https://github.com/wenyang001/Byte2Image: `SimpleRes_4k` in `wide_deep.py`, built as
in `train_resnet_4k.py` (image (128, 496), dim 96, resnet18), and the image transform of
`FIFTY_DATASET.py`. Licence of the original code:

    MIT License

    Copyright (c) 2023 LIU WENYANG

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Attribute names follow `SimpleRes_4k`, so the published state dict loads without renaming.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

BLOCK_SIZE = 4096
SEGMENT = 512
SEGMENTS = BLOCK_SIZE // SEGMENT
NGRAM = 16
SHIFTS = 8
IMAGE_SIZE = (NGRAM * SHIFTS, SEGMENT - NGRAM)
DIM = 96
RESNET_FEATURES = 512


def byte2image(blocks: torch.Tensor) -> torch.Tensor:
    """(B, 4096) uint8 -> (B, 8, 128, 496) float: one channel per 512-byte segment; row 8*i + s, column j
    holds byte j + i of the segment's bit stream shifted left by s bits (the next byte fills in, 0 at the end)."""
    v = blocks.reshape(len(blocks), SEGMENTS, 1, SEGMENT).float()
    following = torch.cat((v[..., 1:], torch.zeros_like(v[..., :1])), dim=-1)
    scale = 2.0 ** torch.arange(SHIFTS, device=blocks.device, dtype=torch.float32).view(SHIFTS, 1)
    # float arithmetic instead of bitwise ops: exact for bytes and exportable to ONNX opset 17
    shifted = torch.remainder(v * scale, 256) + torch.floor(following * scale / 256)
    width = IMAGE_SIZE[1]
    image = torch.stack([shifted[..., i : i + width] for i in range(NGRAM)], dim=2)
    image = image.reshape(len(blocks), SEGMENTS, *IMAGE_SIZE) / 255
    # ToTensor, then Normalize(0.5, 0.5) in the dataset and again in the loader; same ops, same floats
    for _ in range(2):
        image = (image - 0.5) / 0.5
    return image


class ByteResNet(nn.Module):
    """`SimpleRes_4k`: linear branch on the raw bytes + shared (128, 1) conv per segment image -> ResNet-18."""

    def __init__(self, n_classes: int, block_size: int):
        super().__init__()
        if block_size != BLOCK_SIZE:
            raise ValueError(f"ByteResNet takes {BLOCK_SIZE}-byte blocks, got {block_size}")
        import timm

        self.CL1_ = nn.Linear(BLOCK_SIZE, 128)
        self.act_ = nn.ReLU(inplace=True)
        self.Conv1 = nn.Conv2d(1, DIM, (IMAGE_SIZE[0], 1))
        self.Res = timm.create_model("resnet18", num_classes=0, in_chans=SEGMENTS)
        self.CL2_ = nn.Linear(128 + RESNET_FEATURES, n_classes)

    def forward(self, blocks: torch.Tensor) -> torch.Tensor:
        return self.forward_published(blocks.float(), byte2image(blocks))

    def forward_published(self, img_1d: torch.Tensor, img_2d: torch.Tensor) -> torch.Tensor:
        """`SimpleRes_4k.forward(z, x)`: raw bytes as floats 0..255 and the Byte2Image tensor."""
        img_1d = self.act_(self.CL1_(img_1d))
        planes = [self.Conv1(plane).permute(0, 2, 1, 3) for plane in torch.split(img_2d, 1, 1)]
        img_2d = self.Res(torch.cat(planes, dim=1))
        return self.CL2_(torch.cat((img_1d, img_2d), dim=1))


def published_state_dict(path: Path, model: nn.Module) -> dict[str, torch.Tensor]:
    """State dict of a published `model_<epoch>` file (saved from DataParallel), checked key by key."""
    # weights_only: the archive comes from a third party
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    expected = model.state_dict()
    missing, unexpected = sorted(expected.keys() - state.keys()), sorted(state.keys() - expected.keys())
    wrong_shape = sorted(k for k in expected.keys() & state.keys() if expected[k].shape != state[k].shape)
    if missing or unexpected or wrong_shape:
        raise ValueError(f"{path} does not match ByteResNet: missing {missing}, unexpected {unexpected}, wrong shape {wrong_shape}")
    return state
