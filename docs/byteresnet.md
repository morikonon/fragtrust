# ByteResNet on the server

One extra run from a published model we did not train: ByteResNet (Byte2Image + ResNet-18,
Liu et al., AICAS 2023, arXiv:2304.06983, code https://github.com/wenyang001/Byte2Image, MIT licence),
82.1 % published test accuracy on FFT-75 scenario 1 with 4096-byte blocks. The authors' checkpoint
is run on our val_a, val_b, test and probe blocks; the trust analysis is the same as for our models.
No training, no case study, no SHAP.

The model and its image transform are vendored in `src/fragtrust/models/byteresnet.py`; the transform
runs on the GPU and is tested against a port of the authors' numpy code (`tests/test_external.py`).

## Run

Needs the prepared dataset (`data/processed/fft75_4096_s1_v1`), about 4 GB of free disk and the
`external` extra (timm). `setup_server.sh` installs that extra and pins the installed torch so pip
does not replace its CUDA build; rerun it once if timm is missing:

```bash
bash scripts/setup_server.sh
```

```bash
bash scripts/run_byteresnet.sh
```

The script:

1. downloads `checkpoints.tar.gz` (1,887,017,520 bytes, Google Drive file
   `1e_Ou7UDajOGCLaCy-KYgmSOYcjFQnj3g`) to `data/external/byteresnet/`; resumes, checks the size;
2. lists the archive once (`listing.txt`) and prints the directories with `4k` in their path;
3. extracts every `model_50` (the epoch the authors test) and keeps the one whose keys and shapes fit
   ByteResNet for 4096-byte blocks and 75 classes; checkpoints of other scenarios, of 512-byte blocks
   or of ByteFormer do not fit and are listed with the reason;
4. runs `fragtrust external-run --name byteresnet --checkpoint <model_50> --data <processed dir>`,
   which writes `results/runs/byteresnet_pre/`;
5. runs `analyze`, `summarize` and `report`.

Log: `results/logs/byteresnet.log`; the run's own log: `results/runs/byteresnet_pre/inference.log`.
Rerunning skips the download, the listing and a finished run.

If several checkpoints fit, the script stops and asks for the path inside the archive:

```bash
bash scripts/run_byteresnet.sh ./<directory>/model/model_50
```

If the download stops at a virus-scan page or a wrong size, delete the archive and download it with
gdown instead, then rerun the script:

```bash
pip install gdown
```

```bash
gdown 1e_Ou7UDajOGCLaCy-KYgmSOYcjFQnj3g -O data/external/byteresnet/checkpoints.tar.gz
```

## Sanity gate

`external-run` compares the test accuracy with the published 82.1 %. Below 81.5 % it stops with an
error and leaves the run without `DONE`, so no table or figure picks it up. Then report the accuracy
(`results/runs/byteresnet_pre/metrics.json`) and drop the row; do not tune anything to make it pass.

## Output

`results/runs/byteresnet_pre/` has the files of a trained run: `config.yaml` (with an `external` block:
paper, code, licence, weights, checkpoint path), `meta.json` (parameters, checkpoint sha256, inference
time), `best.pt` (the weights without the DataParallel prefix), `logits_<split>.npy`, `metrics.json`,
`per_class_test.csv`, `confusion_test.npy`, `analysis/`, `DONE`. `configs/paper.yaml` lists it as
"ByteResNet (pretrained)", so the tables and figures include it once `DONE` exists. A CPU benchmark is
optional: `python -m fragtrust.cli benchmark results/runs/byteresnet_pre`.
