# Case study on a Mac (no server)

`scripts/run_case_study.sh` needs `mkfs.fat` (dosfstools) and mtools, which macOS does not have.
`scripts/case_study_docker.sh` runs only those four tools (`mkfs.fat`, `mcopy`, `mdel`, `mmd`) in a
local Docker container and everything else on the Mac: the image builder (`case-build`), the scan
(`case-scan`, CPU by default), `case-eval` and `report`. The image, ground truth and results are the
same files as on the server, in the same places.

## What has to be downloaded (needs approval)

Nothing is pulled until you build the tools image yourself:

| What | Source | Size |
|---|---|---|
| Base image `alpine:3.20`, linux/arm64/v8 (manifest `sha256:45e09956dc667c5eff3583c9d94830261fb1ca0be10a0a7db36266edf5de9e1d`) | Docker Hub | 4,092,319 bytes compressed (registry manifest, 2026-11-30) |
| Packages `dosfstools`, `mtools` and their dependencies | Alpine 3.20 `main` repository, during `docker build` | not measured; small next to the base image |

```bash
docker build -t fragtrust-fat-tools -f docker/fat-tools.Dockerfile docker
```

The build record (`build.json → tools`) stores the `mkfs.fat` and mtools versions, so an image built
on the Mac can be told apart from one built on the server.

## Run

Docker Desktop must be running. Evidence files in `data/case_study/files/` (see
`data/case_study/README.md`), and the runs listed under `case_study.runs` in `configs/paper.yaml`
must be finished (`DONE`). Then:

```bash
bash scripts/case_study_docker.sh
```

The script checks Docker and the image, starts one container (`fragtrust-fat-tools-<pid>`) with the
repository and the temp directory mounted at their own paths, puts four small wrapper scripts first on
`PATH` that forward each tool call to `docker exec`, and runs `scripts/run_case_study.sh`. The
container is removed when the script ends, also on failure. Everything is logged to
`results/logs/case_study.log`; the build log is in `data/case_study/images/fat32_1g/build.log`.

## Scan time on the M2 laptop (8 GB)

CPU throughput measured on random 4096-byte blocks while other jobs were running, extrapolated to the
262,144 clusters of the 1 GB image:

| Run | Device | Blocks/s | Whole image |
|---|---|---|---|
| `lgbm_s0` | CPU | 152 | about 30 min |
| `transformer_s0` | CPU | 158 | about 30 min |
| `cnn_m_s0` | CPU | 26 | about 3 h (this PyTorch build has no oneDNN; `conv1d` is slow on CPU) |
| `cnn_m_s0` | MPS | 149 | about 30 min |

The transformer hung on MPS (twice, process stuck in an uninterruptible wait), so the default is CPU.
To save about 2.5 h, scan CNN-M on MPS first; `case-scan` skips scans that already exist:

```bash
PYTHONPATH=src python -m fragtrust.cli case-scan results/runs/cnn_m_s0 --image data/case_study/images/fat32_1g --device mps
```

```bash
bash scripts/case_study_docker.sh
```

`CASE_SCAN_DEVICE` (cpu, mps, cuda; default cpu here, auto in `run_case_study.sh`) selects the
device for all runs.
