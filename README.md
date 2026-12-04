# fragtrust

**Can a forensic examiner trust a file-fragment classifier?**

After deletion or a quick format, a disk is millions of anonymous 4096-byte blocks. Neural networks
can guess the file type of each block (JPEG, PDF, ZIP, …), but a guess is not evidence. This project
measures **how honest their confidence is** and turns it into **guarantees an examiner can rely on**,
on the FFT-75 benchmark and on a quick-formatted FAT32 image.

Code for a paper submitted to ICECC 2027 (Special Session 7, AI-Enhanced Digital Forensics).

---

## The idea in one picture

```mermaid
flowchart LR
    B["4096-byte block<br/>from the disk"] --> M["Classifier<br/>LightGBM · CNN · Transformer"]
    M --> C["Calibrated<br/>probabilities"]
    C --> D{"Confident enough?<br/>(threshold with a<br/>Learn-then-Test guarantee)"}
    D -- yes --> A["✅ Label it<br/>accuracy ≥ 99 %, guaranteed"]
    D -- no --> S["📋 Short list of candidate types<br/>contains the true type 95 % of the time"]
    S --> H["👤 Examiner"]
```

What we check, for every model:

| Question | How |
|---|---|
| 🎯 Is the confidence honest? | calibration error (ECE, NLL, Brier) before and after temperature scaling |
| 🛡️ How much can be labelled automatically **with a guarantee**? | abstention threshold with a Learn-then-Test guarantee at 95 % and 99 % target accuracy |
| 📋 What if the model is unsure? | conformal prediction sets (LAC, APS, RAPS) with 90 % / 95 % coverage |
| 🔒 What happens on data it never saw? | AES-CTR ciphertext and random bytes |
| 🧬 Is the benchmark leaking? | exact duplicates between the official FFT-75 train and test splits |
| 💾 Does it hold on a real medium? | every cluster of a quick-formatted FAT32 image, vs. a header-signature carver |

---

## First results

FFT-75 scenario 1, 4096-byte blocks, 75 file types, official test split (768,000 blocks).
Models are trained on 1.5M blocks (20,000 per type). Runs still in progress are not shown.

| Model | Params | Accuracy | ECE → after scaling | Labelled at **99 %** guarantee | Conformal set size (95 %) |
|---|---|---|---|---|---|
| LightGBM (262 byte features) | – | 72.2 % | 0.011 → 0.011 | 59.1 % of blocks | 6.9 types |
| CNN-M (2 seeds) | 0.58 M | 78.7 % | 0.010–0.030 → 0.005 | 68.9 % | 4.4–4.6 |
| **Transformer** | 0.91 M | **79.6 %** | 0.025 → **0.002** | **70.6 %** | **4.1** |

- The 99 % guarantee holds on the test set for every model. The plain "pick the threshold on
  validation" rule does not: in simulations it breaks the target in about half of the repetitions.
- Ciphertext is never in training; at the 99 % threshold the models abstain on 99.8–100 % of it.
- 2.1 % of the official test blocks also appear in train, but they change accuracy by only 0.1 pp.

<p align="center">
  <img src="paper/figures/risk_coverage.png" width="48%" alt="Risk–coverage curve">
  <img src="paper/figures/reliability.png" width="48%" alt="Reliability diagram">
</p>
<p align="center"><sub>Left: error rate vs. share of blocks labelled automatically. Right: confidence vs. actual accuracy.</sub></p>

Full tables: [`paper/tables/`](paper/tables) · methods and decisions: [`NOTES.md`](NOTES.md)

---

## Models

| | Model | Input | Size |
|---|---|---|---|
| M1 | LightGBM | 256-bin byte histogram + 6 block statistics | – |
| M2 | 1D CNN over byte embeddings, three widths (`cnn_s`, `cnn_m`, `cnn_l`) | raw bytes | 0.10 M / 0.58 M / 3.1 M |
| M3 | Byte transformer: 16-byte patches, 4 layers, d = 128 | raw bytes | 0.91 M |

Seeds: 5 × LightGBM, 3 × CNN-M (+ deep ensemble), 3 × transformer, 1 × CNN-S / CNN-L.

---

## Pipeline

```mermaid
flowchart TB
    subgraph data ["1 · Data"]
        R["FFT-75 train / val / test<br/>(IEEE DataPort)"] --> P["prepare<br/>subset · duplicates · OOD probes"]
    end
    subgraph train ["2 · Training (GPU + CPU)"]
        P --> T["tune / train<br/>LightGBM · CNN · Transformer"]
    end
    subgraph trust ["3 · Trust analysis (CPU, on saved logits)"]
        T --> A["analyze<br/>calibration · guarantees · conformal · OOD"]
    end
    subgraph case ["4 · Case study"]
        F["FAT32 image<br/>quick-formatted"] --> CS["case-scan / case-eval"]
        T --> CS
    end
    A --> REP["report<br/>figures + tables"]
    CS --> REP
```

---

## Quick start

### 1 · Check the code on a laptop (≈ 2 min, synthetic data)

```bash
bash scripts/smoke.sh
```

Runs every step on a 7-class synthetic dataset and writes figures and tables to `results_smoke/paper/`.

```bash
python -m pytest -rs
```

### 2 · Full run on a GPU server

You need Linux, one GPU with ≥ 16 GB, ≥ 16 CPU cores, ≥ 64 GB RAM and about 100 GB of disk.

| Step | Command | Time on A100 |
|---|---|---|
| ① Set up `.venv`, packages, tests | `bash scripts/setup_server.sh` | 2–5 min |
| ② Smoke test on the GPU | `bash scripts/smoke.sh` | 1 min |
| ③ Download FFT-75 ([how](#get-the-data)) | `bash scripts/download_fft75.sh "<train>" "<val>" "<test>"` | ~10 min |
| ④ Everything else, inside `tmux new -s fft` | `bash scripts/run_base_plan.sh` | ~10–12 h |

If the server has no system PyTorch, pick the wheel for its driver in step ①:

```bash
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 bash scripts/setup_server.sh
```

> **Crash-safe.** Every step skips finished work and resumes unfinished runs from their last epoch.
> After a crash or a restart, run the same script again.

<details>
<summary><b>Watching progress</b></summary>

```bash
python -m fragtrust.cli status
```

```bash
tail -f results/runs/cnn_m_s0/train.log
```

```bash
tail -f results/logs/lgbm.out
```

```bash
nvidia-smi
```

Detach from tmux with `Ctrl-b d`, come back with `tmux attach -t fft`.
Copy results to Google Drive (rclone remote `gdrive`): `bash scripts/sync_results.sh`.
</details>

### 3 · Case study

Collect the evidence files as described in [`data/case_study/README.md`](data/case_study/README.md),
copy them to `data/case_study/files/` on the server, then:

```bash
bash scripts/run_case_study.sh
```

It builds the formatted image (Linux, dosfstools + mtools) and checks every file by sha256, then
scans every cluster with each model, evaluates them and rebuilds the paper assets.
On a Mac without the server, `bash scripts/case_study_docker.sh` runs the FAT tools in Docker and
the rest locally: [`docs/case_study_mac.md`](docs/case_study_mac.md).

### 4 · Paper figures and tables

```bash
python -m fragtrust.cli report
```

Writes `paper/figures/` (SVG + 600-dpi PNG, 122 mm wide for LNCS), `paper/tables/` (Markdown + CSV)
and `paper/assets.json` (which result files each asset came from).

Submission file in the Springer LNCS Word template, from the rendered draft (`numbers` first):

```bash
python paper/src/build_docx.py --pdf
```

Writes `paper/submission/submission.docx` and an approximate `submission.pdf` for checking; the final
page count comes from opening the .docx in Word.

Robustness checks from the saved logits (CPU, ~5 min per run; skips runs already done, `--force` redoes):

```bash
PYTHONPATH=src python scripts/robustness.py
```

Per run `analysis/robustness.json`: violation rates of LTT, empirical and Clopper–Pearson-margin thresholds
over 1,000 redraws of val_b/test (and smaller calibration sets), per-type shortfall with a Holm-corrected
binomial test, AES-CTR vs high-entropy blocks, Zipf type priors, bootstrap CIs and val vs test accuracy.
Tables `paper/tables/robustness.{md,csv}` (one row per run) and `robustness_sweep.{md,csv}`.

---

## Get the data

FFT-75 is free but needs an IEEE account. DataPort serves `train.npz`, `val.npz` and `test.npz`
separately, through signed links that live for one hour.

1. Log in at [ieee-dataport.org](https://ieee-dataport.org/open-access/file-fragment-type-fft-75-dataset).
2. For each file, right-click it → copy the link. It looks like
   `…/dataport/s3-download-url/1617?key=…&redirect=1`.
3. Change `redirect=1` to `redirect=0` and open that link in the same browser. The page shows JSON
   with a `download_url`: that is the signed link.
4. Pass the three signed links to `scripts/download_fft75.sh` in the order train, val, test.

---

<details>
<summary><b>📖 All commands</b></summary>

Run from the repository root as `python -m fragtrust.cli <command>` (or `fragtrust <command>` after
`pip install -e .`). All accept `--results DIR` (default `results`); commands with `--force` skip
results that already exist.

| Command | What it does |
|---|---|
| `env` | hardware and package versions → `results/hardware.json` |
| `prepare --config C` | subset of the official files, duplicate check, entropy, OOD probes |
| `duplicates --config C` | per-block duplicate masks for a dataset prepared before they existed |
| `synth --config C` | synthetic dataset in the same format |
| `tune --config C` | LightGBM grid, selected by val_a log-loss |
| `train --config C --seed 0 1 2` | one run per seed: weights, logits, metrics, logs |
| `ensemble --name N RUN...` | deep ensemble of finished runs |
| `analyze [RUN...]` | trust analysis (default: every finished run not yet analysed) |
| `summarize` | tables over all runs, mean ± std over seeds |
| `status` | state, epoch and accuracy of every run |
| `explain RUN...` | TreeSHAP of a LightGBM run |
| `benchmark RUN...` | CPU throughput with ONNX Runtime, minutes per 32 / 256 GB drive |
| `case-build --config C` | formatted FAT32 evidence image with block-level ground truth (Linux) |
| `case-simulate --data D --out O` | simulated image, for smoke tests only |
| `case-scan RUN... --image I` | logits for every cluster of the image |
| `case-eval RUN... --image I` | guarantees on the image, signature baseline, recalibration |
| `report [--config C]` | all paper figures and tables |
| `numbers DRAFT` | resolve `{{file:key\|format}}` number tags in the draft |
</details>

<details>
<summary><b>🧪 Evaluation protocol</b></summary>

| Split | Used for |
|---|---|
| train (20,000 blocks per type) | fitting |
| val_a (2,000 per type) | early stopping, LightGBM grid, temperature, candidate thresholds |
| val_b (2,000 per type) | testing the thresholds (Learn-then-Test), conformal quantiles |
| test (official, all 768,000 blocks) | every reported number, touched once per run |
| probes | 20,000 AES-CTR and 20,000 random blocks, never seen in training |
| case-study image | FFT-75 thresholds as they are; recalibration on 20 % of the image's files, evaluated on the other 80 % |
</details>

<details>
<summary><b>🗂️ Repository layout</b></summary>

```
configs/              data, models, smoke run, case study, paper.yaml (what goes into each figure)
scripts/              setup, download, base plan, case study, smoke run, sync
docker/               FAT tools image for the case study on a Mac
docs/                 ByteResNet, case study on a Mac
src/fragtrust/
  data/               .npz reader, subset builder, duplicate check, OOD probes, synthetic data
  models/             CNN, transformer, LightGBM
  training/           GPU batching, resumable training loop
  trust/              calibration, selective prediction, conformal sets, OOD scores, robustness checks
  case_study/         FAT32 reader, image builder, ground truth, signature carver, scan, evaluation
  report/             figures, tables, number tags for the draft
data/case_study/      evidence files and images (how to collect them)
tests/                unit tests, end-to-end pipeline, resume, case study, report
NOTES.md              every methodological decision and its reason
```
</details>

<details>
<summary><b>📁 Outputs</b></summary>

```
results/
  hardware.json, environment.txt, logs/
  data/<dataset>/        prepare.log, manifest.json, leakage.json, duplicates.log
  tuning/lgbm/           grid.csv, best.json
  runs/<model>_s<seed>/
    config.yaml, meta.json, train.log, history.csv
    best.pt | model.txt  weights
    logits_<split>.npy   val_a, val_b, test, ood_aes_ctr, ood_random
    metrics.json, per_class_test.csv
    analysis/            trust.json and the CSVs behind every figure; robustness.json
    DONE                 marks a finished run
  summary/               runs.csv, by_model.csv
  benchmarks/<host>/     <run>.<backend>.json
  case_study/<image>/    scans, signatures, build.json, one folder per run
paper/                   figures/, tables/, assets.json, draft
```
</details>

<details>
<summary><b>⚡ CPU speed, disk and time</b></summary>

- **CPU benchmark.** Networks are exported to ONNX and run with ONNX Runtime (the same runtime on a
  laptop and a server), checked against PyTorch. Each model is measured in a fresh process, with 1
  thread and with every CPU the container may use.
- **Disk.** Raw FFT-75 (scenario 1, 4096 B) ≈ 24 GB, processed subset ≈ 10.5 GB, LightGBM feature
  cache ≈ 2.5 GB, ≈ 0.25 GB of logits per run, case-study images 2 GB.
- **Time on one A100 40 GB + 40 CPU cores.** Download + prepare ≈ 15 min; CNN-M ≈ 100 s/epoch;
  transformer ≈ 156 s/epoch; LightGBM ≈ 6 s per boosting round.
</details>
