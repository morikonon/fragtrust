# Decisions

Running log of methodological choices; the Methodology section is written from it.

## Data
- FFT-75 scenario 1 (75 classes), 4096-byte blocks.
- Training subset: 20,000 blocks per class (1.5M), stratified, seed 2026, so that all models see the
  same data and fit the time budget. The official test split is used in full.
- Validation: 4,000 blocks per class, split per class into val_a and val_b (2,000 each). val_a is for
  model selection and temperature; val_b is a separate calibration set for thresholds and conformal
  quantiles, so the guarantees are not fitted on the data used to select the model.
- Exact-duplicate check: BLAKE2b-64 hash of every block of the official train and test files;
  reported for the official split and for our subset. FiFTy splits at block level, so duplicates
  across splits are possible.
- Effect of the duplicates (N5): `prepare` saves a boolean mask per test block,
  `test_duplicates.npz` with `official_train` (block also in the official train split) and
  `subset_train` (also in our training subset, i.e. the leakage our models actually saw; always a
  subset of the first). `analyze` reports accuracy, macro-F1 and ECE after temperature scaling on all
  test blocks, on the duplicated blocks and on the test set without them, for both masks. Reason: a
  2.1 % overlap can only inflate the headline accuracy if the model does much better on the
  duplicates, which this measures directly. Macro-F1 of a group is averaged over the classes present
  in that group. The ECE of the duplicated group (≈ 16k blocks, unevenly spread over the 15 bins) is
  noisier than on the full test set; read the accuracy difference first. Datasets prepared before the
  masks existed get them from `fragtrust duplicates` (one hashing pass over the official train file;
  the counts must reproduce `leakage.json`, otherwise it stops); without the file `analyze` logs that
  and skips the breakdown (synthetic data).

## Models and training
- No label smoothing, mixup or other regularisers that change confidence: the study measures calibration.
- Networks: AdamW, warmup + cosine LR, bf16 autocast on CUDA, fp32 for all saved logits.
  Early stopping on val_a accuracy (patience 5, max 30 epochs).
- LightGBM: 262 features (normalised byte histogram, entropy, mean, std, longest run, bigram entropy,
  printable share). Grid {num_leaves 63/127} × {learning rate 0.05/0.1} on 5,000 blocks per class,
  selected by val_a log-loss; early stopping on val_a log-loss. Seeds act through feature and row
  bagging (0.8). LightGBM log-probabilities serve as logits.
- Seeds: 5 for LightGBM, 3 for CNN-M and the transformer, 1 per capacity point (CNN-S, CNN-L).
- Deep ensemble = mean of the probabilities of the three CNN-M seeds; no extra training.
- External pretrained model (added 2026-11-30): ByteResNet (Byte2Image + ResNet-18, Liu et al., AICAS
  2023; MIT code), the authors' scenario-1 4096-B checkpoint (`model_50`, trained by them on the full
  official train split). Reason: one model at the published ~82 % level, of another family, that we did
  not design or tune, to measure what +2-3 pp accuracy buys in calibration, LTT coverage and conformal
  set size; training it ourselves could not finish before the freeze, and a re-training below 82.1 %
  would read as a failed reproduction. Only post-hoc: our temperature, thresholds and conformal
  quantiles are fitted on val_a/val_b like for every model. Its test numbers are on the same official
  test split, but its training set (6.144M blocks) is 4x ours, so it is not a like-for-like comparison of
  architectures, and test blocks duplicated in the official train split were in its training data (the
  `official_train` duplicate breakdown covers this). Model and transform are vendored, the transform is
  checked against a port of the authors' numpy code, the checkpoint must match the model key by key, the
  class order must equal the authors' scenario-1 list. Gate: below 81.5 % test accuracy (published
  82.1 %) the run is not marked done and is dropped, not tuned.

## Trust analysis
- Temperature fitted on val_a by minimising NLL.
- ECE with 15 equal-width bins and 15 equal-mass bins; NLL; multiclass Brier score.
- Abstention: confidence = maximum softmax probability after temperature scaling (predictive
  entropy also reported). Thresholds for 95 % and 99 % target accuracy 1 − ε are fitted on val_b in
  two ways: empirical (lowest threshold whose val_b selective accuracy reaches the target; no
  guarantee) and Learn-then-Test (LTT) with fixed-sequence testing, δ = 0.05. A threshold λ answers
  the blocks with confidence ≥ λ.
- LTT procedure (Angelopoulos et al., "Learn then Test", Theorem 1 with Proposition 3, fixed-sequence
  testing; binomial p-value as in their Sect. 3.2 on selective classification):
  1. Candidate grid, fixed before val_b is seen: the confidences of val_a (after temperature scaling,
     which is also fitted on val_a) at accepted shares k/1000, k = 1..1000, i.e. λ_k = the confidence
     of the ⌈k·n_a/1000⌉-th most confident val_a block; duplicates removed; ordered strictest first.
     Shares whose expected val_b set k/1000 · n_cal is below 2·m_min are dropped, with
     m_min = ⌈log δ / log(1 − ε)⌉ (59 at 95 %, 299 at 99 %), the smallest set that can pass the test
     at all (with zero errors). This uses only val_a, the val_b size n_cal, ε and δ.
  2. For each λ_j in order, null H_j: P(wrong | confidence ≥ λ_j) > ε. p_j = P(Bin(n_j, ε) ≤ e_j),
     where n_j and e_j are the number of val_b blocks with confidence ≥ λ_j and the errors among them.
     Given n_j, those blocks are i.i.d. from the distribution conditional on confidence ≥ λ_j, so p_j is
     a valid p-value.
  3. Reject while p_j ≤ δ; stop at the first p_j > δ. The threshold is the last rejected λ_j; none
     rejected means abstain on everything.
  Guarantee: conditional on val_a (independent of val_b), the grid and its order are fixed, so fixed
  sequence testing controls the family-wise error at δ and the returned λ̂ has selective error ≤ ε
  with probability ≥ 1 − δ over val_b, for test blocks exchangeable with val_b. The threshold depends
  on val_b only through the test outcomes (which hypotheses were rejected).
  Reason for the change (2026-11-30): before, hypotheses were indexed by accepted-set sizes on val_b
  and the threshold was the confidence of the m-th val_b block, so the candidate thresholds were read
  off val_b itself, which the LTT theorem does not cover. Why val_a quantiles instead of a fixed grid
  on [0, 1]: confidences crowd near 1, and quantiles give an even 0.1 % step in coverage. Why the
  2·m_min start: the fixed sequence must begin at a hypothesis whose val_b set reaches m_min, or it
  ends at once; the val_b count at a val_a quantile is random, and twice m_min in expectation makes a
  shortfall negligible. Consequence: no threshold exists if n_cal < 2·m_min (598 at 99 %). Float32
  confidences tie near 1, so the grid has fewer than 1000 distinct values (835 to 999 on FFT-75);
  `trust.json` records `selective/<score>/ltt_grid` (`source` "val_a quantiles", `levels` 1000) and
  `.../targets/<t>/ltt/grid_size`, `m_min` and `n_cal`. Check: in a Monte-Carlo test on a perfectly
  calibrated synthetic sample (1,000 repetitions, ε = 0.05) the selective error of the LTT threshold
  exceeded ε in 3.1 % of repetitions (≤ δ), that of the empirical threshold in 54 %.
- Every fitted threshold also records coverage and accuracy of answers on val_a and val_b
  (`selective/<score>/targets/<t>/{ltt,empirical}/{val_a,val_b}/{answered,coverage,selective_accuracy}`,
  added 2026-11-30; the 4 finished runs were re-analysed from their saved logits, every other number
  unchanged). Reason: the text compares validation and test at the same threshold; val_b is where the
  threshold was fitted (biased upward for the empirical rule), val_a played no part in the test.
- A target counts as met only if the threshold answers at least one test block and the accuracy of
  the answers reaches the target. Reason: abstaining on everything trivially has no errors; counting
  it as a pass made "meets the target" true exactly when the guarantee is useless. The number of
  answered blocks is recorded with every threshold, and tables print "no answers" for such cases.
- Conformal sets on val_b with α ∈ {0.10, 0.05}: LAC, randomised APS, RAPS with λ = 0.01 and
  k_reg = 2 fixed in advance (not tuned). Reported: coverage, set size, per-class coverage.
- OOD probes (never in training): 20,000 AES-256-CTR encryptions of random test blocks (one key, a
  fresh nonce per block) and 20,000 uniformly random blocks. AUROC against the test split using MSP,
  entropy and (networks only) energy; energy is undefined for log-probabilities.
- Model-free baseline for the probes: AUROC of the byte entropy of the block itself (bits per byte,
  higher = more likely a probe). Reason: AES-CTR and random blocks have near-maximal entropy
  (≈ 7.955 bits), which a plain threshold can detect without any model; a model score adds
  information only where it beats this baseline.
- Duplicate breakdown in `trust.json`: `duplicates/<side>/<group>/{n,accuracy,macro_f1,ece}` with
  side `official_train` or `subset_train` and group `all`, `duplicated` or `without`; plus
  `duplicates/<side>/all_minus_without/{accuracy,macro_f1,ece}` (positive accuracy = duplicates
  inflate it). Empty groups have `n` 0 and null metrics. Table `duplicates` in the report.
- Entropy bins up to 8 bits with fine bins near the top, because uniformly random 4096-byte blocks
  have an expected empirical entropy of about 8 − 255/(2·4096·ln 2) ≈ 7.955 bits.

## Robustness checks (review V0, 2026-11-30)
`scripts/robustness.py` → `trust/robustness.py`, from the saved logits only; per run
`analysis/robustness.json`, tables `paper/tables/robustness{,_sweep}.{md,csv}`. Temperature is read
from `trust.json` (fitted on val_a); the fixed-split LTT and empirical thresholds are recomputed and
equal those in `trust.json`. Reason for all of them: the single val_b/test split gave one realisation
per run and target, which cannot show P(violation) ≤ δ, and several counts had no noise model.
- Resampling: val_b and test pooled and redrawn 1,000 times per class with their original per-class
  sizes (2,000 / 9,995–10,459); val_a, temperature and the LTT grid stay fixed. Per draw the LTT,
  empirical and margin thresholds are fitted on the redrawn val_b and scored on the redrawn test
  split. Two rates, each with an exact Clopper–Pearson 95 % CI over the draws:
  `violation_rate` = selective accuracy at the fitted threshold on the whole pool (the population
  every draw is sampled from) below the target, which is what LTT bounds by δ; `test_shortfall_rate`
  = accuracy of the answers on the redrawn test split below the target, what an evaluation sees.
  Reason for both: val_b and test partition one finite pool, so a val_b that passes with a few
  errors fewer leaves the test split a few more. For a threshold whose pool accuracy sits just
  above the target the test shortfall is then frequent although the guarantee holds (transformer at
  99 %: the pool accuracy at the usual LTT λ is 0.99008; 300-draw check: pool violations 0.7 %,
  test shortfalls 8.3 %). Abstaining on everything is neither (LTT's certified fallback) and is
  reported as `no_answers`. Also mean coverage and mean / 5 % quantile accuracy of answers on test.
  Pooling makes val_b and test exchangeable by construction, so this measures validity under the
  assumption LTT needs; the original split additionally carries the val → test difference (below).
  The draws keep val_b class-balanced while the pool is slightly unbalanced (test 9,995–10,459 per
  type); this small departure from simple random sampling is ignored.
- Margin baseline: lowest threshold whose one-sided (1 − δ) Clopper–Pearson lower bound on the
  selective accuracy of val_b reaches the target, i.e. P(Bin(n, ε) ≤ errors) ≤ δ at that threshold.
  Each threshold is tested on its own (no correction for scanning all of them, no fixed sequence):
  what a practitioner would do; it has no family-wise guarantee.
- Calibration-size sweep: in every draw val_b is subsampled uniformly to n ∈ {1k, 5k, 20k, 75k} (and
  the full 150k); the test split is the same full complement for all n. The LTT grid uses n (it
  drops shares whose expected set is below 2·m_min). Same 1,000 draws.
- Per-type shortfall: a type is significantly below target if the exact one-sided binomial test of
  H0 "rate ≥ target" (p = P(Bin(n_c, target) ≤ hits_c)) is rejected after Holm correction over the
  75 types, α = 0.05; reported next to the naive count (point estimate below target) and the worst
  type. Conformal per-type coverage is read from `conformal_class_coverage.csv` (the sets of Table 4);
  selective accuracy per type is over the blocks answered at each LTT threshold.
- Ciphertext vs compressed: AUROC of the AES-CTR probe against (a) all test blocks (reproduces
  `trust.json`), (b) only compressed types (31 FFT-75 types: archives 7z bz2 gz xz zip rar deb rpm
  pkg dmg apk jar, zip containers docx xlsx pptx epub, pdf, compressed images jpg heic png, video mp4
  mov mkv webm 3gp ogv, audio mp3 m4a ogg flac wma; list in `COMPRESSED_TYPES`), (c) test blocks with
  byte entropy ≥ 7.9 and ≥ 7.95 bits (type-free). Scores MSP (temperature-scaled) and byte entropy.
  95 % percentile bootstrap, 1,000 draws, negatives and probe resampled separately. The random probe
  is left out: it is indistinguishable from AES-CTR (identical rows in Table 5).
- Prior shift: test blocks reweighted (weight π_c / n_c) to Zipf type mixes, π ∝ rank^−1 with the
  ranks assigned to types at random, seeds 0–4; realised coverage and accuracy of answers at the
  fixed-split thresholds. Shows how much the marginal (uniform-prior) guarantee moves under a
  skewed type mix; the per-type accuracies above bound the worst case.
- Bootstrap: 1,000 resamples of the test blocks; 95 % percentile CIs for accuracy, ECE (15 bins,
  temperature-scaled and uncalibrated) and coverage / accuracy of answers at every fixed-split
  threshold. These are test-sampling CIs only; with 1–2 seeds per model, seed variation is the
  larger source of uncertainty and is not in them.
- Val vs test difficulty: accuracy of val_a, val_b and test with Clopper–Pearson CIs, pooled
  two-proportion z-test of val (val_a + val_b) vs test, overall and among the blocks answered at each
  LTT threshold; plus class-balanced test accuracy (test classes have 9,995–10,459 blocks).
- Table 4 duplicate 76.85 (transformer LAC-95 and RAPS-90 worst type) is not a copy bug: different
  types (pdf 0.768499, mp4 0.768473), equal at two decimals.

## Explanations
- TreeSHAP for LightGBM only, exact for trees (LightGBM `pred_contrib`), on a stratified test sample
  of 20 blocks per class. Global importance = mean |SHAP| over blocks and classes; per class, the top 5
  features by mean SHAP toward the true class. Spearman correlation with gain importance is reported
  as a consistency check, not as evidence.

## Case study
- Exhibit: 1 GB FAT32 image with 4096-byte clusters, equal to the model block size, so one cluster is
  one block. Built with dosfstools + mtools, without mounting: zero-filled fillers of 32–512 KB fill the
  volume except a 64 MB tail, every second filler (in allocation order) is deleted, the evidence files
  are copied in a fixed random order (seed 0), so files larger than a hole are fragmented. Then quick
  format with `mkfs.fat` on the same image.
- Ground truth comes from the FAT cluster chains before the format and is verified by reassembling
  every file to its sha256; the build also checks that the format changed no evidence cluster and
  leaves no visible file. The scan reads the formatted image with the geometry from the build record.
- Labels: file extension mapped to the FFT-75 class (aliases such as jpeg→jpg), overridden by
  `labels.csv`. Types outside FFT-75 (`unknown`, `encrypted`) are not scored for accuracy; for them and
  for free space we report mean confidence, the share abstained at each target and the conformal set
  size.
- Metrics on clusters of known type, for all clusters and by group (fragmented/contiguous,
  header/middle/tail of the file): accuracy, ECE, coverage and accuracy of answers at the 95 % and 99 %
  targets, conformal coverage and set size. Thresholds, temperature and conformal quantiles are those
  fitted on FFT-75 (transferred), unchanged.
- Carver baseline: header signatures at the start of a cluster (table in `case_study/signatures.py`),
  checked in order with specific signatures before generic ones; container formats (ZIP, OLE2, TIFF,
  ISO-BMFF) give a candidate set. Two variants: header clusters only, and propagated, where a header's
  type extends to following clusters until the next header or an all-zero cluster (the contiguity
  assumption of a simple carver, broken by fragmentation). Reported: coverage, accuracy of answers
  (true type in the candidate set), mean candidate-set size.
- Recalibration: 20 % of the image's labelled files (at least 2; grouped by file, so clusters of one
  file never fall on both sides) refit temperature, Learn-then-Test thresholds and conformal
  quantiles; both the transferred and the refitted parameters are evaluated on the other 80 %. The
  calibration files are split in half, again by file, with the FFT-75 roles: one half fits the
  temperature and gives the LTT grid (like val_a), the other half runs the LTT test and the conformal
  quantiles (like val_b), with the same functions as on FFT-75. Reason: a temperature or grid fitted
  on the data that also test the thresholds would make the candidate thresholds data-dependent again;
  the price is a smaller test half (the 99 % target needs ≥ 598 clusters in it). 20 random splits, mean ± std,
  the share of splits whose answers meet the 99 % target (at least one answer, see Trust analysis) and,
  separately, the share of splits where the threshold answers nothing (`no_answers@t`; `answered@t`
  is the count per split and group).
- Without the server (macOS, no dosfstools/mtools): `scripts/case_study_docker.sh` runs only the four
  FAT tools in a local Alpine 3.20 container and everything else on the Mac, scanning on the CPU by
  default (the transformer hung on MPS); see `docs/case_study_mac.md`. The tool versions in
  `build.json` tell a Mac-built image from a server-built one.
- `case-simulate` builds an image from test blocks of a processed dataset for smoke tests only; its
  "files" are not real files, so it is never used for the paper.

## CPU benchmark
- Decision: networks run with ONNX Runtime (opset 17, dynamic batch, batch 256, CPU execution
  provider, intra-op threads = the thread count, one inter-op thread). Reason: the PyTorch build on the
  M2 laptop has no oneDNN and its `conv1d` is about 10× slower than im2col + BLAS on the same machine,
  so PyTorch eager numbers would depend on how PyTorch was built rather than on the model. ONNX
  Runtime is the same runtime on a laptop and a server. The export is checked against PyTorch on one
  batch (maximum absolute logit difference, stored with the result); `--backend torch` remains for
  comparison.
- 20,000 official test blocks, one warm-up batch, wall-clock time of one pass; LightGBM time includes
  feature extraction. Each model is measured in a fresh process (own peak memory; LightGBM's and
  PyTorch's OpenMP runtimes in one process deadlocked on macOS). Thread counts: 1 and every CPU the
  process may use, which inside a container is the cgroup CPU limit, not the host's core count.
- Results are stored per host. The laptop needs `pip install -e ".[bench]"`; without it only the
  server CPU is reported.

## Reporting
- Every figure and table is generated by `fragtrust report` from result files; `paper/assets.json`
  lists the sources of each asset and the git commit.
- Every number in the draft is a tag resolved from a result file (`fragtrust numbers`); numbers typed
  by hand are listed for checking.
- Rounding: `.Nf` and `pctN` in the draft and all table cells round half up on the decimal value as
  written in the result file (0.8765 at one decimal in percent is 87.7; binary floating point gives
  87.6), so the text and the tables agree in the last digit.
- Figures: LNCS text width 122 mm, SVG + 600-dpi PNG, DejaVu Sans. Series colours come from a palette
  checked for colour-vision deficiency, and every series also has its own marker and line style, so
  the figures read in greyscale.
  Up to four base models per figure (fourth slot amber with diamond markers, added for ByteResNet); an
  ensemble reuses its base model's colour with a dashed line.
- Reliability figure: one row of square panels sized for five models (four base models and the
  ensemble), 122 mm wide and about 33 mm high with three models (40 mm with five). With fewer models the
  legend takes the free slots on the right. ECE before → after scaling is printed per panel; T is in
  the calibration table. Reason: the 2 × 2 grid took about 120 mm of a full page.
- Tables: mean±std without spaces ("78.67±0.08") and short headers (Acc., aECE = adaptive ECE, LTT cov./
  acc., Emp. cov., Cov./Size/Worst for conformal, Abst.); the main-results CPU columns appear only when a
  benchmark exists. The preview (`paper/src/build_preview.py`) prints the std on a small second line
  and lists tables wider than 122 mm; the Word pipeline should do the same. Reason: at 8 pt the
  "x ± y" cells wrapped mid-number and the selective table did not fit the text width.
- Submission: `paper/src/build_docx.py` writes WordprocessingML directly (no python-docx, pandoc or
  LibreOffice here). textutil's .doc -> .docx conversion loses styles, tables and page setup, so the
  template's styles, heading/reference/list numbering, A4 page with its margins, facing-page headers,
  hyphenation and default tab were read from the binary template.doc and transcribed one to one
  (names, inheritance, twips). Bold run-in labels use the template's third-level heading (18 pt before);
  tables use the template's 9 pt table text (8 pt only if 9 pt does not fit), captions above tables and
  below figures, the figure at 122 mm. Headings are numbered by Word; the build fails if a number in the
  draft differs. The template's "Authors' background" form follows the references with empty rows.
  Metadata (creator, last editor, company) is blank. `docx_preview.py` renders the .docx as HTML for
  headless Chrome; it is not Word, so its page count is an estimate. Reason: the HTML preview's own
  spacing was more compact than the template's, and only the template's styles may be submitted.

## Engineering
- Default thread counts follow the CPUs actually available (affinity mask and cgroup quota): on a
  RunPod pod `os.cpu_count()` reports the host's cores, and LightGBM with that many threads on a
  16-vCPU limit runs slower.
- Parallel feature extraction uses spawned workers: forking a process that already runs LightGBM's
  OpenMP threads is unsafe.
- The CUDA code path (bf16, GPU-resident data, GPU scanning) is covered by `scripts/smoke.sh` on the
  server; locally only CPU and MPS were tested.
