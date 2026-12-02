# Can an Examiner Trust a File Fragment Classifier? Calibration, Guaranteed Abstention and Conformal Sets from FFT-75 to a Formatted FAT32 Image

<!-- Draft v4, 2026-11-30, revised after review V1. Runs cnn_m_s0, cnn_m_s1, transformer_s0, lgbm_s0,
incl. the resampling checks (robustness.json). Every result number is a tag path:key|fmt in double
braces, checked with `fragtrust numbers`. Planned numbering: Table 1 main_results, 2 calibration,
3 violations, 4 case_study, 5 recalibration; Fig. 1 reliability, 2 disk_map.
Cut for space: figures risk_coverage, entropy, per_class_f1; tables dataset, leakage, duplicates, ood,
conformal, selective, robustness_sweep (numbers in the text). Fallback if the case study does not run: title
"... Conformal Sets for File Fragment Classifiers on FFT-75"; delete RQ4, contribution 4, Sects. 4.6 and
6.4 and "the image builder"; abstract and Sect. 7 say the guarantees hold in-benchmark on a block-shuffled
split and transfer to real media is untested; use the freed space for the conformal table.
Strip all HTML comments before export. -->

**Abstract.** After a deletion or a quick format, an examiner often sees only raw 4096-byte clusters of unknown file type. Fragment classifiers are compared by top-1 accuracy, but a forensic report needs to know when a label can be relied on. We study this on the FFT-75 benchmark (75 types) for gradient boosting on byte statistics, a byte-level convolutional network and a small byte transformer. Temperature scaling lowers the networks' expected calibration error from 0.010–0.030 to 0.002–0.005. Learn-then-Test (LTT) thresholds (δ = 0.05) let the transformer label 70.6 % of test blocks at 99.03 % accuracy for a 99 % target. Over 1,000 redraws of calibration and test data, LTT thresholds violate their target in at most 4.1 % of draws; a threshold placed exactly at the target on validation data misses in about half. A Clopper–Pearson margin stays close to δ at our calibration size but has no proof; with 1,000 calibration blocks LTT sometimes certifies nothing. The guarantees are marginal: 22–29 types fall significantly short, and under five random skewed type mixes the 95 % target holds in one. Conformal sets reach marginal coverage, but under LAC the worst type is covered in only 73.8–81.0 % of cases at 95 %. Unseen ciphertext is almost always abstained on, but among blocks of near-maximal entropy confidence separates it only weakly (AUROC ≤ 0.681), while byte entropy fails (0.498). [PENDING: FAT32 result.]

**Keywords:** File fragment classification · File carving · Calibration · Selective prediction · Conformal prediction · Digital forensics

## 1 Introduction

When files are deleted or a volume is quick-formatted, the metadata that maps clusters to files is lost, while much of the content stays on the medium. File carving recovers files from this content, typically by matching header and footer signatures [1]. A cluster from the middle of a fragmented file carries no signature. Fragment classifiers predict the file type of an isolated block of bytes, which a carver can use to select and order candidate blocks [2].

On the FFT-75 benchmark [3, 4], reported accuracy for 75 types and 4096-byte blocks has risen from 77.5 % [3] to about 82–84 % [5–7], while a CNN with about 100k parameters reaches about 79 % [8]. Errors concentrate on archives, compressed media and containers [3], so for an examiner the useful question is whether a classifier knows when it is wrong. Tool validation in digital forensics remains limited [9]. Current systems use scores heuristically: a recent carver orders blocks by a score that is "not a calibrated probability" [2], and content-type detectors reject outputs below thresholds tuned on validation data [10, 11], without a finite-sample guarantee.

We study this on FFT-75 without proposing a new architecture or claiming state-of-the-art accuracy. We train gradient boosting on byte statistics, a byte CNN and a byte transformer under one protocol and ask: (RQ1) how accurate are they; (RQ2) are their confidences calibrated, and which operating points with finite-sample guarantees do they support; (RQ3) how do they behave on high-entropy blocks and unseen ciphertext; (RQ4) do calibration and guarantees carry over to a quick-formatted FAT32 image? Our contributions are:

1. To our knowledge, the first calibration analysis of file fragment classifiers on FFT-75 (Sect. 6.2).
2. The first application of finite-sample guarantees to file fragment classification: selective labelling with a Learn-then-Test (LTT) bound on the accuracy of labelled blocks, and conformal sets. Over repeated redraws of FFT-75's block-shuffled split, a threshold read off validation data without a guarantee, the simplest form of the validation-tuned thresholds in [10, 11], misses its target about half the time; a binomial margin stays close to the risk level without a proof; and the marginal guarantees hide per-type shortfalls and weaken under skewed type mixes (Sect. 6.2).
3. An unsupervised measurement of how confidence separates unseen ciphertext from compressed and high-entropy blocks, against a byte-entropy baseline (Sect. 6.3).
4. A case study on a controlled, quick-formatted FAT32 image with ground truth, compared with a simple signature carver (Sect. 6.4) [PENDING].
5. A count of exact duplicates between the official FFT-75 test and training splits and their effect on accuracy (Sect. 3).

Code, configurations and the image builder will be released upon acceptance.

## 2 Related Work

**File fragment classification.** Early classifiers used byte statistics with support vector machines; FiFTy re-ran one of them, Sceadan, on FFT-75 (69.0 % at 4096 bytes) and introduced the benchmark with a compact 1D CNN [3]. Later work proposed depthwise-separable CNNs [8], byte-to-image ResNets [5], a dual-branch byte and image network [6] and a recurrent-convolutional hybrid [7], all evaluated by top-1 accuracy on FFT-75's split, which shuffles blocks rather than files [3]. The Tesserae corpus and its MoDiCo model [12] use file-disjoint, deduplicated splits; the public model card (the paper is not yet available) reports balanced accuracy and mentions no calibration or abstention. To our knowledge, none of these works reports calibration. Disk-image tests also measure accuracy only: FiFTy dropped to 41.4 % on a DFRWS-2006 image [3], and MimeLens classifies mid-file blocks of a constructed ext4 image [11].

**Confidence and rejection.** Magika [10] tunes one threshold per type on validation data at 99 % precision. MimeLens [11] labels a block only above a per-class threshold and shows that ciphertext collapses onto one label with high confidence. ByteRCNN [7] adds an open-set evaluation. None of these thresholds carries a finite-sample guarantee. Entropy and randomness tests cannot reliably separate encrypted from compressed fragments, even at 4–8 KB [13]; supervised discriminators trained on ciphertext do much better [13, 14].

**Calibration and guarantees.** Temperature scaling corrects much of the miscalibration of modern networks [15]; equal-mass bins make ECE less sensitive to binning [16]. Selective classification adds a reject option with a risk bound [17], and LTT casts the choice of a threshold as multiple testing with finite-sample error control [18]. Split conformal prediction gives sets with marginal coverage [19]; LAC [20], APS [21] and RAPS [22] trade set size against adaptivity, and with many classes marginal coverage can hide per-class under-coverage [23]. All assume that calibration and test data are exchangeable. The maximum softmax probability (MSP) is a standard out-of-distribution baseline [24].

## 3 Data and Leakage Check

We use FFT-75 scenario 1 [3, 4]: 75 types, 4096-byte blocks and an official split of 6,144,000 training, 768,000 validation and 768,000 test blocks. To fit our compute budget, all models are trained on a stratified subset of 20,000 blocks per type (1,500,000 blocks, 24 % of the official training split). From the validation split we draw 4,000 blocks per type and halve them per type: val_a (150,000 blocks) serves early stopping, the LightGBM grid, the temperature and the candidate thresholds; val_b (150,000 blocks) only tests thresholds and fits conformal quantiles. All results are on the full official test split. Two probe sets contain unseen data: 20,000 AES-256-CTR encryptions of random test blocks (one key, a fresh nonce per block) and 20,000 uniformly random blocks. FFT-75 has no encrypted class, but its compressed formats (7z, bz2, gz, xz, zip and others) also have near-maximal entropy.

**Leakage check.** We hashed every block of the official training and test splits (64-bit BLAKE2b). Of the test blocks, 15,942 (2.1 %) occur verbatim in the training split, 15,820 of them with the same label and 1,844 as constant blocks; our subset contains 7,513. Removing them lowers accuracy by only 0.10 points (CNN-M seed 0), 0.11 (transformer) and 0.20 (LightGBM), so we keep the test split for comparability. Blocks of one file on both sides of the split are not detected.

## 4 Methods

### 4.1 Models

**LightGBM** [25] uses 262 features: the normalised byte histogram, its entropy, mean and standard deviation of the bytes, the longest run, the bigram entropy and the share of printable bytes; leaves and learning rate are chosen on val_a (63, 0.05). Its log-probabilities serve as logits. **CNN-M** embeds bytes in 32 dimensions and applies four blocks of 1D convolution (64 to 256 channels, kernel 9), batch normalisation, GELU and max-pooling, then mean and max pooling and a linear layer (582,347 parameters). The **transformer** projects 16-byte patches of byte embeddings to 256 tokens of width 128 and applies four pre-norm encoder layers with a class token (909,899 parameters). Networks use AdamW with cosine decay and stop after five epochs without improvement in val_a accuracy (at most 30), without label smoothing, mixup or other regularisers that change confidence.

### 4.2 Calibration

With logits z and temperature T, p = softmax(z/T), and the confidence is max_k p_k. T is fitted on val_a by minimising the negative log-likelihood (NLL) [15]. We report, before (T = 1) and after scaling, ECE = Σ_b (n_b/n)·|acc_b − conf_b| over 15 equal-width bins, the same over equal-mass bins (adaptive ECE) [16], the NLL and the Brier score.

### 4.3 Selective Labelling with a Guarantee

A block is labelled automatically if its confidence s(x), the MSP after temperature scaling, reaches a threshold λ, and passed to the examiner otherwise. Coverage is the share labelled, selective accuracy the accuracy among them. For a target accuracy 1 − ε of 95 % or 99 %, the *empirical* threshold is the lowest one whose selective accuracy on val_b reaches the target. A practitioner's safer alternative is the *margin* threshold: the lowest one whose one-sided (1 − δ) Clopper–Pearson lower bound on that accuracy reaches the target. This is the exact binomial bound of SGR [17], applied to every candidate without SGR's correction for the search, so neither threshold is guaranteed.

The *LTT* threshold is the selective-classification instance of Learn-then-Test [18, Sect. 3.2] with fixed-sequence testing; it uses the same p-value as the margin and obtains validity from the testing order. (i) Candidates are fixed on val_a: λ_k is the confidence of the ⌈k·n_a/1000⌉-th most confident val_a block, k = 1, …, 1000, ordered from strictest to loosest. (ii) A set smaller than m_min = ⌈log δ / log(1 − ε)⌉ cannot pass even without errors (59 blocks at 95 %, 299 at 99 %), so candidates whose expected val_b set is below 2·m_min are dropped. (iii) In order, we test H_j: P(error | s ≥ λ_j) > ε with p_j = P(Bin(n_j, ε) ≤ e_j), where n_j val_b blocks have s ≥ λ_j and e_j of them are wrong. (iv) Testing stops at the first p_j > δ = 0.05; the threshold is the last rejected λ_j, or abstention on everything. As the grid depends only on val_a, the family-wise error is controlled at δ [18, Theorem 1, Proposition 3]: conditional on val_a, the error rate among labelled blocks exceeds ε with probability at most δ over val_b. This bounds the conditional selective risk for blocks exchangeable with val_b, including their type mix; it does not cover correlated clusters of one file.

**Checking validity.** One val_b/test split gives one realisation per run and target. We therefore pool val_b and test, redraw them 1,000 times per type with their original sizes (val_a, T and the LTT grid fixed) and refit all three thresholds on each redrawn val_b. A draw *violates* the target if the selective accuracy at the fitted threshold on the whole pool, the finite population each draw comes from, is below the target; LTT bounds this event by δ. A *test shortfall* means that the labelled blocks of the redrawn test split fall below the target. LTT bounds the risk of the population, not the accuracy on a finite test set or a single case; a test split adds sampling noise, so its shortfall rate can exceed δ when the population accuracy is close to the target. Pooling makes val_b and test exchangeable, as LTT assumes. Rates get exact Clopper–Pearson 95 % CIs. For a calibration-size sweep, val_b is subsampled to n ∈ {1k, 5k, 20k, 75k} in the same draws.

### 4.4 Conformal Prediction Sets

Split conformal prediction [19] takes the ⌈(n+1)(1−α)⌉/n quantile q̂ of the non-conformity scores of val_b blocks and their true types and returns all types whose score is at most q̂; under exchangeability the set contains the true type with probability at least 1 − α, marginally. The scores are LAC [20], randomised APS [21] and RAPS [22] (λ = 0.01, k_reg = 2), at α ∈ {0.10, 0.05}. As no guarantee here is class-conditional [23], we count the types whose coverage, or selective accuracy at the LTT threshold, is significantly below the target (one-sided exact binomial test, Holm correction over 75 types, α = 0.05).

### 4.5 High-Entropy and Unseen Data

Per bin of byte entropy (a random 4096-byte block has about 7.955 bits) we report accuracy, LTT coverage and the accuracy of labelled blocks. For the probes we report the share abstained, APS set size, the most frequent label and the AUROC against test blocks of the MSP and, as a model-free baseline, of byte entropy. As most test blocks have low entropy, we add harder references: the 31 compressed types (archives, compressed media, PDF and office containers) and the test blocks of at least 7.9 or 7.95 bits. The random probe gives the same results as AES-CTR and is not discussed further.

### 4.6 Case Study: A Controlled FAT32 Image

We build a 1 GB FAT32 image with 4096-byte clusters (one cluster is one block) with dosfstools and mtools. Every second zero-filled filler is deleted before the evidence files are copied, so files larger than a hole are fragmented; then the image is quick-formatted. Ground truth comes from the FAT chains before the format, verified by reassembling every file against its SHA-256 hash. [PENDING: evidence files.] Metrics are computed on clusters of known type, overall and by group (fragmented or contiguous; header, middle or tail), with the FFT-75 parameters transferred unchanged, and after refitting them on 20 % of the image's files (split by file, 20 repetitions, halved by file in the roles of val_a and val_b). Clusters of types outside FFT-75 are not scored. The refit stands for a reference image of the same file system and device class that an examiner builds from known files; evidence clusters are never labelled. The baseline, a simplified signature carver, labels clusters that start with a known header or, *propagated*, also the following clusters up to the next header or all-zero cluster.

## 5 Experimental Setup

Networks were trained on one NVIDIA A100-PCIE-40GB GPU, LightGBM and all analyses on its host CPUs, with PyTorch 2.6.0+cu124 and LightGBM 4.7.0. CNN-M stopped early (best epochs 17 and 24); the transformer was still improving at the 30-epoch limit. All parameters were fixed on val_a and val_b before the test split was evaluated once. We have two CNN-M seeds, both given in the text (tables: mean ± standard deviation, i.e. their spread), and one seed of the transformer and LightGBM. [PENDING: further seeds.]

Confidence intervals over test blocks come from 1,000 bootstrap resamples (95 %, percentile). They are narrow (transformer accuracy 79.53–79.71 %) and exclude seed variation. Validation and test accuracy are compared with a two-proportion z-test. To probe label shift, we reweight the test blocks to five random skewed type mixes (Zipf prior ∝ 1/rank over the 75 types in a random order) and recompute the accuracy of labelled blocks at the fixed thresholds. They are not realistic case mixes.

The models behind the published 82–84 % [5–7] are larger and trained on the full training split; we make no ranking claim. Accuracy changes the efficiency of the guarantees, not their validity [18, 19]. [PENDING: pretrained ByteResNet [5].]

## 6 Results

### 6.1 RQ1: Accuracy

The transformer is the most accurate model (79.62 %, macro-F1 79.97 %), ahead of CNN-M (78.61 and 78.73 %) and LightGBM (72.17 %) (Table 1). The networks are far smaller (2.3 and 3.7 MB against 456 MB). For the transformer, the weakest types are deb (F1 0.06), exe (0.12), 7z (0.13) and xz (0.15), as FiFTy observed for such types [3]. [PENDING: ByteResNet row.]

<!-- TABLE 1: paper/tables/main_results.md -->
**Table 1.** Accuracy and size on the official FFT-75 test split (768,000 blocks); all models trained on 1,500,000 blocks. CNN-M: mean ± standard deviation of two seeds. Training time on one GPU for the networks and on CPUs for LightGBM.

### 6.2 RQ2: Calibration and Guarantees on FFT-75

**Calibration.** Before scaling, both networks are overconfident, with an ECE of 0.025 (transformer) and 0.010 and 0.030 (CNN-M seeds 0 and 1) (Table 2, Fig. 1). The two CNN-M seeds thus differ threefold at almost equal accuracy; their bootstrap intervals do not overlap, so the gap comes from training, not test sampling. Temperature scaling lowers the ECE to 0.002 (transformer) and 0.005 and 0.005 (CNN-M). For LightGBM it changes nothing (0.011).

<!-- TABLE 2: paper/tables/calibration.md -->
**Table 2.** Calibration on the test split. ECE: 15 equal-width bins; aECE: 15 equal-mass bins (adaptive ECE); TS: after temperature scaling with T fitted on val_a; NLL: negative log-likelihood. CNN-M: mean ± standard deviation of two seeds.

<!-- FIGURE 1: paper/figures/reliability.png (.svg) -->
**Fig. 1.** Reliability diagrams on the test split (15 equal-width bins). Open grey markers: before, filled markers: after temperature scaling; grey dashed line: perfect calibration. Panel titles give the ECE before → after. CNN-M: seed 0 only (seed 1: 0.030 → 0.005).

**Selective labelling.** At the 99 % target, LTT lets the transformer label 70.6 % of the test blocks at 99.03 % accuracy, CNN-M 68.7 and 69.2 % and LightGBM 59.0 %. Table 3 summarises the 1,000 redraws (Sect. 4.3). LTT violates the target in 0.3 to 4.1 % of draws across the eight run × target cases, always within δ. The empirical threshold violates it in 48.3 to 56.1 %: placed exactly at the target, it falls short about half the time by construction. The margin stays at or below 4.3 % at almost LTT's coverage. A valid threshold thus costs a few tenths of a point of coverage; LTT's advantage over the margin is a proven rather than an observed error rate.

On the redrawn test split, LTT's labelled blocks fall short in 1.1 to 6.7 % of draws. The highest rate (transformer, 99 %; CI 5.2–8.4 %) exceeds δ without contradicting the guarantee, which concerns the pool, not a finite test split (Sect. 4.3); the pool's accuracy at this threshold lies just above 99 %. The one miss on the original split fits this: at 95 %, CNN-M seed 0 reaches 94.97 % on the test split against 95.12 % on val_a and 95.12 % on val_b. Overall accuracy does not differ between validation and test (at most 0.09 points, p ≥ 0.31); among labelled blocks, seed 0 is slightly worse on test (p = 0.005).

<!-- TABLE 3: paper/tables/violations.md -->
**Table 3.** Validity over 1,000 redraws of val_b and test (150,000 calibration blocks, δ = 0.05). Viol.: share of draws (%) whose threshold falls below the target on the pooled population, with Clopper–Pearson 95 % CI; Short.: share of draws whose labelled test blocks fall below the target; Cov.: mean test coverage (%). Emp.: lowest threshold whose val_b accuracy reaches the target; Margin: Clopper–Pearson lower bound without correction for the search.

**Small calibration sets.** Over the sweep from 1,000 to 150,000 calibration blocks (40 run × target × size cells), LTT's violation rate is at most 5.6 % (CI 4.3–7.2 %). This point and one other (5.1 %) lie slightly above δ, but all 40 CIs include values at or below 5 %, as expected for 40 cells. The margin is close to δ but unbounded (up to 5.7 %), and the empirical threshold stays at or above 46.0 %. With 1,000 blocks and a 99 % target, LTT certifies nothing in 4.6 to 15.8 % of draws for the networks and in 99.2 % for LightGBM, whose 99 % operating point (59.0 % coverage) leaves fewer than 2·m_min of 1,000 blocks (m_min = 299). Mean coverage drops to 54.7 % against 64.2 % for the margin (CNN-M seed 0).

**Per type and under a skewed type mix.** At the LTT thresholds, 22 to 29 types are significantly below the target, and labelled 7z blocks are never correct (12 to 93 blocks at 95 %). Reweighted to the five random skewed mixes, every model meets the 95 % target in 1 of 5. The worst mix, which ranks zip, djvu and m4a first, gives 89.5 to 91.1 % at 95 % and 97.2 to 98.0 % at 99 %.

**Conformal sets.** Marginal coverage matches the target for every model, method (LAC, APS, RAPS) and level; the two lowest values, both 89.998 %, miss 90 % only in the third decimal. At 95 %, LAC gives the smallest sets (transformer: 2.63 types), APS the largest (4.12). Under APS at 95 %, 28 to 36 types lie below the target, but only 16 to 18 significantly, the worst being zip at 89.9 % (transformer). Under LAC, all 21 to 25 shortfalls are significant and deeper, down to 73.8 % for pdf (CNN-M seed 0). Randomised APS returns an empty set for 3.1 % of blocks.

<!-- Table conformal: cut for space; its key numbers are in the text. -->

### 6.3 RQ3: High-Entropy and Unseen Data

Accuracy collapses near maximal entropy: the transformer is 99.1 % accurate on blocks with 4 to 5 bits per byte, but 31.3 % above 7.95 bits (LightGBM: 19.0 %), a bin of 128,974 test blocks. At 99 %, LTT labels 98.3 % of the first bin and 13.6 % of the second, and the labelled blocks above 7.95 bits are only 95.5 % accurate (CNN-M 97.4 and 96.5 %, LightGBM 94.6 %); at 95 %, all models give 80.7 to 83.4 %. The target holds on average over entropy, not within this bin. Every model abstains on at least 99.85 % of the AES-CTR blocks at 99 %, and APS sets hold 15.2 types on average (transformer). For CNN-M the most frequent AES-CTR label is 7z (69.8 %, seed 0; 30.1 %, seed 1), as in the single surrogate label of MimeLens [11] but with low confidence.

Against all test blocks, byte entropy separates AES-CTR almost as well as the MSP (AUROC 0.911 vs. 0.936, transformer), but this reference is easy. Against the compressed types, the MSP reaches 0.869–0.880 for the networks and byte entropy 0.835; against blocks of at least 7.9 bits, 0.842–0.857 vs. 0.800; at 7.95 bits, where byte entropy is at chance (0.498), 0.665–0.681 (transformer CI 0.678–0.684). Discriminators trained on ciphertext reach 0.92–0.96 binary accuracy against zip and gzip at 4 KB [13, 14] (a qualitative comparison: metrics differ). Abstention is thus a weak encryption detector; a dedicated detector should be run on the abstained blocks.

### 6.4 RQ4: Transfer to a Controlled FAT32 Image

[PENDING: case study, Tables 4–5 and Fig. 2.] At 99 %, the LTT half of a refit needs at least 299 error-free labelled clusters to certify anything, and clusters of one file are correlated.

<!-- TABLE 4: paper/tables/case_study.md; TABLE 5: paper/tables/recalibration.md; FIGURE 2: paper/figures/disk_map.png (not generated yet) -->

## 7 Discussion and Limitations

**Guidance for examiners.** A threshold read off a validation curve is not enough when a report states an accuracy; a binomial margin or LTT is, and only LTT comes with a proof. On FFT-75's block-shuffled split, LTT's bound holds with probability 1 − δ over the calibration data, for a population of blocks drawn like them. It does not bound one case: the labelled clusters of a single image are a finite sample and can fall below the target even when the bound holds. A case dominated by a few types is a different mix (label shift), so an examiner should report accuracy per type or recalibrate for the case's mix. The bound holds on average over types and byte entropy, not for 7z or for blocks above 7.95 bits; conformal coverage likewise fails for zip and pdf. Abstention on high-entropy blocks means "compressed or encrypted, type uncertain", not "encrypted". [PENDING: transfer to a new medium (Sect. 6.4).]

**Limitations.** Our models are small, trained on 24 % of the official training split, with two seeds for CNN-M and one for the others; the transformer had not converged. Our best model is 2–4 points below the best published ones, whose calibration remains open, and larger or longer-trained networks may be more overconfident [15]. The guarantees are marginal over calibration draws, blocks and types; we did not try class-conditional methods [23] or deep ensembles [26], and did not reproduce Magika's per-type thresholds [10]. Label-shift-weighted conformal prediction [27] and PAC sets under label shift [28] restore coverage when the type mix is known or estimated; an LTT analogue is future work. The leakage check finds exact duplicates only, the probes are synthetic rather than real encrypted containers, and we did not consider anti-forensic manipulation. The case study uses one image, one file system and files chosen by us, and its clusters are correlated, so guarantees on it are empirical, not formal.

## 8 Conclusion

For our small models trained on a quarter of FFT-75, temperature scaling makes byte-level networks close to calibrated. Over repeated redraws, LTT thresholds stayed within δ, thresholds without a margin missed about half the time, and a binomial margin stayed close to δ without a proof; LTT's guarantee costs coverage only when calibration data are few. All guarantees are marginal and weaken for single types and skewed type mixes. Abstention flags ciphertext but does not detect encryption. [PENDING: RQ4.] Future work includes real media, label-shift-aware guarantees, stronger models and file-disjoint evaluation.

## References

1. Garfinkel, S.L.: Carving contiguous and fragmented files with fast object validation. Digit. Investig. 4(Suppl.), 2–12 (2007). https://doi.org/10.1016/j.diin.2007.06.017
2. Waguespack, K., Goodwin, S., Hendrick, G., Hildebrand, S., Landaiche III, T., Li, M., McCain, J., Saizan, T., Tucker, J., Ghawaly, J.M., Richard III, G.G.: Scalpel3: A high-performance data carving architecture for recovery of fragmented files. arXiv preprint arXiv:2608.20363 (2026)
3. Mittal, G., Korus, P., Memon, N.: FiFTy: Large-scale file fragment type identification using convolutional neural networks. IEEE Trans. Inf. Forensics Secur. 16, 28–41 (2021). https://doi.org/10.1109/TIFS.2020.3004266
4. Mittal, G., Korus, P., Memon, N.: File fragment type (FFT) - 75 dataset. IEEE DataPort (2019). https://doi.org/10.21227/kfxw-8084
5. Liu, W., Wang, Y., Wu, K., Yap, K.H., Chau, L.P.: A byte sequence is worth an image: CNN for file fragment classification using bit shift and n-gram embeddings. In: IEEE 5th International Conference on Artificial Intelligence Circuits and Systems (AICAS), pp. 1–5. IEEE (2023). https://doi.org/10.1109/AICAS57966.2023.10168636
6. Liu, W., Wu, K., Liu, T., Wang, Y., Yap, K.H., Chau, L.P.: ByteNet: Rethinking multimedia file fragment classification through visual perspectives. IEEE Trans. Multimedia 27, 1305–1319 (2025). https://doi.org/10.1109/TMM.2024.3521830
7. Skračić, K., Petrović, J., Pale, P.: ByteRCNN: Enhancing file fragment type identification with recurrent and convolutional neural networks. IEEE Access 11, 138176–138187 (2023). https://doi.org/10.1109/ACCESS.2023.3340441
8. Felemban, M., Ghaleb, M., Saaim, K., AlSaleh, S., Almulhem, A.: File fragment type classification using light-weight convolutional neural networks. IEEE Access 12, 157179–157191 (2024). https://doi.org/10.1109/ACCESS.2024.3486180
9. Horsman, G.: Tool testing and reliability issues in the field of digital forensics. Digit. Investig. 28, 163–175 (2019). https://doi.org/10.1016/j.diin.2019.01.009
10. Fratantonio, Y., Invernizzi, L., Farah, L., Thomas, K., Zhang, M., Albertini, A., Galilee, F., Metitieri, G., Cretin, J., Petit-Bianco, A., Tao, D., Bursztein, E.: Magika: AI-powered content-type detection. In: IEEE/ACM 47th International Conference on Software Engineering (ICSE), pp. 2638–2649. IEEE (2025). https://doi.org/10.1109/ICSE55347.2025.00158
11. Bommarito II, M.J.: MimeLens: Position-agnostic content-type detection for binary fragments. arXiv preprint arXiv:2606.04171 (2026)
12. Anonymous: MoDiCo model card, companion to "Tesserae and MoDiCo: A billion-fragment dataset and multi-branch architecture for file fragment classification". Hugging Face (2026). https://huggingface.co/TesseraeAnon/modico, last accessed 2026/11/30
13. De Gaspari, F., Hitaj, D., Pagnotta, G., De Carli, L., Mancini, L.V.: EnCoD: Distinguishing compressed and encrypted file fragments. In: Kutyłowski, M., Zhang, J., Chen, C. (eds.) Network and System Security (NSS 2020). LNCS, vol. 12570, pp. 42–62. Springer, Cham (2020). https://doi.org/10.1007/978-3-030-65745-1_3
14. De Gaspari, F., Hitaj, D., Salaris, S., Mancini, L.V.: When entropy is not enough: Multi-modal classification of encrypted and compressed data fragments. arXiv preprint arXiv:2605.31337 (2026)
15. Guo, C., Pleiss, G., Sun, Y., Weinberger, K.Q.: On calibration of modern neural networks. In: Proceedings of the 34th International Conference on Machine Learning (ICML). PMLR, vol. 70, pp. 1321–1330 (2017)
16. Nixon, J., Dusenberry, M., Jerfel, G., Nguyen, T., Liu, J., Zhang, L., Tran, D.: Measuring calibration in deep learning. arXiv preprint arXiv:1904.01685 (2019)
17. Geifman, Y., El-Yaniv, R.: Selective classification for deep neural networks. In: Advances in Neural Information Processing Systems 30 (NIPS) (2017)
18. Angelopoulos, A.N., Bates, S., Candès, E.J., Jordan, M.I., Lei, L.: Learn then test: Calibrating predictive algorithms to achieve risk control. Ann. Appl. Stat. 19(2), 1641–1662 (2025). https://doi.org/10.1214/24-AOAS1998
19. Angelopoulos, A.N., Bates, S.: Conformal prediction: A gentle introduction. Found. Trends Mach. Learn. 16(4), 494–591 (2023). https://doi.org/10.1561/2200000101
20. Sadinle, M., Lei, J., Wasserman, L.: Least ambiguous set-valued classifiers with bounded error levels. J. Am. Stat. Assoc. 114(525), 223–234 (2019). https://doi.org/10.1080/01621459.2017.1395341
21. Romano, Y., Sesia, M., Candès, E.J.: Classification with valid and adaptive coverage. In: Advances in Neural Information Processing Systems 33 (NeurIPS) (2020)
22. Angelopoulos, A.N., Bates, S., Malik, J., Jordan, M.I.: Uncertainty sets for image classifiers using conformal prediction. In: International Conference on Learning Representations (ICLR) (2021)
23. Ding, T., Angelopoulos, A.N., Bates, S., Jordan, M.I., Tibshirani, R.J.: Class-conditional conformal prediction with many classes. In: Advances in Neural Information Processing Systems 36 (NeurIPS), pp. 64555–64576 (2023)
24. Hendrycks, D., Gimpel, K.: A baseline for detecting misclassified and out-of-distribution examples in neural networks. In: International Conference on Learning Representations (ICLR) (2017)
25. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., Liu, T.Y.: LightGBM: A highly efficient gradient boosting decision tree. In: Advances in Neural Information Processing Systems 30 (NIPS) (2017)
26. Lakshminarayanan, B., Pritzel, A., Blundell, C.: Simple and scalable predictive uncertainty estimation using deep ensembles. In: Advances in Neural Information Processing Systems 30 (NIPS) (2017)
27. Podkopaev, A., Ramdas, A.: Distribution-free uncertainty quantification for classification under label shift. In: Proceedings of the 37th Conference on Uncertainty in Artificial Intelligence (UAI). PMLR, vol. 161, pp. 844–853 (2021)
28. Si, W., Park, S., Lee, I., Dobriban, E., Bastani, O.: PAC prediction sets under label shift. In: International Conference on Learning Representations (ICLR) (2024)
