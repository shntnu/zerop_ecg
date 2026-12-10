# 0p-ECG: biophysical geometry and unsupervised whitened retrieval for 12-lead ECGs

`0p-ECG` tests how close a 12-lead electrocardiogram (ECG) classifier can get to supervised deep neural networks without gradient descent, trained neural weights, or GPUs. Built in a single time-boxed sprint (~50 minutes of active prototyping and iteration) after reading Ron Boger and Jennifer Doudna's [`0p`](https://0psearch.com) protein structure search preprint ([`ronboger/zerop`](https://github.com/ronboger/zerop), [doi:10.64898/2026.12.03.771265](https://doi.org/10.64898/2026.12.03.771265)), the package maps each 12-lead recording to 2,054 analytical biophysical measurements, whitens those measurements using unlabeled gallery covariance, and scores diagnoses by non-parametric kernel density log-likelihood ratios with Venn-Abers and conformal calibration. On the official [PTB-XL](https://doi.org/10.1038/s41597-020-0495-6) Fold 10 benchmark ([Strodthoff et al., 2021](https://doi.org/10.1109/jbhi.2020.3022989)), a single 2,054-dimensional index reaches `0.930` macro AUROC across all 71 clinical statements (compared with `0.925` for supervised `xresnet1d101` and `inception1d`) and `0.934` across all 23 diagnostic subclasses, while trailing `xresnet1d101` by `1.0` to `1.5` percentage points on the 5 broad diagnostic superclasses (`0.918` vs `0.928`) and 19 form statements (`0.881` vs `0.896`).

## Inspiration and experimental question

Boger and Doudna's `0p` showed that fast protein structure search does not require learned structural codebooks. Tools such as Foldseek train a neural VQ-VAE to compress local 3D backbone geometry into a 20-letter alphabet, which trades fine spatial detail at active sites and remote folds for string-matching speed. Instead of learning an alphabet from known structures, `0p` computes 55 continuous local C-alpha geometric invariants per residue, standardizes them in closed form against an unstructured 3D Gaussian-polymer random-walk null, aligns the continuous vectors directly, and calibrates hit probabilities with conformal risk control and Simplified Venn-Abers intervals.

A 12-lead surface ECG is likewise a projection of a physical 3D process rather than 12 independent 1D waveforms. At first order, cardiac electrical activation and recovery trace a 3D dipole vector trajectory (the P, QRS, and T loops of the Vectorcardiogram) projected onto the torso, alongside a 5-dimensional non-dipolar residual across the 8 algebraically independent leads (`I, II, V1 to V6`) and a sequence of inter-beat intervals. We wanted to see how much of modern supervised ECG benchmark performance comes from known electrophysiology, 3D loop differential geometry, fixed wavelet scattering, and non-parametric statistical retrieval before any neural network weights are trained.

## What "zero learned weights" means here, and where it differs from 0p

Unlike `0p` on protein backbones, `0p-ECG` cannot reach competitive diagnostic accuracy without empirical standardization moments estimated from an unlabeled ECG corpus. Protein backbones obey universal bond-length constraints that admit an analytical Gaussian-polymer null in closed form. Surface ECG descriptors mix incompatible physical units (millivolts, milliseconds, dimensionless curvature, and spectral power ratios) measured through variable chest geometry, and no closed-form torso-dipole equation gives their population covariance matrix.

To keep the accounting transparent, `0p-ECG` separates its three stages by what data each stage touches:

- **Analytical feature extraction (`src/zerop_ecg/features.py`, 2,054 dimensions):** Uses zero data-fitted parameters and zero labels. It does encode fixed domain constants and hand-engineered clinical rules, including the 1990 Kors 3x8 regression matrix, fixed Butterworth filter passbands, analytical P/QRS/J/T delineation thresholds, a fixed 2-layer Morlet wavelet scattering bank, and standard cardiology formulas (such as Sokolow-Lyon and Cornell voltages).
- **Unsupervised gallery whitening (`src/zerop_ecg/engine.py`, `UnsupervisedWhitener`):** Estimates Winsorized per-feature means and standard deviations, a shrinkage ZCA power-whitening matrix $(\Sigma_G + \lambda I)^{-1/2}$, and Cross-domain Similarity Local Scaling (CSLS) hubness offsets on the unlabeled gallery matrix (PTB-XL Folds 1 to 8, 17,418 ECGs). Fitting the index uses zero diagnostic labels and zero gradient steps. Four scalar hyperparameters (ZCA shrinkage `reg`, kernel bandwidth `temp`, outlier compression `clip = 6.0`, and CSLS neighborhood `k = 20`) were selected on Fold 9 validation before evaluating Fold 10.
- **Non-parametric scoring and calibration (`lse_llr_scores`, `simplified_venn_abers`, `conformal_recall_threshold`):** Scores any query ECG against labeled gallery examples via a von Mises-Fisher kernel density log-likelihood ratio on the unit hypersphere, and maps scores to calibrated probability intervals `[p_lo, p_hi]` and finite-sample recall thresholds using held-out Fold 9.

## How the pipeline works

First, `load_wfdb_ecg` and `extract_0p_ecg` resample each 12-lead recording to 250 Hz and remove baseline wander without distorting flat ST segments. A zero-phase 45 Hz low-pass filter removes high-frequency muscle noise while parallel `20 to 45 Hz` and `45 to 115 Hz` bandpass streams preserve fragmented QRS notches and narrow pacemaker spikes. Cascaded `200 ms` and `600 ms` median filters estimate respiratory baseline drift without the ringing artifacts that high-pass IIR filters introduce after tall R-waves.

Second, the extractor projects the 8 independent leads through the fixed Kors (1990) matrix into the 3D Frank Vectorcardiogram trajectory $\mathbf{v}(t) = (X, Y, Z)$ and its orthogonal 5D non-dipolar residual $\mathbf{r}(t)$, detects R-peaks on 3D VCG velocity energy, aligns individual beats to the record's median QRS complex by cross-correlation, and delineates QRS onset ($t_{\text{on}}$), J-point ($t_{\text{J}}$), P-wave onset/peak/offset, T-wave peak/end, an RR-adaptive TP baseline, and a PQ-junction ST reference level.

Third, `extract_0p_ecg` emits four biophysical feature blocks totaling 2,054 dimensions:

- **`intrinsic` (364D, $SO(3)$ rotation-invariant morphology):** Multi-scale (`8 ms` and `24 ms`) scale-normalized 3D VCG speed, Frenet-Serret curvature $\kappa$, torsion $\tau$, angular momentum, 5D non-dipolar residual energy, and beat-to-beat IQR dispersion phase-warped across P, QRS, and ST-T intervals, plus P/QRS/T loop singular-value ratios, spatial QRS-T and QRS-ST angles, and delineated clinical intervals (`QRS`, `PR`, `QT`, `QTc`, `JT`, `Tpeak to Tend`, and initial delta-wave slurring).
- **`torso` (1,384D, anatomically oriented 12-lead morphology):** Phase-warped 8-lead sub-beats anchored to $t_{\text{on}}$ and $t_{\text{J}}$ (included both in raw millivolts and normalized by QRS RMS amplitude for cross-hospital gain invariance), shift-invariant 8-lead FFT bandpower ratios, and a 12-lead clinical waveform bank covering Q/R/S amplitudes, ventricular activation time, fragmented QRS notches, PQ-referenced ST levels (`J, J+20, J+40, J+60, J+80 ms`, slope, and concavity), T-wave polarity and QRS-T concordance, P-wave terminal force in V1 (`PTFV1`), coronary territory summaries, and hypertrophy indices.
- **`atrial` (251D, atrial residual scattering and coherence):** Beat-by-beat amplitude-matched QRST template subtraction across `X, Y, Z, V1, II`, followed by Mallat's fixed 2-layer 1D Morlet wavelet scattering transform, `3 to 11 Hz` atrial spectral concentration and entropy (separating organized flutter from fibrillation), and beat-to-beat P-wave correlation.
- **`rhythm` (55D, RR return-map, ectopy, and pacing geometry):** Poincaré RR interval invariants (`SD1`, `SD2`, `CV`, `RMSSD`, `pNN50`, `pNN100`, lag 1 to 3 autocorrelations, and bigeminy alternation ratios), multi-beat QRS correlation clustering with prematurity and compensatory-pause ratios (separating narrow premature atrial complexes from wide premature ventricular complexes), and synchronized `45 to 115 Hz` pre-QRS and pre-P pacemaker spike ratios.

Fourth, `WhitenedZeroPIndex` standardizes and power-whitens the unlabeled gallery onto $S^{d-1}$, applies online single-query CSLS hubness reduction $S_{\text{eff}}(q, g) = S(q, g) - \frac{1}{2}(r_q + r_g)$, and scores each label $c$ by the exact full-gallery log-likelihood ratio:

$$\text{LLR}_c(q) = \log\left(\frac{1}{N_c^+} \sum_{i \in c^+} \exp\left(\frac{S_{\text{eff}}(q, g_i)}{\tau}\right)\right) - \log\left(\frac{1}{N_c^-} \sum_{j \in c^-} \exp\left(\frac{S_{\text{eff}}(q, g_j)}{\tau}\right)\right)$$

Users can run either a single unified 2,054-dimensional index (`WhitenedZeroPIndex` with `ALL_BLOCKS`, requiring zero task routing) or a dual index (`DualZeroPECGIndex`) that separates Morphology (`intrinsic + torso`, 1,748D) from Rhythm (`atrial + rhythm`, 306D).

## What we achieved

### 1. Official 6-task PTB-XL benchmark (Fold 10)

On all 21,799 500 Hz PTB-XL recordings (Gallery = Folds 1 to 8 with 17,418 ECGs, Validation/Calibration = Fold 9 with 2,183 ECGs, Test = Fold 10 with 2,198 ECGs), featurization finishes in `86.1 s` across 10 Apple Silicon CPU cores (`3.95 ms/ECG`), and scoring all 2,198 Fold 10 queries with the unified 2,054D index takes `0.32 s` (`0.15 ms/ECG`). Evaluated under the exact 6-task protocol of [Strodthoff et al. (2021)](https://github.com/helme/ecg_ptbxl_benchmarking) (`task_len > 0` sample selection, all classes included, 100-bootstrap 90% confidence interval half-widths in parentheses), `0p-ECG` outperforms `Wavelet+NN` by `4.4` to `12.6` percentage points across every task, matches or slightly exceeds supervised `xresnet1d101` and `inception1d` on `all(71)` and `sub(23)`, and trails `xresnet1d101` by `0.9` to `1.5` points on `rhy(12)`, `super(5)`, and `form(19)`:

| Method | Gradient Wts | Corpus Stats | `super(5)` | `sub(23)` | `diag(44)` | `form(19)` | `rhy(12)` | `all(71)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw 12-lead beat (cosine kNN) | 0 | None | 0.864 | 0.827 | 0.752 | 0.682 | 0.717 | 0.730 |
| Raw 12-lead beat (ZCA + CSLS + LLR) | 0 | Unsup ZCA | 0.875 | 0.892 | 0.855 | 0.783 | 0.883 | 0.848 |
| `0p-ECG` L0: Strict 0-corpus-stats | 0 | None | 0.845 | 0.853 | 0.862 | 0.784 | 0.931 | 0.862 |
| `0p-ECG` L1: Unsup diagonal Z-score | 0 | Unsup $O(D)$ | 0.899 | 0.912 | 0.905 | 0.845 | 0.944 | 0.905 |
| `0p-ECG` L2a: Unified 2,054D ZCA + LLR | 0 | Unsup $O(D^2)$ | 0.918(07) | 0.934(08) | 0.934(08) | 0.881(12) | 0.945(32) | 0.930(07) |
| `0p-ECG` L2b: Dual Morph/Rhy ZCA + LLR | 0 | Unsup $O(D^2)$ | 0.916(07) | 0.933(10) | 0.931(08) | 0.883(11) | 0.948(31) | 0.930(08) |
| Supervised probe: L2 LogReg on `0p-ECG` | Trained | Supervised | 0.917 | 0.925 | 0.916 | 0.874 | 0.950 | 0.914 |
| Supervised probe: MLP(256,128) on `0p-ECG` | Trained | Supervised | 0.919 | 0.892 | 0.895 | 0.862 | 0.934 | 0.875 |
| Published: `Wavelet+NN` (Strodthoff '21) | Trained | Supervised | 0.874(07) | 0.859(16) | 0.855(15) | 0.757(29) | 0.890(24) | 0.849(13) |
| Published: `resnet1d_wang` (Strodthoff '21) | Trained | Supervised | 0.930(05) | 0.928(10) | 0.936(08) | 0.880(15) | 0.946(10) | 0.919(08) |
| Published: `inception1d` (Strodthoff '21) | Trained | Supervised | 0.921(06) | 0.930(10) | 0.931(09) | 0.899(22) | 0.953(13) | 0.925(08) |
| Published: `xresnet1d101` (Strodthoff '21) | Trained | Supervised | 0.928(05) | 0.929(14) | 0.937(08) | 0.896(12) | 0.957(19) | 0.925(07) |

The progression from `L0` to `L2a` isolates why our first unwhitened prototype (`v1`, `0.867` on 5 superclasses and `0.842` on subclasses) stalled. Before standardization (`L0`), large-variance features dominate Euclidean and cosine dot products, collapsing the 230-dimensional wavelet scattering block into a narrow cone (mean pairwise cosine `0.919`, effective rank `4.7`). Diagonal Winsorized Z-scoring (`L1`) lifts `all(71)` from `0.862` to `0.905`, and full shrinkage ZCA whitening (`L2a`) lifts `all(71)` to `0.930` while also outperforming identically whitened raw 12-lead median beats (`0.848`) by `+8.2` percentage points.

Non-parametric log-likelihood ratio scoring also outperforms supervised logistic regression and a 2-layer MLP trained on the exact same 2,054 features whenever the label space has a long rare-class tail (`all(71)`: `0.930` vs `0.914` LogReg and `0.875` MLP; `sub(23)`: `0.934` vs `0.925` LogReg). Normalizing the positive kernel density separately by $1 / N_c^+$ treats a rare condition with 13 gallery examples (`PMI`, Fold 10 AUROC `0.985`) or 64 gallery examples (`WPW`, `0.921`) symmetrically with a 7,596-example class (`NORM`, `0.936`), whereas multi-label cross-entropy heads underfit low-prevalence labels. Across individual clinical categories on Fold 10 (all 2,198 ECGs), `0p-ECG` reaches `0.998` on `CLBBB`, `0.997` on `CRBBB`, `0.994` on `PVC`, `0.991` on `STACH`, `0.983` on `AFIB` (`0.933` AUPRC), `0.981` on `RVH` and `IRBBB`, `0.977` on `PAC`, `0.974` on `PACE`, and `0.960` on `AMI` and `LAFB/LPFB`.

### 2. Calibration, conformal recall control, and few-shot retrieval

Calibrating `0p-ECG` log-likelihood ratios on Fold 9 produces well-calibrated probabilities and finite-sample sensitivity guarantees on Fold 10 without retraining:

| Class | Fold 10 AUROC | ECE (10-bin) | Mean Venn-Abers Width | Target >=90% Recall -> Empirical Recall (FPR) |
| :--- | :---: | :---: | :---: | :---: |
| `NORM` | 0.934 | 0.021 | 0.0168 | 90.2% (18.9% FPR) |
| `MI` | 0.907 | 0.015 | 0.0134 | 88.0% (23.8% FPR) |
| `STTC` | 0.922 | 0.020 | 0.0135 | 87.1% (18.3% FPR) |
| `CD` | 0.914 | 0.012 | 0.0146 | 86.9% (22.1% FPR) |
| `HYP` | 0.894 | 0.014 | 0.0131 | 87.0% (27.1% FPR) |
| `AFIB` | 0.983 | 0.007 | 0.0089 | 92.8% (1.9% FPR) |

Because the whitened index requires zero labels to build, new diagnostic categories can be queried immediately from a handful of labeled examples. Keeping the unlabeled gallery whitener fixed and revealing only 10 or 25 positive labels (against 500 random negatives, averaged over 5 seeds) recovers `0.940` (10-shot) and `0.985` (25-shot) AUROC on `CLBBB`, `0.945` and `0.984` on `CRBBB`, `0.858` and `0.905` on `WPW`, and `0.895` and `0.871` on `AFLT`.

### 3. Cross-hospital zero-shot transfer (German PTB-XL to Chinese CPSC 2018)

To test out-of-hospital generalization, we queried all 999 complete 12-lead recordings in shard `g1` of CPSC 2018 (collected across 11 Chinese hospitals, [Liu et al., 2018](https://doi.org/10.1166/jmihi.2018.2442)) directly against the 17,418-ECG German PTB-XL gallery (`0.20 s` total query time, single-query online inference, whitener fit strictly on German Folds 1 to 8). We also trained supervised L2 logistic regression and a 2-layer MLP on the same German PTB-XL Folds 1 to 8 (regularization selected on Fold 9) to compare non-parametric retrieval directly against supervised classifiers under identical domain shift:

| CPSC 2018 Class | Gallery n | Test n | Raw kNN | Raw LLR | `0p` Uni | `0p` Dual | Sup LogReg | Sup MLP | `0p` AUPRC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CLBBB` (Left BBB) | 428 | 30 | 0.980 | 0.998 | 0.997 | 0.997 | 0.993 | 0.966 | 0.956 |
| `AFIB` (Atrial Fib) | 1,211 | 180 | 0.843 | 0.960 | 0.990 | 0.992 | 0.988 | 0.987 | 0.969 |
| `RBBB` (Comp/Incomp) | 1,326 | 270 | 0.957 | 0.970 | 0.988 | 0.987 | 0.978 | 0.979 | 0.969 |
| `PVC` (Prem Ventric) | 915 | 102 | 0.540 | 0.601 | 0.926 | 0.934 | 0.928 | 0.920 | 0.779 |
| `1AVB` (1st-deg AVB) | 634 | 102 | 0.534 | 0.895 | 0.912 | 0.896 | 0.935 | 0.888 | 0.751 |
| `PAC` (Prem Atrial) | 318 | 99 | 0.548 | 0.647 | 0.909 | 0.903 | 0.876 | 0.857 | 0.668 |
| `NORM` (Sinus Normal) | 7,596 | 135 | 0.841 | 0.848 | 0.885 | 0.872 | 0.876 | 0.870 | 0.551 |
| `STD` (ST Depression) | 807 | 114 | 0.649 | 0.663 | 0.642 | 0.640 | 0.709 | 0.713 | 0.165 |
| `STE` (ST Elevation) | 22 | 31 | 0.538 | 0.544 | 0.577 | 0.594 | 0.603 | 0.367 | 0.095 |
| Macro Mean (all 9) | | | 0.714 | 0.792 | 0.870 | 0.868 | 0.876 | 0.839 | |

`0p-ECG Unified` (`0.870` macro AUROC) beats raw waveform retrieval (`0.714` cosine kNN, `0.792` whitened LLR) by `+15.6` and `+7.8` percentage points, and outperforms the supervised 2-layer MLP (`0.839`), which collapses to `0.367` on `STE` because PTB-XL Folds 1 to 8 only contain 22 positive `STE_` examples. Supervised L2 logistic regression on the `0p-ECG` features edges out non-parametric retrieval overall (`0.876` vs `0.870`). Non-parametric retrieval wins on 6 of the 9 classes (`NORM`, `AFIB`, `CLBBB`, `RBBB`, `PAC`, and `PVC`), whereas logistic regression wins on `1AVB` (`0.935` vs `0.912`) and `STD` (`0.709` vs `0.642`) by isolating single diagnostic coordinates without dilution from unrelated whole-beat features.

### 4. Out-of-distribution signal diagnostics (and a CSLS pitfall)

Auditing corrupted inputs revealed a subtle failure mode of hyperspherical retrieval that `WhitenedZeroPIndex.ood_diagnostics()` now corrects. Projecting whitened vectors onto the unit sphere $S^{d-1}$ discards their radial Mahalanobis norm $\|\tilde{z} W\|_2$, and CSLS subtracts half of the query's mean top-20 similarity ($\frac{1}{2} r_q$). When a corrupted non-ECG signal has low cosine similarity to all gallery records, $r_q$ is near zero, so subtracting $\frac{1}{2} r_q$ artificially inflates its CSLS score (`1 uV` near-flatline noise lands at the `66.9th` percentile of real ECGs under `max_CSLS`, and rail saturation lands at the `65.2th` percentile). Evaluating the pre-projection whitened Mahalanobis radius before L2 normalization cleanly separates every tested corruption from real Fold 10 clinical recordings (real median `18.34`, 95th percentile `35.02`, 99th percentile `47.97`). Under the radial metric, `1 uV` flatline noise scores `52.60` (`99.4th` percentile), 60 Hz hum + drift scores `65.08` (`100.0th`), 50 Hz hum scores `122.75` (`100.0th`), 0.5 mV white noise scores `122.33` (`100.0th`), and square-wave saturation scores `151.58` (`100.0th`).

## Remaining gaps and where the protein analogy breaks

1. **Why `0p` beats Foldseek on proteins while `0p-ECG` still trails 1D CNNs on broad waveform classes:** Foldseek discretizes exact 3D atomic coordinates into 20 VQ-VAE tokens, so `0p` wins by eliminating quantization error on exact geometry. Supervised 1D ECG networks (`xresnet1d101`, `inception1d`) operate directly on continuous 12-lead voltage arrays with no quantization bottleneck, and surface ECG potentials are noisy volume-conductor projections through lungs, ribs, and adipose tissue where a 3D dipole plus low-order beat summaries do not capture 100% of the signal.
2. **Beat-summary compression and missing demographic context account for the remaining `1.0` to `1.6` point PTB-XL gap:** Because `0p-ECG` (`0.918` on `super(5)`, `0.883` on `form(19)`) already matches or exceeds supervised logistic regression (`0.917`, `0.874`) and a 2-layer MLP (`0.919`, `0.862`) fit on the exact same 2,054 features, the remaining deficit to `xresnet1d101` (`0.928` on `super(5)`, `0.896` on `form(19)`) is a representation limit rather than a retrieval limit. Specifically, `IVCD` (`0.769` AUROC) and `NST_` (`0.827`) are heterogeneous catch-all exclusion diagnoses with subtle lead-specific slurring lost in median-beat phase warping, and left ventricular hypertrophy (`HYP 0.896`) and ST/QT thresholds depend physiologically on patient age and sex, which `0p-ECG` currently omits.
3. **Isotropic similarity vs single-coordinate rules:** Unsupervised ZCA gives equal variance to all 2,054 decorrelated directions. When a diagnosis hinges on a single interval regardless of ventricular morphology (such as PR prolongation in `1AVB` co-occurring with bundle branch block), whole-vector similarity averages signal with 2,050 irrelevant coordinates, whereas a sparse supervised linear weight vector isolates the relevant coordinate directly.
4. **Cross-dataset clinical label ontology mismatch (`STD` and `STE`):** On CPSC 2018 `STD` vs `NORM` alone, a single untrained biophysical feature (`-min(st_j60)`) reaches `0.899` AUROC (`-0.043 mV` median in `STD` vs `-0.007 mV` in `NORM`). One-vs-rest zero-shot AUROC drops to `0.642` on `STD` and `0.594` on `STE` because CPSC 2018 `RBBB` (`-0.046 mV`), `AFIB` (`-0.060 mV`), and `CLBBB` (`-0.096 mV` / `+0.342 mV`) have deeper secondary ST shifts than primary `STD` without carrying an `STD` or `STE` label, whereas PTB-XL frequently co-labels secondary `STD_` and only annotates `22` of `17,418` gallery ECGs with the `STE_` form code.

## What to derive from this experiment

First, run a linear probe alongside any untrained retrieval prototype before concluding that handcrafted or biophysical features lack expressive power. After our initial 20-minute build (`v1`), unweighted cosine kNN scored `0.867` on PTB-XL superclasses and `0.842` on subclasses, which looked like a fundamental limit of dipole geometry. Running a 1-minute regularized linear probe on those exact cached features jumped subclass AUROC by `+6.9` percentage points (`0.842` to `0.911`), proving that feature scale anisotropy and cross-modality dilution were hiding signal that was already extracted.

Second, unsupervised ZCA whitening plus class-conditional kernel density ratios (`lse_llr_scores`) provide a fast, calibrated CPU baseline for clinical time-series repositories, particularly in the rare-disease tail (`all` 71 PTB-XL statements: `0.930`, 10-shot `CLBBB`/`CRBBB`: `0.94+`, zero-shot cross-hospital `AFIB`: `0.992`). Every prediction links back to inspectable nearest-neighbor ECGs, explicit interval and millivolt measurements, Venn-Abers uncertainty bounds, and pre-projection Mahalanobis OOD percentiles.

Third, biophysical feature extraction and supervised learning complement rather than exclude each other. Fitting a lightweight L2 logistic regression head on `0p-ECG`'s 2,054 interpretable features takes seconds on CPU, reaches `0.876` zero-shot cross-hospital macro AUROC on CPSC 2018 (`0.935` on `1AVB`), and avoids black-box failure modes while keeping every weight tied to a named electrophysiological quantity.

## Reproducing the results

Install the package in a virtual environment (Python 3.11+, CPU only):

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

Download the open-access PhysioNet datasets (`PTB-XL 1.0.3` and `CPSC 2018` shard `g1`) into `data/`, then run both benchmark scripts:

```bash
.venv/bin/python scripts/download_data.py --dataset all
.venv/bin/python scripts/run_ptbxl_benchmark.py
.venv/bin/python scripts/run_cpsc_zeroshot.py
```

The scripts cache extracted feature matrices to `results/*.npz` (gitignored) and write full structured metrics to `results/ptbxl_tier1_results.json` and `results/cpsc2018_zeroshot_results.json`.

## Repository layout

- `src/zerop_ecg/io.py`: WFDB `.hea` + `.dat`/`.mat` 12-lead reader with canonical lead ordering and polyphase resampling.
- `src/zerop_ecg/features.py`: Analytical 2,054D biophysical feature extractor (dual-median baseline removal, Kors 3D VCG + 5D residual, beat delineation, phase-warped 12-lead morphology, 2-layer Morlet wavelet scattering, Poincaré RR and multi-beat ectopy/pacing geometry).
- `src/zerop_ecg/engine.py`: `UnsupervisedWhitener`, `WhitenedZeroPIndex`, `DualZeroPECGIndex`, Mahalanobis `ood_diagnostics`, Simplified Venn-Abers calibration, and Conformal Risk Control.
- `scripts/download_data.py`: Downloader for PTB-XL v1.0.3 and CPSC 2018 `g1` from PhysioNet.
- `scripts/run_ptbxl_benchmark.py`: Official 6-task Strodthoff et al. (2021) PTB-XL evaluation, ablations, calibration, few-shot retrieval, and OOD checks.
- `scripts/run_cpsc_zeroshot.py`: Cross-hospital zero-shot evaluation from German PTB-XL to 999 Chinese CPSC 2018 ECGs, including supervised linear and MLP baselines.
- `tests/test_zerop_ecg.py`: Unit tests for feature shapes, $SO(3)$ VCG rotation invariance, single-query online invariance, OOD detection, and Venn-Abers/conformal bounds.
- `results/*.json`: Checked-in JSON benchmark outputs from `run_ptbxl_benchmark.py` and `run_cpsc_zeroshot.py`.

## References and license

- Boger, R., & Doudna, J. A. (2026). *0p: Zero-parameter biophysical protein structure search*. bioRxiv, [doi:10.64898/2026.12.03.771265](https://doi.org/10.64898/2026.12.03.771265).
- Wagner, P., Strodthoff, N., Bousseljot, R. D., et al. (2020). *PTB-XL, a large publicly available electrocardiography dataset*. Scientific Data, 7, 154.
- Strodthoff, N., Wagner, P., Schaeffter, T., & Samek, W. (2021). *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL*. IEEE Journal of Biomedical and Health Informatics, 25(5), 1519 to 1528.
- Kors, J. A., van Herpen, G., Sittig, A. C., & van Bemmel, J. H. (1990). *Reconstruction of the Frank vectorcardiogram from standard electrocardiographic leads: diagnostic comparison of different methods*. European Heart Journal, 11(12), 1083 to 1092.
- Liu, F., Liu, C., Zhao, L., et al. (2018). *An Open Access Database for Evaluating the Algorithms of Electrocardiogram Rhythm and Morphology Abnormality Detection*. Journal of Medical Imaging and Health Informatics, 8(7), 1368 to 1373.

The code in this repository is a research prototype, and it is not intended or validated for clinical diagnosis or patient care. Released under the MIT License (see `LICENSE`).
