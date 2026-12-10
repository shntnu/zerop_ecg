# 0p-ECG: fixed biophysical ECG features with whitened retrieval and linear probes

Explicit, physically grounded 12-lead electrocardiogram (ECG) features (~4 ms/ECG on CPU, zero neural training), paired with unlabeled corpus ZCA whitening and either non-parametric kernel retrieval or a regularized linear probe, reach `0.9298` macro AUROC across all 71 clinical statements on [PTB-XL](https://doi.org/10.1038/s41597-020-0495-6) (`0.9354` when combined with `Uni-G`). Under the exact same Fold-9 validation grid on Fold 10 (`N = 2,198` records, `1,904` patients), `0p-ECG` outperforms commercial `12SL` (`0.9033`), `Uni-G` (`0.9091`), open-source `ECGDeli` (`0.8929`), and a dimensionality-matched `2,037D` beat-retaining waveform baseline (`0.9074`), while landing in the same range as from-scratch 1D CNNs (`0.925`) and frozen self-supervised encoders (`0.927`).

Rather than chasing another fraction of a point on an in-distribution test fold, `zerop_ecg` treats PTB-XL (`21,799` German ECGs), [PTB-XL+](https://doi.org/10.1038/s41597-023-02153-8), and full [CPSC 2018](https://doi.org/10.1166/jmihi.2018.2442) (`6,877` Chinese ECGs across 11 hospitals) as diagnostic instruments to test which biophysical priors generalize across cohorts, why naive feature distances fail, and what physical inspectability and case-based retrieval provide during cross-hospital transfer. Inspired by Boger and Doudna's [`0p`](https://0psearch.com) protein structure search preprint ([doi:10.64898/2026.12.03.771265](https://doi.org/10.64898/2026.12.03.771265)), the pipeline keeps its data accounting explicit: feature extraction uses zero learned parameters, whitening estimates unlabeled corpus covariance on Folds 1 to 8, classification uses either gallery labels or L2 linear weights, and four scalar hyperparameters are selected on Fold 9. Reaching the `0.93` range on `all(71)` makes the testbed strong enough to trust what its ablations and transfer errors reveal about building generalizable, inspectable physiological models.

## Prior art and framing

Every core component in `0p-ECG` builds on established electrocardiography and signal-processing literature rather than introducing a new primitive. Comparing query 12-lead ECGs against a labeled reference library for clinical interpretation was developed by Gregg (2016, [doi:10.22489/cinc.2016.086-171](https://doi.org/10.22489/cinc.2016.086-171)) and Gregg, Smith, and Babaeizadeh (2019, [doi:10.1016/j.jelectrocard.2019.08.005](https://doi.org/10.1016/j.jelectrocard.2019.08.005)). Differential-geometric 3D heart-vector speed, curvature, and loop planarity on reconstructed vectorcardiograms were analyzed by Tereshchenko et al. (2015, [doi:10.1016/j.compbiomed.2015.03.001](https://doi.org/10.1016/j.compbiomed.2015.03.001)). Fixed wavelet scattering on 12-lead ECGs for arrhythmia classification was evaluated by Warrick, Lostanlen, et al. (2022, [doi:10.1088/1361-6579/ac77d1](https://doi.org/10.1088/1361-6579/ac77d1)).

Modern ECG benchmarks extend well beyond the 2021 supervised CNN baselines. Self-supervised pretraining on 12-lead ECGs (Mehari and Strodthoff, 2022, [doi:10.1016/j.compbiomed.2021.105114](https://doi.org/10.1016/j.compbiomed.2021.105114)) reaches approximately `0.927` macro AUROC on PTB-XL `all` under linear evaluation and up to `0.942` after fine-tuning. Standardized clinical feature tables on PTB-XL were released and benchmarked in PTB-XL+ (Strodthoff et al., 2023, [doi:10.1038/s41597-023-02153-8](https://doi.org/10.1038/s41597-023-02153-8)) for `Uni-G`, `12SL`, and `ECGDeli`. Evaluating `0p-ECG` directly against those commercial and open-source feature banks and against a beat-retaining waveform baseline under identical splits, scorers, and validation grids isolates which domain priors carry real transfer value and which do not.

## Data accounting and pipeline stages

Separating what data each stage touches makes the empirical boundary between fixed signal processing, unlabeled corpus statistics, and labeled scoring transparent. Surface ECG descriptors mix incompatible physical units (millivolts, milliseconds, dimensionless curvature, and spectral power) and lack a closed-form analytical null like protein backbone polymers in `0p`:

- Fixed analytical feature extraction (`src/zerop_ecg/features.py`, 2,054 dimensions): Uses zero corpus-fitted parameters and zero labels. The extractor encodes fixed domain constants and hand-engineered rules, including the Kors (1990) 3x8 VCG regression matrix, Butterworth passbands, dual-window `200 ms` and `600 ms` median baseline removal, analytical P/QRS/J/T delineation thresholds, a 2-layer Morlet wavelet scattering bank, and standard cardiology indices (such as Sokolow-Lyon and Cornell voltages).
- Unsupervised corpus whitening (`src/zerop_ecg/engine.py`, `UnsupervisedWhitener`): Fits Winsorized per-feature means and standard deviations, a shrinkage ZCA power-whitening matrix $(\Sigma_G + \lambda I)^{-1/2}$, and Cross-domain Similarity Local Scaling (CSLS) gallery hubness offsets strictly on unlabeled PTB-XL Folds 1 to 8 (`17,418` ECGs). Zero diagnostic labels and zero gradient steps are used in the whitening stage.
- Scorers and Fold-9 hyperparameter selection (`src/zerop_ecg/eval.py`): Every compared feature bank is evaluated under the exact same two scorers using a single shared automated Fold-9 (`2,183` ECGs) validation grid per task. Gradient-free retrieval (`UnsupervisedWhitener + CSLS + vMF LSE-LLR`) tunes `reg` in `(0.05, 0.10, 0.20, 0.50, 1.0)` and `temp` in `(0.04, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.30)` with fixed `clip = 6.0` and `csls_k = 20`. The supervised linear probe fits Winsorized Z-scored L2 `LogisticRegression` (standardization fit on Folds 1 to 8 only) and tunes `C` in `(1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)` on Fold 9.

The 2,054-dimensional `0p-ECG` representation partitions into four blocks:

- `intrinsic` (364D): Multi-scale (`8 ms` and `24 ms`) scale-normalized 3D Kors VCG speed, curvature, torsion, angular momentum, 5D non-dipolar residual magnitude, beat-to-beat VCG IQR dispersion, loop SVD planarity and elongation, spatial QRS-T angles, and delineated global intervals (`QRS`, `PR`, `QT`, `QTc`, `JT`, `Tpeak to Tend`).
- `torso` (1,384D): Splits cleanly into `torso_phase_warped` (848D: phase-warped 8-lead sub-beats in raw millivolts and QRS-RMS-normalized units plus oriented 3D VCG), `torso_spectral` (64D: shift-invariant 8-lead beat FFT bandpower), and `torso_clinical` (472D: 12-lead Q/R/S amplitudes, ventricular activation time, fragmented QRS notches, PQ-referenced ST levels at `J` to `J+80 ms`, T-wave polarity, `PTFV1`, coronary territory summaries, and hypertrophy formulas).
- `atrial` (251D): Beat-by-beat QRST template subtraction across `X, Y, Z, V1, II`, followed by 2-layer Morlet wavelet scattering, `3 to 11 Hz` atrial spectral concentration and entropy, and beat-to-beat P-wave coherence.
- `rhythm` (55D): Poincare RR interval statistics, lag 1 to 3 autocorrelations, multi-beat QRS correlation clustering with prematurity and compensatory-pause ratios, and `45 to 115 Hz` pre-QRS and pre-P pacemaker spike ratios.

## PTB-XL benchmark results

### 1. Head-to-head comparison against PTB-XL+ feature banks and beat-retaining waveforms

All feature banks were aligned strictly by `ecg_id` on the official patient-disjoint PTB-XL v1.0.3 split (Folds 1 to 8 gallery/train, Fold 9 validation, Fold 10 test, evaluated under the `task_len > 0` protocol of Strodthoff et al., 2021). Four `ecg_id` records are missing from `unig_features.csv` (all in Folds 6 to 8, none in Fold 9 or Fold 10), while `ecgdeli_features.csv` and `12sl_features.csv` cover all `21,799` records. Missing cells in PTB-XL+ tables were imputed using Folds 1 to 8 column medians only, dropping constant training columns and appending binary missingness indicators for columns with at least `0.2%` training-fold missingness (yielding `577D` for `ECGDeli`, `787D` for `Uni-G`, and `788D` for `12SL`).

A stronger beat-retaining waveform baseline (`waveform_rich`, `2,037D`, `extract_beat_retaining_waveform`) avoids the flaw of comparing against a median beat that discards ectopy and rhythm variability. The beat-retaining baseline combines the `1,200D` 12-lead median beat with `600D` beat-to-beat waveform IQR dispersion, `29D` tail dispersion and beat-to-median correlation quantiles, `192D` whole-strip 12-lead spectral power across 8 bands (`0.5 to 115 Hz`), and `16D` RR interval quantiles and variability metrics.

Table 1a reports Fold-10 macro AUROC under gradient-free whitened retrieval (`UnsupervisedWhitener + CSLS + vMF LSE-LLR`) on all `21,799` aligned records:

| Feature bank (retrieval scorer) | Dim | `super(5)` | `sub(23)` | `diag(44)` | `form(19)` | `rhy(12)` | `all(71)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Median beat | 1,200 | 0.8754 | 0.9003 | 0.8649 | 0.7904 | 0.8740 | 0.8579 |
| Beat-retaining waveform | 2,037 | 0.8944 | 0.9107 | 0.9057 | 0.8582 | 0.9506 | 0.9074 |
| PTB-XL+ `ECGDeli` | 577 | 0.8794 | 0.9085 | 0.9087 | 0.7964 | 0.9398 | 0.8929 |
| PTB-XL+ `Uni-G` | 787 | 0.9065 | 0.9265 | 0.9272 | 0.8269 | 0.9225 | 0.9091 |
| PTB-XL+ `12SL` | 788 | 0.9067 | 0.9258 | 0.9310 | 0.8370 | 0.8622 | 0.9033 |
| `0p-ECG` | 2,054 | 0.9187 | 0.9327 | 0.9298 | 0.8809 | 0.9504 | 0.9298 |
| `0p-ECG + Uni-G` | 2,841 | 0.9201 | 0.9354 | 0.9369 | 0.8850 | 0.9545 | 0.9354 |

Table 1b reports Fold-10 macro AUROC under the supervised L2 `LogisticRegression` probe on the exact same aligned records and Fold-9 tuning rule, followed by published reference numbers from Strodthoff et al. (2021, 2023) for external context (different models and training pipelines, not paired):

| Feature bank (L2 LogReg) / Published reference | Dim | `super(5)` | `sub(23)` | `diag(44)` | `form(19)` | `rhy(12)` | `all(71)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Median beat (L2 LogReg) | 1,200 | 0.8670 | 0.8752 | 0.8447 | 0.7829 | 0.7707 | 0.8200 |
| Beat-retaining waveform (L2 LogReg) | 2,037 | 0.8903 | 0.9103 | 0.8693 | 0.8390 | 0.8846 | 0.8723 |
| PTB-XL+ `ECGDeli` (L2 LogReg) | 577 | 0.8734 | 0.9086 | 0.8617 | 0.7922 | 0.9343 | 0.8746 |
| PTB-XL+ `Uni-G` (L2 LogReg) | 787 | 0.9126 | 0.9287 | 0.9285 | 0.8237 | 0.8976 | 0.9015 |
| PTB-XL+ `12SL` (L2 LogReg) | 788 | 0.9118 | 0.9305 | 0.9305 | 0.8205 | 0.8540 | 0.8894 |
| `0p-ECG` (L2 LogReg) | 2,054 | 0.9193 | 0.9337 | 0.9242 | 0.8626 | 0.9577 | 0.9216 |
| `0p-ECG + Uni-G` (L2 LogReg) | 2,841 | 0.9214 | 0.9381 | 0.9273 | 0.8692 | 0.9592 | 0.9267 |
| Published: `RF / ECGDeli(full)` (Strodthoff '23) | 531 | 0.899 | 0.883 | 0.891 | 0.776 | 0.964 | 0.864 |
| Published: `RF / Uni-G(full)` (Strodthoff '23) | 748 | 0.921 | 0.886 | 0.907 | 0.803 | 0.945 | 0.875 |
| Published: `RF / 12SL(full)` (Strodthoff '23) | 782 | 0.924 | 0.878 | 0.906 | 0.794 | 0.870 | 0.856 |
| Published: `Wavelet+NN` (Strodthoff '21) | raw | 0.874 | 0.859 | 0.855 | 0.757 | 0.890 | 0.849 |
| Published: `inception1d` (Strodthoff '21) | raw | 0.921 | 0.930 | 0.931 | 0.899 | 0.953 | 0.925 |
| Published: `xresnet1d101` (Strodthoff '21) | raw | 0.928 | 0.929 | 0.937 | 0.896 | 0.957 | 0.925 |

Complete-case evaluation (`21,795` records, dropping the 4 gallery ECGs absent from `Uni-G`) produces virtually identical metrics across all feature sets (for example on `all(71)`: `Uni-G` `0.9091` retrieval and `0.9016` LogReg; `ECGDeli` `0.8925` and `0.8738`; `12SL` `0.9034` and `0.8923`; `0p-ECG` `0.9298` and `0.9216`; `0p-ECG + Uni-G` `0.9354` and `0.9264`). Full complete-case numbers for all 6 tasks are recorded in `results/ptbxl_tier1_results.json`.

Three findings stand out from the matched comparison. First, retaining beat-to-beat dispersion, whole-strip spectrum, and RR quantiles raises the waveform baseline sharply from `0.8579` to `0.9074` on `all(71)` retrieval and matches `0p-ECG` on `rhy(12)` retrieval (`0.9506` vs `0.9504`), narrowing the margin between `0p-ECG` and a raw waveform baseline from `+7.2` points to `+2.2` points under retrieval (`+4.9` points under L2 LogReg). Second, `0p-ECG` outperforms `Uni-G`, `12SL`, and `ECGDeli` on `all(71)`, `super(5)`, `form(19)`, and `rhy(12)` under both scorers, whereas commercial `12SL` (`0.9310` retrieval, `0.9305` LogReg) and `Uni-G` (`0.9272`, `0.9285`) match or slightly exceed `0p-ECG` (`0.9298`, `0.9242`) on the 44 fine diagnostic morphology classes (`diag(44)`). Third, concatenating `0p-ECG + Uni-G` improves over both feature sets individually across all 6 tasks (`0.9354` on `all(71)` retrieval, `0.9369` on `diag(44)`), showing that clinical commercial measurements and `0p-ECG` descriptors carry complementary information.

### 2. Unconfounded metric ablation ladder

Fixing two confounds from commit `255d68a` (where `L0` still applied `csls_k = 20` gallery neighbor offsets and `L0`/`L1` used a separate morphology/rhythm split rather than the unified vector) isolates each whitening component on the unified 2,054D `0p-ECG` vector with `temp` (and `reg` at `L2`) chosen by the same Fold-9 grid at every step:

| Metric step (unified 2,054D `0p-ECG`) | Corpus stats | `super(5)` | `sub(23)` | `diag(44)` | `form(19)` | `rhy(12)` | `all(71)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0a`: Raw cosine + LSE-LLR (`csls_k = 0`) | None | 0.8207 | 0.8580 | 0.8548 | 0.7763 | 0.8679 | 0.8433 |
| `L0b`: + CSLS (`csls_k = 20`) | Hubness only | 0.8220 | 0.8589 | 0.8543 | 0.7798 | 0.8733 | 0.8455 |
| `L1`: + Winsorized diagonal Z-score | Unsup $O(D)$ | 0.9003 | 0.9116 | 0.9056 | 0.8389 | 0.9076 | 0.8978 |
| `L2`: + ZCA power-whitening | Unsup $O(D^2)$ | 0.9187 | 0.9327 | 0.9298 | 0.8809 | 0.9504 | 0.9298 |

Almost the entire metric gain comes from unlabeled corpus standardization (`+5.23` points on `all(71)` from `L0b` to `L1`) and shrinkage ZCA covariance whitening (`+3.20` points from `L1` to `L2`, including `+4.28` on `rhy(12)` and `+4.20` on `form(19)`). Adding CSLS alone before standardization adds only `+0.22` points on `all(71)`.

### 3. Single-block and leave-one-block-out feature ablations

Evaluating each feature block alone, splitting `torso` into its three sub-blocks, and dropping one block at a time from the full 2,054D vector directly tests which descriptors drive accuracy under both whitened retrieval and L2 `LogisticRegression`:

| Feature subset | Dim | Ret `super` | Ret `diag` | Ret `form` | Ret `rhy` | Ret `all` | LR `super` | LR `rhy` | LR `all` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full `0p-ECG` | 2,054 | 0.9187 | 0.9298 | 0.8809 | 0.9504 | 0.9298 | 0.9193 | 0.9577 | 0.9216 |
| Only `intrinsic` (3D VCG) | 364 | 0.8712 | 0.8625 | 0.8098 | 0.9109 | 0.8685 | 0.8654 | 0.9097 | 0.8420 |
| Only `torso` | 1,384 | 0.9164 | 0.9282 | 0.8363 | 0.8482 | 0.9021 | 0.9176 | 0.8446 | 0.8859 |
| Only `torso_clinical` | 472 | 0.9117 | 0.9229 | 0.8256 | 0.8523 | 0.8945 | 0.9153 | 0.8441 | 0.8813 |
| Only `torso_phase_warped` | 848 | 0.8960 | 0.8929 | 0.7968 | 0.8281 | 0.8698 | 0.8919 | 0.7735 | 0.8515 |
| Only `torso_spectral` | 64 | 0.8403 | 0.8147 | 0.7274 | 0.6913 | 0.7794 | 0.8125 | 0.7188 | 0.7571 |
| Only `atrial` | 251 | 0.8186 | 0.7729 | 0.7586 | 0.9270 | 0.8013 | 0.8045 | 0.9146 | 0.7900 |
| Only `rhythm` | 55 | 0.7522 | 0.7333 | 0.6949 | 0.9318 | 0.7613 | 0.7494 | 0.9322 | 0.7511 |
| `0p-ECG - intrinsic` | 1,690 | 0.9186 | 0.9331 | 0.8719 | 0.9496 | 0.9293 | 0.9186 | 0.9512 | 0.9156 |
| `0p-ECG - torso` | 670 | 0.8826 | 0.8628 | 0.8158 | 0.9493 | 0.8784 | 0.8777 | 0.9477 | 0.8656 |
| `0p-ECG - atrial` | 1,803 | 0.9178 | 0.9338 | 0.8831 | 0.9553 | 0.9329 | 0.9186 | 0.9521 | 0.9202 |
| `0p-ECG - rhythm` | 1,999 | 0.9184 | 0.9298 | 0.8749 | 0.9249 | 0.9250 | 0.9193 | 0.9356 | 0.9150 |

The leave-one-block-out ablations revise the role of 3D VCG geometry in `0p-ECG`. Dropping `torso` causes the largest collapse (`-0.0514` on `all(71)` retrieval and `-0.0560` on LogReg), and inside `torso` the 472D 12-lead clinical measurement bank (`0.8945` retrieval, `0.8813` LogReg) outperforms both the 848D phase-warped leads (`0.8698`, `0.8515`) and the 364D 3D VCG `intrinsic` block (`0.8685`, `0.8420`). Dropping `rhythm` hurts `rhy(12)` by `-0.0255` under retrieval and `-0.0221` under LogReg. By contrast, dropping `intrinsic` leaves whitened retrieval essentially unchanged (`0.9298` vs `0.9293` on `all(71)`, `0.9187` vs `0.9186` on `super(5)`, and slightly better without `intrinsic` on `diag(44)` at `0.9331` vs `0.9298`), while adding a modest `+0.0060` lift on `all(71)` under L2 LogReg. Dropping `atrial` on PTB-XL actually improves whitened retrieval slightly (`0.9329` vs `0.9298` on `all(71)` and `0.9553` vs `0.9504` on `rhy(12)`), indicating that isotropic ZCA retrieval pays a dilution penalty for 230 noisy wavelet scattering coordinates on in-distribution PTB-XL.

### 4. Paired patient-clustered bootstrap uncertainty (PTB-XL Fold 10)

Paired bootstrap confidence intervals (`1,000` resamples clustered by `patient_id` across `1,904` Fold-10 patients) test whether each head-to-head difference exceeds patient sampling noise:

| Comparison (A minus B) | Scorer | `super(5)` delta [95% CI] | `diag(44)` delta [95% CI] | `rhy(12)` delta [95% CI] | `all(71)` delta [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0p-ECG` vs Beat-retaining waveform | Ret | +0.0243 [+0.0199, +0.0291] | +0.0241 [+0.0074, +0.0399] | -0.0002 [-0.0176, +0.0166] | +0.0223 [+0.0107, +0.0334] |
| `0p-ECG` vs Beat-retaining waveform | LR | +0.0289 [+0.0238, +0.0344] | +0.0550 [+0.0287, +0.0662] | +0.0731 [+0.0155, +0.1357] | +0.0493 [+0.0312, +0.0592] |
| `0p-ECG` vs `Uni-G` | Ret | +0.0122 [+0.0078, +0.0171] | +0.0025 [-0.0118, +0.0143] | +0.0278 [+0.0047, +0.0487] | +0.0207 [+0.0086, +0.0291] |
| `0p-ECG` vs `Uni-G` | LR | +0.0067 [+0.0019, +0.0111] | -0.0043 [-0.0184, +0.0125] | +0.0602 [+0.0179, +0.0967] | +0.0201 [+0.0065, +0.0331] |
| `0p-ECG` vs `ECGDeli` | Ret | +0.0393 [+0.0336, +0.0454] | +0.0211 [+0.0095, +0.0345] | +0.0105 [-0.0069, +0.0276] | +0.0369 [+0.0263, +0.0469] |
| `0p-ECG` vs `12SL` | Ret | +0.0120 [+0.0071, +0.0168] | -0.0013 [-0.0150, +0.0122] | +0.0882 [+0.0469, +0.1220] | +0.0264 [+0.0137, +0.0377] |
| `0p-ECG + Uni-G` vs `0p-ECG` | Ret | +0.0014 [-0.0004, +0.0032] | +0.0072 [-0.0000, +0.0177] | +0.0042 [+0.0001, +0.0104] | +0.0056 [+0.0010, +0.0123] |
| `0p-ECG` vs `0p-ECG - intrinsic` | Ret | +0.0001 [-0.0010, +0.0013] | -0.0034 [-0.0121, +0.0035] | +0.0007 [-0.0030, +0.0061] | +0.0005 [-0.0062, +0.0049] |
| `0p-ECG` vs `0p-ECG - intrinsic` | LR | +0.0006 [-0.0007, +0.0021] | +0.0031 [-0.0012, +0.0069] | +0.0065 [-0.0052, +0.0241] | +0.0060 [+0.0004, +0.0107] |
| `0p-ECG` vs `0p-ECG - torso` | Ret | +0.0361 [+0.0312, +0.0416] | +0.0669 [+0.0507, +0.0811] | +0.0010 [-0.0058, +0.0088] | +0.0514 [+0.0408, +0.0604] |
| `0p-ECG` vs `0p-ECG - rhythm` | Ret | +0.0003 [-0.0003, +0.0010] | -0.0000 [-0.0015, +0.0015] | +0.0255 [+0.0086, +0.0426] | +0.0048 [+0.0017, +0.0081] |
| `0p-ECG` Retrieval vs L2 LogReg | Ret-LR | -0.0005 [-0.0034, +0.0024] | +0.0055 [-0.0110, +0.0177] | -0.0074 [-0.0209, +0.0038] | +0.0082 [-0.0036, +0.0172] |
| `Uni-G` Retrieval vs L2 LogReg | Ret-LR | -0.0061 [-0.0092, -0.0030] | -0.0013 [-0.0068, +0.0076] | +0.0250 [-0.0225, +0.0734] | +0.0076 [-0.0018, +0.0171] |

On PTB-XL Fold 10, `0p-ECG` retrieval vs L2 `LogisticRegression` shows a positive point difference on `all(71)` (`+0.0082`), though its 95% confidence interval crosses zero (`[-0.0036, +0.0172]`), while retrieval significantly beats LogReg on `form(19)` (`+0.0182 [+0.0020, +0.0376]`), `ECGDeli` (`+0.0184 [+0.0022, +0.0268]`), `12SL` (`+0.0140 [+0.0047, +0.0198]`), and `Beat-retaining waveform` (`+0.0352 [+0.0152, +0.0469]`). On `super(5)`, L2 LogReg significantly outperforms retrieval on `Uni-G` (`-0.0061 [-0.0092, -0.0030]`) and `12SL` (`-0.0051 [-0.0080, -0.0019]`) and ties retrieval on `0p-ECG` (`-0.0005`).

## Full CPSC 2018 cross-hospital zero-shot validation (6,877 records)

Expanding external validation from the single `g1` shard (`999` records) to all seven CPSC 2018 shards (`g1` through `g7`, `6,877` ECGs across 11 Chinese hospitals) tests zero-shot cross-hospital transfer from German PTB-XL Folds 1 to 8 (`17,418` ECGs). Zero Chinese CPSC 2018 recordings are touched during whitening, standardization, or hyperparameter selection; all `reg`, `temp`, and `C` grids are selected strictly on German PTB-XL Fold 9. Featurizing all `6,877` CPSC 2018 ECGs takes `30.4 s` across 10 CPU cores (`4.4 ms/ECG`).

Table 2a reports per-class and macro-averaged AUROC and AUPRC across all 9 CPSC 2018 classes:

| CPSC 2018 class | Test n | MedBeat Ret | BeatRet Ret | `0p` Ret | `0p -int` Ret | BeatRet LR | `0p` LR | `0p -int` LR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NORM` (Sinus Normal) | 918 | 0.880/0.499 | 0.904/0.595 | 0.918/0.657 | 0.916/0.649 | 0.899/0.515 | 0.908/0.593 | 0.908/0.587 |
| `AFIB` (Atrial Fib) | 1,221 | 0.959/0.871 | 0.981/0.931 | 0.987/0.953 | 0.987/0.957 | 0.973/0.877 | 0.984/0.947 | 0.985/0.950 |
| `CLBBB` (Left BBB) | 236 | 0.966/0.869 | 0.965/0.863 | 0.981/0.869 | 0.982/0.885 | 0.955/0.832 | 0.958/0.817 | 0.958/0.820 |
| `RBBB` (Comp/Incomp) | 1,857 | 0.970/0.934 | 0.979/0.950 | 0.987/0.961 | 0.986/0.958 | 0.972/0.930 | 0.982/0.951 | 0.983/0.952 |
| `1AVB` (1st-deg AVB) | 722 | 0.916/0.746 | 0.897/0.684 | 0.933/0.691 | 0.929/0.726 | 0.906/0.570 | 0.948/0.714 | 0.943/0.706 |
| `STD` (ST Depression) | 869 | 0.654/0.167 | 0.646/0.182 | 0.654/0.180 | 0.647/0.177 | 0.692/0.186 | 0.746/0.225 | 0.737/0.214 |
| `STE` (ST Elevation) | 220 | 0.521/0.054 | 0.531/0.057 | 0.523/0.053 | 0.534/0.055 | 0.670/0.102 | 0.639/0.109 | 0.651/0.099 |
| `PAC` (Prem Atrial) | 616 | 0.587/0.118 | 0.868/0.455 | 0.901/0.620 | 0.898/0.633 | 0.827/0.329 | 0.887/0.492 | 0.890/0.506 |
| `PVC` (Prem Ventric) | 700 | 0.566/0.138 | 0.922/0.709 | 0.931/0.779 | 0.931/0.771 | 0.921/0.676 | 0.932/0.734 | 0.933/0.737 |
| Macro Mean (all 9) | 6,877 | 0.780/0.488 | 0.855/0.603 | 0.868/0.640 | 0.868/0.646 | 0.868/0.557 | 0.887/0.620 | 0.887/0.619 |

Cells show `AUROC/AUPRC`. Table 2b summarizes full-cohort (`N = 6,877`) leave-one-block-out ablations and paired record-level bootstrap differences (`1,000` resamples):

| CPSC 2018 comparison (A minus B) | Retrieval macro AUROC (AUPRC) | Retrieval delta AUROC [95% CI] | LogReg macro AUROC (AUPRC) | LogReg delta AUROC [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| `0p-ECG` vs Beat-retaining waveform | 0.8684 (0.6402) vs 0.8549 (0.6030) | +0.0135 [+0.0082, +0.0186] | 0.8872 (0.6202) vs 0.8683 (0.5574) | +0.0189 [+0.0130, +0.0241] |
| `0p-ECG` vs Median beat | 0.8684 (0.6402) vs 0.7800 (0.4884) | +0.0884 [+0.0822, +0.0949] | 0.8872 (0.6202) vs 0.7810 (0.4423) | +0.1061 [+0.0986, +0.1127] |
| `0p-ECG` vs `0p-ECG - intrinsic` | 0.8684 (0.6402) vs 0.8678 (0.6457) | +0.0006 [-0.0018, +0.0030] | 0.8872 (0.6202) vs 0.8875 (0.6191) | -0.0003 [-0.0031, +0.0023] |
| `0p-ECG` vs `0p-ECG - torso` | 0.8684 (0.6402) vs 0.8688 (0.6254) | -0.0004 [-0.0046, +0.0037] | 0.8872 (0.6202) vs 0.8925 (0.6025) | -0.0053 [-0.0100, -0.0007] |
| `0p-ECG` vs `0p-ECG - atrial` | 0.8684 (0.6402) vs 0.8647 (0.6380) | +0.0037 [+0.0014, +0.0057] | 0.8872 (0.6202) vs 0.8724 (0.5954) | +0.0148 [+0.0110, +0.0182] |
| `0p-ECG` vs `0p-ECG - rhythm` | 0.8684 (0.6402) vs 0.8572 (0.6039) | +0.0112 [+0.0092, +0.0134] | 0.8872 (0.6202) vs 0.8735 (0.5867) | +0.0137 [+0.0107, +0.0168] |
| `0p-ECG` Retrieval vs LogReg | 0.8684 (0.6402) vs 0.8872 (0.6202) | -0.0187 [-0.0237, -0.0136] | | |

External validation across all `6,877` CPSC 2018 records reveals four clear patterns. First, source-trained L2 `LogisticRegression` beats whitened retrieval significantly on macro AUROC (`0.8872` vs `0.8684`, `delta = -0.0187 [-0.0237, -0.0136]` for retrieval minus LogReg) because linear weights isolate single-coordinate ST and PR shifts on `STD` (`0.746` vs `0.654`), `STE` (`0.639` vs `0.523`), and `1AVB` (`0.948` vs `0.933`). Second, whitened retrieval retains higher macro AUPRC (`0.6402` vs `0.6202`) and wins AUPRC on 6 of 9 classes (`NORM`, `AFIB`, `CLBBB`, `RBBB`, `PAC`, and `PVC`), including a `+0.128` AUPRC margin on `PAC` (`0.620` vs `0.492`). Third, `0p-ECG` beats the beat-retaining waveform baseline significantly under both retrieval (`+0.0135` AUROC, `+0.0372` AUPRC) and LogReg (`+0.0189` AUROC, `+0.0628` AUPRC). Fourth, out-of-hospital leave-one-block-out ablations confirm zero marginal lift from `intrinsic` (`+0.0006` retrieval, `-0.0003` LogReg), solid transfer lift from `rhythm` (`+0.0112` retrieval, `+0.0137` LogReg), and a positive out-of-hospital reversal for `atrial` (`+0.0037` retrieval, `+0.0148` LogReg). Dropping `torso` raises macro AUROC on `STE` (which has only 22 positive gallery records in German PTB-XL, causing the 1,384D oriented `torso` block to overfit `STE` at `0.639` vs `0.758` LogReg), while keeping `torso` improves AUROC and AUPRC on `NORM`, `CLBBB`, `RBBB`, `1AVB`, and `STD` (overall macro AUPRC `+0.015` retrieval, `+0.018` LogReg).

## Inspectability, calibration, few-shot onboarding, and OOD gating

An auditable biophysical representation paired with a whitened retrieval index provides four operational properties that an opaque sequence logit lacks:

- Case-based verification with calibrated uncertainty intervals: Every query prediction links back to concrete nearest-neighbor gallery ECGs (`WhitenedZeroPIndex.top_k_neighbors`) alongside Fold-9 Simplified Venn-Abers probability intervals `[p_lo, p_hi]` and finite-sample conformal recall thresholds.
- Pre-projection out-of-distribution gating: Evaluating the whitened Mahalanobis radius (`WhitenedZeroPIndex.ood_diagnostics`) before L2 projection onto the unit sphere catches flatlines, mains hum, white noise, and rail saturation that evade cosine or CSLS similarity.
- Zero-retraining few-shot phenotype onboarding: Keeping the unlabeled gallery whitener fixed lets operators score a new diagnostic category from `10` to `25` labeled reference ECGs without retraining model weights.
- Named physical coordinates in standard clinical units (`ms`, `mV`, `Hz`): While `0p-ECG` combines `527` named clinical and rhythm measurements (`torso_clinical` `472D` + `rhythm` `55D`) with phase-warped waveforms (`848D`), 3D VCG geometry (`364D`), and atrial wavelet scattering (`251D`), the single-block ablations above confirm that the named clinical and rhythm blocks carry the bulk of the predictive signal.

Calibrating unified 2,054D `0p-ECG` log-likelihood ratios on Fold 9 produces well-calibrated probabilities and practical sensitivity thresholds on Fold 10 without retraining:

| Class | Fold 10 AUROC | ECE (10-bin) | Mean Venn-Abers width | Target >=90% recall -> empirical recall (FPR) |
| :--- | :---: | :---: | :---: | :---: |
| `NORM` | 0.9317 | 0.0226 | 0.0139 | 90.7% (19.5% FPR) |
| `MI` | 0.9001 | 0.0169 | 0.0134 | 88.4% (25.2% FPR) |
| `STTC` | 0.9221 | 0.0164 | 0.0152 | 89.3% (19.2% FPR) |
| `CD` | 0.9127 | 0.0169 | 0.0134 | 87.1% (23.2% FPR) |
| `HYP` | 0.8912 | 0.0111 | 0.0124 | 89.3% (31.7% FPR) |
| `AFIB` | 0.9842 | 0.0065 | 0.0094 | 91.5% (1.3% FPR) |

Holding the unlabeled whitener fixed and revealing only 10 or 25 positive gallery labels against 500 random negatives (averaged over 5 seeds) recovers `0.9748` (10-shot) and `0.9944` (25-shot) AUROC on `CLBBB`, `0.9786` and `0.9917` on `CRBBB`, `0.8987` and `0.9074` on `WPW`, `0.9111` and `0.9126` on `AFLT`, `0.8222` and `0.9163` on `LAFB`, and `0.8250` and `0.8973` on `1AVB`.

Evaluating pre-projection whitened Mahalanobis radius (`WhitenedZeroPIndex.ood_diagnostics()`) avoids an out-of-distribution pitfall of CSLS on the unit sphere. Projecting onto $S^{d-1}$ discards radial norm, and subtracting half of the query's top-20 mean similarity inflates `max_CSLS` for corrupted waveforms that have low similarity everywhere (`near_flatline_1uv` lands at the `72.4th` percentile of real Fold-10 ECGs under `max_CSLS`, and `square_wave_saturation` lands at the `82.9th` percentile). Under pre-projection Mahalanobis radius (real Fold-10 median `15.00`, 95th percentile `26.11`, 99th percentile `33.72`), every tested corruption sits in the extreme tail: `near_flatline_1uv` scores `38.39` (`99.6th` percentile), `powerline_60hz_drift` scores `45.42` (`100.0th`), `gaussian_noise_0p5mv` scores `69.19` (`100.0th`), `powerline_50hz` scores `71.71` (`100.0th`), and `square_wave_saturation` scores `88.91` (`100.0th`).

## Durable lessons and remaining boundaries

1. Symmetry analogies only generalize when the anatomy shares the symmetry. Borrowing $SO(3)$ rotation-invariant 3D curve geometry from `0p` (`intrinsic` VCG loop speed, curvature, and torsion) appeared mathematically natural, yet leave-one-block-out ablations across PTB-XL (`+0.0005` retrieval) and `6,877` Chinese ECGs (`+0.0006` retrieval, `-0.0003` LogReg) falsified its marginal value once oriented leads are present. Proteins tumble freely in solution, whereas hearts sit at a fixed chest orientation where anatomical wall direction (`torso`) is the diagnosis.
2. Without a closed-form physical null, explicit features fail silently until whitened. Unlike protein backbones in `0p` (which admit an analytical Gaussian-polymer random-walk null), physiological feature banks mix incompatible units across strongly correlated leads. Unlabeled corpus standardization and ZCA whitening account for `+8.4` AUROC points (`0.8455` at `L0b` to `0.9298` at `L2` on `all(71)`) on the exact same features, showing why representation quality and metric anisotropy must be separated before discarding interpretable domain features.
3. Inspectable coordinates let engineers separate signal bugs, metric blind spots, and label ontology drift during external transfer. Moving from German PTB-XL to Chinese CPSC 2018 exposed three distinct failure mechanisms that a single black-box score conflates: a fixable preprocessing bug (short TP baseline windows clipping prolonged PR intervals in `1AVB`), a hyperspherical CSLS blind spot (`near_flatline_1uv` landing at the `72.4th` percentile of real ECGs under `max_CSLS` until gated by pre-projection Mahalanobis radius at the `99.6th` percentile), and a `15` to `25` point clinical ontology mismatch on `STD` and `STE`. Across all `6,877` CPSC 2018 records, the single physical `-min(st_j60)` coordinate separates primary `STD` (`-0.043 mV` median) from `NORM` (`-0.008 mV`) at `0.902` AUROC, because CPSC leaves comparable or deeper secondary ST depression in `RBBB` (`-0.042 mV`), `AFIB` (`-0.053 mV`), and `CLBBB` (`-0.100 mV`) unlabeled while German PTB-XL co-labels secondary `STD_` and annotates only `22` gallery `STE_` cases.
4. Similarity retrieval and sparse linear weights generalize to complementary regimes, while learned encoders remain necessary for latent non-textbook biomarkers. Density-ratio retrieval handles the long rare-label tail, 10-shot onboarding (`0.975+` on `CLBBB`/`CRBBB`, `0.899` on `WPW`), and external precision-recall (`0.6402` vs `0.6202` CPSC macro AUPRC), whereas regularized linear weights generalize better across hospitals on macro AUROC (`0.8872` vs `0.8684` on CPSC 2018) whenever a diagnosis hinges on isolating one coordinate (`PR` or `ST` shift) from `2,000` background features. End-to-end fine-tuned self-supervised CNNs (`~0.942` on PTB-XL `all`, Mehari and Strodthoff, 2022) still hold a `1` to `2` point edge concentrated in heterogeneous borderline morphology (`form(19)`, `IVCD`, `NST_`) and remain essential for sub-visual tasks (such as predicting reduced left ventricular ejection fraction or future atrial fibrillation from a normal sinus tracing) where no analytical clinical formula exists.

## Reproducing the results

Install the package in a Python 3.11+ virtual environment (CPU only) and run the unit test suite:

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

Download the open-access PhysioNet datasets (`PTB-XL 1.0.3`, `PTB-XL+ 1.0.1` feature tables, and `CPSC 2018` shards `g1` through `g7`) into `data/`, then run both benchmark scripts:

```bash
.venv/bin/python scripts/download_data.py --dataset all
.venv/bin/python scripts/run_ptbxl_benchmark.py
.venv/bin/python scripts/run_cpsc_zeroshot.py
```

The scripts cache extracted feature arrays in `results/*.npz` (gitignored), write per-record prediction archives (`ecg_id`, `patient_id`, `y_true`, and `y_score` per method and task) to `results/predictions/` (gitignored), and write tracked structured summaries and SHA-256 verification checksums to `results/ptbxl_tier1_results.json`, `results/cpsc2018_zeroshot_results.json`, and `results/predictions_manifest.json`.

## Repository layout

- `src/zerop_ecg/io.py`: WFDB `.hea` and `.dat`/`.mat` 12-lead reader with canonical lead ordering and polyphase resampling.
- `src/zerop_ecg/features.py`: Fixed 2,054D biophysical feature extractor (`extract_0p_ecg`), 2,037D beat-retaining waveform baseline (`extract_beat_retaining_waveform`), and `TORSO_SUBBLOCK_SLICES`.
- `src/zerop_ecg/engine.py`: `UnsupervisedWhitener`, `WhitenedZeroPIndex` (including strict zero-corpus-statistics `standardize=False, csls_k=0`), `DualZeroPECGIndex`, Mahalanobis `ood_diagnostics`, Simplified Venn-Abers calibration, and Conformal Risk Control.
- `src/zerop_ecg/eval.py`: Fold-1-to-8 imputation (`fit_fold_imputation`), shared Fold-9 grid tuning for retrieval and L2 `LogisticRegression`, paired cluster-level bootstrap (`paired_cluster_bootstrap_auroc`), and prediction manifest export.
- `scripts/download_data.py`: Downloader for PTB-XL v1.0.3, PTB-XL+ v1.0.1 feature CSVs, and all 7 CPSC 2018 shards (`g1` to `g7`, 6,877 records).
- `scripts/run_ptbxl_benchmark.py`: Aligned PTB-XL vs PTB-XL+ (`Uni-G`, `ECGDeli`, `12SL`) and beat-retaining waveform comparison, unconfounded metric ladder, single-block and leave-one-block-out ablations, paired patient-clustered bootstraps, calibration, few-shot retrieval, OOD checks, and Fold-10 prediction archive export.
- `scripts/run_cpsc_zeroshot.py`: Full 6,877-record CPSC 2018 cross-hospital zero-shot transfer evaluation across baselines and leave-one-block-out ablations under both retrieval and L2 `LogisticRegression`, with paired record-level bootstraps and prediction export.
- `tests/test_zerop_ecg.py`: Unit tests for feature shapes, torso sub-block partitioning, beat-retaining waveform equivalence, $SO(3)$ VCG rotation invariance, strict `L0` zero-corpus-statistics invariance, single-query online invariance, Fold-1-to-8 imputation, paired cluster bootstrap, OOD detection, and Venn-Abers/conformal bounds.
- `results/*.json`: Checked-in JSON benchmark summaries and per-record prediction SHA-256 manifest.

## References and license

- Boger, R., & Doudna, J. A. (2026). *0p: Zero-parameter biophysical protein structure search*. bioRxiv, [doi:10.64898/2026.12.03.771265](https://doi.org/10.64898/2026.12.03.771265).
- Gregg, R. E. (2016). *Finding similar ECGs in a large 12-lead ECG database*. Computing in Cardiology, 43, [doi:10.22489/cinc.2016.086-171](https://doi.org/10.22489/cinc.2016.086-171).
- Gregg, R. E., Smith, S. W., & Babaeizadeh, S. (2019). *12-Lead ECG interpretation by database comparison*. Journal of Electrocardiology, 57, S29 to S34, [doi:10.1016/j.jelectrocard.2019.08.005](https://doi.org/10.1016/j.jelectrocard.2019.08.005).
- Kors, J. A., van Herpen, G., Sittig, A. C., & van Bemmel, J. H. (1990). *Reconstruction of the Frank vectorcardiogram from standard electrocardiographic leads: diagnostic comparison of different methods*. European Heart Journal, 11(12), 1083 to 1092.
- Liu, F., Liu, C., Zhao, L., et al. (2018). *An Open Access Database for Evaluating the Algorithms of Electrocardiogram Rhythm and Morphology Abnormality Detection*. Journal of Medical Imaging and Health Informatics, 8(7), 1368 to 1373, [doi:10.1166/jmihi.2018.2442](https://doi.org/10.1166/jmihi.2018.2442).
- Mehari, T., & Strodthoff, N. (2022). *Self-supervised representation learning from 12-lead ECG data*. Computers in Biology and Medicine, 141, 105114, [doi:10.1016/j.compbiomed.2021.105114](https://doi.org/10.1016/j.compbiomed.2021.105114).
- Strodthoff, N., Wagner, P., Schaeffter, T., & Samek, W. (2021). *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL*. IEEE Journal of Biomedical and Health Informatics, 25(5), 1519 to 1528, [doi:10.1109/jbhi.2020.3022989](https://doi.org/10.1109/jbhi.2020.3022989).
- Strodthoff, N., Mehari, T., Nagel, C., Aston, P. J., Sundar, A., Graff, C., Kanters, J. K., Haverkamp, W., Dossel, O., Baer, A., Loewe, A., & Schaeffter, T. (2023). *PTB-XL+, a comprehensive electrocardiographic feature dataset*. Scientific Data, 10, 279, [doi:10.1038/s41597-023-02153-8](https://doi.org/10.1038/s41597-023-02153-8).
- Tereshchenko, L. G., Waks, J. W., Kabir, M., Ghafoori, E., Shvilkin, A., & Josephson, M. E. (2015). *Analysis of speed, curvature, planarity and frequency characteristics of heart vector movement to evaluate the electrophysiological substrate associated with ventricular tachycardia*. Computers in Biology and Medicine, 65, 150 to 160, [doi:10.1016/j.compbiomed.2015.03.001](https://doi.org/10.1016/j.compbiomed.2015.03.001).
- Wagner, P., Strodthoff, N., Bousseljot, R. D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020). *PTB-XL, a large publicly available electrocardiography dataset*. Scientific Data, 7, 154, [doi:10.1038/s41597-020-0495-6](https://doi.org/10.1038/s41597-020-0495-6).
- Warrick, P. A., Lostanlen, V., Eickenberg, M., Anden, J., & Homsi, M. N. (2022). *Arrhythmia classification of 12-lead and reduced-lead electrocardiograms via recurrent networks, scattering, and phase harmonic correlation*. Physiological Measurement, 43(7), 074002, [doi:10.1088/1361-6579/ac77d1](https://doi.org/10.1088/1361-6579/ac77d1).

The code in this repository is a research prototype and is not intended or validated for clinical diagnosis or patient care. Released under the MIT License (see `LICENSE`).
