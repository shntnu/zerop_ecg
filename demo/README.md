# Three measurements per search: methods, controls, and reproduction

[Open the interactive demo](https://shntnu.github.io/zerop_ecg/) to replay nine PAC searches or [compare five findings](https://shntnu.github.io/zerop_ecg/#findings) across cohorts and metrics (`mAP` and `Precision@10`).
The [opening trace](beats.svg) shows the median (50th-percentile) PTB-XL PAC query.
Each cohort contributes PAC queries at the 10th, 50th, and 90th percentiles of early-beat average precision; switching search methods holds the query fixed.
Lead II excerpts are scaled separately in voltage, and the viewer aligns time in units of each recording's median beat interval.

## Cohorts and label definitions

Every query ranks the same 17,418 reference ECGs from [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) folds 1 to 8.
In-distribution queries come from PTB-XL fold 10 and share zero patients with the gallery.
External queries come from all 6,877 CPSC 2018 ECGs and all 10,247 Chapman-Shaoxing ECGs in the [PhysioNet 2021 Challenge training release](https://physionet.org/content/challenge-2021/1.0.3/).
Every recording is processed at full length, including segments beyond 15 seconds in longer CPSC strips.

Each task evaluates retrieval for one recording-level label, including every query with that label regardless of co-occurring diagnoses.
Across the five tasks, 7,210 distinct query ECGs include 788 recordings carrying more than one target label.
Labels define query membership and relevance for scoring; the ranker sees only the measurements, and the user's choice of finding selects which triple to query.

| Finding | PTB-XL code | Gallery matches (chance) | PTB-XL test | CPSC code (queries) | Chapman code (queries) |
| --- | --- | ---: | ---: | --- | --- |
| Premature atrial contraction (PAC) | `PAC` | 318 (0.018) | 40 | `284470004` (616) | `284470004` (258) |
| Premature ventricular contraction (PVC) | `PVC` | 915 (0.053) | 114 | `164884008` (700) | `17338001` (294) |
| Atrial fibrillation (AF) | `AFIB` | 1,211 (0.070) | 152 | `164889003` (1,221) | `164889003` (1,780) |
| Left bundle branch block (LBBB) | `CLBBB` | 428 (0.025) | 54 | `164909002` (236) | `164909002` (205) |
| Right bundle branch block (RBBB) | `CRBBB` | 432 (0.025) | 54 | `59118001` (1,857) | `59118001` (454) |

PTB-XL codes count whenever present, irrespective of statement likelihood.
Following the [Challenge mappings](https://github.com/physionetchallenges/evaluation-2021/blob/main/dx_mapping_scored.csv), external cohorts group complete and general bundle branch block codes by side and map ventricular premature beats to PVC; in PTB-XL we exclude incomplete block codes (`ILBBB`, `IRBBB`) as targets.
CPSC's [ventricular ectopics code](https://github.com/physionetchallenges/evaluation-2021/blob/main/dx_mapping_unscored.csv) (`164884008`) is a broader proxy for PVC and should be interpreted separately.

## Representations and controls

[src/zerop_ecg/measurements.py](../src/zerop_ecg/measurements.py) shares the repository's fixed 250 Hz preprocessing, Kors 3D heart-vector projection, and R-peak detector with the larger baseline.
The three domain-motivated triples and their raw concatenation use fixed leads, filters, units, and time windows with ordinary Euclidean distance—fitting zero model weights and zero gallery statistics:

- **Early beat (3D, PAC and PVC):** Select the interior R peak following the shortest incoming RR interval (breaking ties by taking the first occurrence, requiring a measured following interval). Record the incoming and outgoing intervals divided by the recording's median RR interval, plus the cosine similarity between this beat's 180 ms 3D heart-vector window (`-80` to `+100 ms` around the peak) and the recording's median beat. The **typical-beat** control changes only the selection rule, choosing the incoming interval closest to the median; the **timing** ablation drops shape and keeps only the two normalized intervals. The same triple captures both PAC and [PVC](https://www.msdmanuals.com/professional/cardiovascular-disorders/specific-cardiac-arrhythmias/ventricular-premature-beats-vpb).
- **Rhythm (3D, AF):** Compute the interquartile range of all detected RR intervals divided by the median interval, the root mean square of successive interval differences (RMSSD) divided by the median interval, and the fraction of successive changes exceeding `50 ms` in absolute value ([interval variation measures](https://pmc.ncbi.nlm.nih.gov/articles/PMC8094578/)). Controls test **median RR** alone and normalized interquartile range (**spread**) alone.
- **QRS (3D, LBBB and RBBB):** Because both [bundle branch blocks](https://www.msdmanuals.com/professional/cardiovascular-disorders/specific-cardiac-arrhythmias/bundle-branch-block-and-fascicular-block) widen the QRS complex while differing in terminal direction across chest leads, measure delineated median-beat QRS duration (in `100 ms` units) alongside baseline-subtracted mean voltage over the final `40 ms` before QRS offset in leads V1 and V6, each divided by that lead's maximum absolute QRS amplitude. The control tests **QRS width** alone.
- **All nine (raw, Z-scored, and whitened):** `All 9 (raw)` concatenates all three triples with unweighted Euclidean distance (no gallery statistics). To separate raw scale mismatch from dimensional dilution and bridge to the full benchmark, `All 9 (Z)` standardizes each coordinate using gallery means and standard deviations before Euclidean distance, while `All 9 (white)` applies the same gallery standardization, shrinkage ZCA whitening (`reg=1.0`), and unit-sphere cosine similarity (`UnsupervisedWhitener`) used by the larger controls.
- **Larger whitened controls (16 timing and 2,037 waveform):** `16 timing` uses the 16 RR-interval statistics from the waveform baseline; `2,037 features` uses the full beat-retaining waveform representation spanning median beat, beat dispersion, shape correlations, spectra, and RR timing. Both fit `UnsupervisedWhitener(reg=1.0)` on the unlabeled gallery and rank by cosine similarity.

## Full-ranking retrieval results (mAP)

Each cell reports mean average precision (mAP) over all positive queries in the row.
Compare methods within a row, because random-ranking performance equals gallery prevalence (**Chance**).
**Simple** uses the typical beat for PAC/PVC, median RR for AF, and QRS width alone for LBBB/RBBB.
Bold marks the three measurements chosen for the finding.

| Finding | Cohort | Chance | Simple | Early | Rhythm | QRS | All 9 (raw) | All 9 (Z) | All 9 (white) | 16 timing | 2,037 feat. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PAC | PTB-XL | 0.018 | 0.021 | **0.133** | 0.070 | 0.018 | 0.069 | 0.097 | 0.127 | 0.089 | 0.033 |
| PAC | CPSC | 0.018 | 0.021 | **0.128** | 0.057 | 0.018 | 0.065 | 0.098 | 0.126 | 0.083 | 0.029 |
| PAC | Chapman | 0.018 | 0.020 | **0.109** | 0.065 | 0.018 | 0.062 | 0.090 | 0.117 | 0.073 | 0.027 |
| PVC | PTB-XL | 0.053 | 0.054 | **0.388** | 0.200 | 0.054 | 0.302 | 0.319 | 0.500 | 0.309 | 0.154 |
| PVC | CPSC* | 0.053 | 0.057 | **0.356** | 0.157 | 0.050 | 0.251 | 0.269 | 0.436 | 0.263 | 0.143 |
| PVC | Chapman | 0.053 | 0.055 | **0.272** | 0.175 | 0.052 | 0.222 | 0.221 | 0.384 | 0.220 | 0.097 |
| AF | PTB-XL | 0.070 | 0.123 | 0.212 | **0.429** | 0.068 | 0.274 | 0.316 | 0.355 | 0.488 | 0.155 |
| AF | CPSC | 0.070 | 0.144 | 0.236 | **0.465** | 0.067 | 0.286 | 0.341 | 0.360 | 0.529 | 0.155 |
| AF | Chapman | 0.070 | 0.132 | 0.230 | **0.471** | 0.066 | 0.295 | 0.341 | 0.371 | 0.522 | 0.148 |
| LBBB | PTB-XL | 0.025 | 0.301 | 0.026 | 0.025 | **0.469** | 0.316 | 0.296 | 0.358 | 0.028 | 0.200 |
| LBBB | CPSC | 0.025 | 0.244 | 0.026 | 0.025 | **0.398** | 0.264 | 0.247 | 0.310 | 0.028 | 0.161 |
| LBBB | Chapman | 0.025 | 0.194 | 0.025 | 0.026 | **0.247** | 0.167 | 0.157 | 0.189 | 0.031 | 0.074 |
| RBBB | PTB-XL | 0.025 | 0.209 | 0.025 | 0.026 | **0.591** | 0.424 | 0.360 | 0.319 | 0.029 | 0.189 |
| RBBB | CPSC | 0.025 | 0.120 | 0.024 | 0.024 | **0.369** | 0.257 | 0.218 | 0.232 | 0.027 | 0.148 |
| RBBB | Chapman | 0.025 | 0.151 | 0.025 | 0.027 | **0.463** | 0.324 | 0.266 | 0.253 | 0.030 | 0.130 |

*CPSC uses the broader ventricular ectopics code as a proxy for PVC.*

Five patterns stand out across all 15 rows:

1. **Feature selection beats scale adjustment in Euclidean space:** The chosen triple beat both `All 9 (raw)` and `All 9 (Z)` in all 15 comparisons (Z-scored margins: `+0.019` to `+0.230` mAP, every 95% bootstrap CI above zero). Z-scoring lifts PAC and AF slightly while lowering LBBB and RBBB, confirming that dilution from irrelevant dimensions—not raw unit scale alone—drives the drop.
2. **ZCA whitening onto the unit sphere helps ectopy, not conduction blocks or AF:** `All 9 (white)` raises PVC mAP sharply above the 3-number early beat in every cohort (`0.500` vs. `0.388` in PTB-XL; `0.436` vs. `0.356` in CPSC; `0.384` vs. `0.272` in Chapman-Shaoxing) and edges PAC in Chapman-Shaoxing (`0.117` vs. `0.109`), because spherical projection emphasizes which coordinates depart from the population average. Yet the chosen three still beat `All 9 (white)` in all 9 AF, LBBB, and RBBB comparisons (`+0.057` to `+0.271` mAP), because co-occurring arrhythmias or premature beats still deflect a single 9D direction.
3. **Every component of each triple contributes:** Dropping beat shape from the early-beat triple lowered PAC mAP from `0.133` to `0.116` (PTB-XL), `0.128` to `0.112` (CPSC), and `0.109` to `0.100` (Chapman-Shaoxing), with larger drops on PVC (`0.388` to `0.320`, `0.356` to `0.294`, and `0.272` to `0.204`). Adding V1/V6 terminal polarity to QRS width raised PTB-XL LBBB mAP from `0.301` to `0.469` and RBBB mAP from `0.209` to `0.591`.
4. **More timing statistics help AF:** `16 timing` outperformed the 3-number rhythm triple on AF across all three cohorts by `0.051` to `0.064` mAP (all 95% CIs excluding zero).
5. **Global recall (mAP) diverges from immediate top-10 precision (Precision@10):** In a 17,418-ECG gallery, broader representations can retrieve 10 close multi-attribute twins even while scattering the rest of the positive class. On Precision@10, `All 9 (raw)` slightly beats the chosen three in every cohort for PAC (`0.190` vs. `0.180` PTB-XL; `0.210` vs. `0.203` CPSC; `0.176` vs. `0.162` Chapman), AF (`0.553` vs. `0.535`; `0.589` vs. `0.585`; `0.614` vs. `0.593`), and RBBB (`0.654` vs. `0.646`; `0.381` vs. `0.379`; `0.517` vs. `0.497`), and `2,037 features` beats 3D QRS on Precision@10 for LBBB and RBBB in PTB-XL (`0.709` vs. `0.644`; `0.687` vs. `0.646`) and CPSC (`0.570` vs. `0.542`; `0.424` vs. `0.379`). Only PVC sees the 3-number early beat outperform both `All 9 (raw)` and `2,037 features` on Precision@10 across all three cohorts.

## Limits, missingness, and uncertainty

Average precision scores the full 17,418-ECG ranking and groups tied scores; top-ten lists break ties by gallery order.
Labels apply to whole recordings, so a highlighted beat is not guaranteed to be the beat that prompted the diagnosis.
Even with the best three measurements, LBBB returned no matching label in the first ten for 1 of 54 PTB-XL queries, 53 of 236 CPSC queries, and 107 of 205 Chapman-Shaoxing queries, and PAC missed the first ten for 242 of 914 queries.
This study evaluates retrieval only, with no clinical validation and no learned-encoder baseline; for the companion 71-statement classification benchmark using 2,054 features, see [BENCHMARKS.md](../BENCHMARKS.md).

One gallery ECG and one CPSC PVC query lacked enough detected peaks for the early-beat, rhythm, and nine-number searches.
Missing gallery entries rank last; a missing query ties the entire gallery (receiving AP equal to gallery prevalence and counting as a top-ten miss).
The 2,037-feature waveform baseline retains its existing fallback for sparse peaks (a QRS estimate and zeros for unavailable RR statistics).

[results/early_beat.json](../results/early_beat.json) stores paired 95% bootstrap intervals for each chosen triple's mAP minus each comparator's mAP (`2,000` resamples per cohort, clustered by patient in PTB-XL and by recording elsewhere, holding the gallery fixed).
For PAC versus the typical beat, the paired intervals are `[0.091, 0.134]` in PTB-XL, `[0.101, 0.113]` in CPSC, and `[0.080, 0.097]` in Chapman-Shaoxing.
Because tasks and subsets were explored on these cohorts before finalizing the PAC anchor and four follow-up findings, the intervals reflect query sampling variability without adjustment for exploration, multiple comparisons, or gallery resampling.

## Reproduce from public waveforms

The checked-in [demo.html](../demo.html) works offline in any browser without installation.
To rebuild the aggregate JSON, SVG figure, and embedded demo examples from public PhysioNet waveforms, use Python 3.11+ and `uv` (or a standard virtual environment with `pip install -e ".[dev]"`):

```bash
uv run --no-project python scripts/download_data.py --dataset ptbxl
uv run --no-project python scripts/download_data.py --dataset cpsc
uv run --no-project python scripts/download_data.py --dataset chapman
uv run --no-project --with . python scripts/run_early_beat.py
uv run --no-project --with '.[dev]' python -m pytest
```

[scripts/run_early_beat.py](../scripts/run_early_beat.py) verifies cohort counts and patient separation, extracts measurements directly from all 24,628 waveforms, and regenerates [results/early_beat.json](../results/early_beat.json), [demo/beats.svg](beats.svg), and the embedded JSON inside [demo.html](../demo.html), leaving the original benchmark caches untouched.

## Publishing the viewer

[GitHub Pages](https://shntnu.github.io/zerop_ecg/) serves the standalone [demo.html](../demo.html) directly.
The [Pages workflow](../.github/workflows/pages.yml) copies only `demo.html` as `index.html` whenever a push to `main` modifies the viewer or workflow (and supports manual dispatch on `main`).
After rebuilding, verify `demo.html` locally and commit the updated HTML, figure, and JSON together.

## Credits

This experiment draws inspiration from [Ron Boger's introduction to 0p](https://x.com/ronboger/status/2130820305799274944) and the [0p implementation](https://github.com/ronboger/zerop), applying the principle of defining similarity from domain geometry before training.
The ECG detector, Kors heart-vector projection, and whitener build on signal-processing and electrophysiology literature cited in [BENCHMARKS.md](../BENCHMARKS.md).

Waveform excerpts and measurements are adapted from [Wagner et al., PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) and [Reyna et al., PhysioNet Challenge 2021](https://physionet.org/content/challenge-2021/1.0.3/), including [Liu et al., CPSC 2018](https://doi.org/10.1166/jmihi.2018.2442) and [Zheng et al., Chapman-Shaoxing](https://doi.org/10.1038/s41597-020-0386-x).
Display excerpts were resampled, centered, and cropped under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Code is [MIT licensed](../LICENSE).
