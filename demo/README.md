# Three measurements per search

[Open the demo](https://shntnu.github.io/zerop_ecg/) to replay nine PAC searches or [compare five findings](https://shntnu.github.io/zerop_ecg/#findings).
The highlighted [opening trace](beats.svg) is the middle PTB-XL example.
Each cohort contributes PAC queries near the 10th, 50th and 90th percentiles of average precision for the early-beat search.
Switching methods holds the query fixed.
The viewer scales lead II excerpts separately in voltage and uses each recording's median interval as the unit of time.

## What counts as a match?

We rank all 17,418 reference ECGs from [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) folds 1 to 8 for every query.
PTB-XL queries come from fold 10 and share no patients with the gallery.
External queries come from 6,877 CPSC 2018 and 10,247 Chapman-Shaoxing ECGs in the [PhysioNet 2021 Challenge training release](https://physionet.org/content/challenge-2021/1.0.3/).
We used the full length of every recording, including the portion beyond 15 seconds in longer CPSC strips.

We ran five searches for a shared recording-level label.
Each includes every query with that label, regardless of other labels.
The 7,210 distinct queries include 788 with multiple target labels, so the five tasks overlap.
The labels define the query sets and relevance for scoring.
A user chooses what to search for, and the ranker sees only the measurements.

| Finding | PTB-XL code | Gallery matches | Test queries | CPSC code (queries) | Chapman code (queries) |
| --- | --- | ---: | ---: | --- | --- |
| Premature atrial contraction (PAC) | PAC | 318 | 40 | 284470004 (616) | 284470004 (258) |
| Premature ventricular contraction (PVC) | PVC | 915 | 114 | 164884008 (700) | 17338001 (294) |
| Atrial fibrillation (AF) | AFIB | 1,211 | 152 | 164889003 (1,221) | 164889003 (1,780) |
| Left bundle branch block (LBBB) | CLBBB | 428 | 54 | 164909002 (236) | 164909002 (205) |
| Right bundle branch block (RBBB) | CRBBB | 432 | 54 | 59118001 (1,857) | 59118001 (454) |

PTB-XL codes count when present, irrespective of confidence.
The [Challenge mappings](https://github.com/physionetchallenges/evaluation-2021/blob/main/dx_mapping_scored.csv) group complete and general block codes by side and treat ventricular premature beats as PVC.
We exclude incomplete block codes as targets in PTB-XL.
CPSC's [ventricular ectopics](https://github.com/physionetchallenges/evaluation-2021/blob/main/dx_mapping_unscored.csv) label is a broader proxy for PVC.
Interpret its results separately.

## What does each search preserve?

The [measurement code](../src/zerop_ecg/measurements.py) shares the project's fixed 250 Hz preprocessing, published Kors heart-vector projection and R-peak detector.
We compare every triple against every finding using ordinary Euclidean distance.
The triples use fixed choices of leads, filters, units and time windows.
They require no model training or corpus statistics.

**Early beat** preserves an event that can be lost in a typical beat.
Choose the interior peak after the shortest interval, breaking ties by taking the first occurrence.
Divide the gaps before and after it by the median of all gaps.
For the third number, take the cosine similarity between this beat and the recording's median beat across all three heart-vector components, from 80 ms before the peak to 100 ms after it.
The typical-beat control changes only the selection rule, choosing the incoming interval closest to the median.
We also test the two intervals alone.
The same rule serves PAC and [PVC](https://www.msdmanuals.com/professional/cardiovascular-disorders/specific-cardiac-arrhythmias/ventricular-premature-beats-vpb).

**Rhythm** measures irregularity across the full sequence of intervals between successive R peaks.
Take the interquartile range of the intervals and the root mean square of successive interval changes, each divided by the median interval.
The third number is the fraction of changes exceeding 50 ms in absolute value.
We use [these measures of variation](https://pmc.ncbi.nlm.nih.gov/articles/PMC8094578/) on all detected intervals.
For AF, we compare against the median interval alone and the normalized interquartile range alone.

**QRS** preserves duration and direction in the median beat.
Both kinds of [bundle branch block](https://www.msdmanuals.com/professional/cardiovascular-disorders/specific-cardiac-arrhythmias/bundle-branch-block-and-fascicular-block) can widen the QRS complex, but the ending shape can differ between leads.
Measure QRS duration in units of 100 ms using the existing delineator.
For each of V1 and V6, subtract the pre-QRS baseline, average the signed voltage in the last 40 ms before QRS offset, and divide by that lead's largest absolute QRS voltage.
We compare against width alone.

**All nine** concatenates the three triples and uses the same unweighted Euclidean distance.
The larger controls use 16 RR timing statistics or 2,037 features spanning the median waveform, beat dispersion, shape correlations, spectra and timing.
Both fit standardization and shrinkage whitening (`reg=1`) on the unlabeled gallery, then use cosine similarity.

## How much does each choice matter?

The table reports mean average precision (mAP) over all positive queries in a row.
Compare within a row because gallery prevalence varies by finding.
The simple control uses the typical beat for PAC and PVC, the median interval for AF, and QRS duration for both blocks.
Bold marks the three measurements motivated by the finding.

| Finding | Queries from | Simple | Early beat | Rhythm | QRS | All nine | 16 timing | 2,037 features |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PAC | PTB-XL | 0.021 | **0.133** | 0.070 | 0.018 | 0.069 | 0.089 | 0.033 |
| PAC | CPSC | 0.021 | **0.128** | 0.057 | 0.018 | 0.065 | 0.083 | 0.029 |
| PAC | Chapman-Shaoxing | 0.020 | **0.109** | 0.065 | 0.018 | 0.062 | 0.073 | 0.027 |
| PVC | PTB-XL | 0.054 | **0.388** | 0.200 | 0.054 | 0.302 | 0.309 | 0.154 |
| PVC | CPSC | 0.057 | **0.356** | 0.157 | 0.050 | 0.251 | 0.263 | 0.143 |
| PVC | Chapman-Shaoxing | 0.055 | **0.272** | 0.175 | 0.052 | 0.222 | 0.220 | 0.097 |
| AF | PTB-XL | 0.123 | 0.212 | **0.429** | 0.068 | 0.274 | 0.488 | 0.155 |
| AF | CPSC | 0.144 | 0.236 | **0.465** | 0.067 | 0.286 | 0.529 | 0.155 |
| AF | Chapman-Shaoxing | 0.132 | 0.230 | **0.471** | 0.066 | 0.295 | 0.522 | 0.148 |
| LBBB | PTB-XL | 0.301 | 0.026 | 0.025 | **0.469** | 0.316 | 0.028 | 0.200 |
| LBBB | CPSC | 0.244 | 0.026 | 0.025 | **0.398** | 0.264 | 0.028 | 0.161 |
| LBBB | Chapman-Shaoxing | 0.194 | 0.025 | 0.026 | **0.247** | 0.167 | 0.031 | 0.074 |
| RBBB | PTB-XL | 0.209 | 0.025 | 0.026 | **0.591** | 0.424 | 0.029 | 0.189 |
| RBBB | CPSC | 0.120 | 0.024 | 0.024 | **0.369** | 0.257 | 0.027 | 0.148 |
| RBBB | Chapman-Shaoxing | 0.151 | 0.025 | 0.027 | **0.463** | 0.324 | 0.030 | 0.130 |

The chosen triple beat the unweighted combination of all nine in every row.
That comparison tests one way of combining measurements.
A weighted distance could behave differently.
The 16 timing features beat the rhythm triple for AF in all three cohorts, by 0.051 to 0.064 mAP.
For PAC, removing shape reduced mAP from 0.133 to 0.116 in PTB-XL, 0.128 to 0.112 in CPSC and 0.109 to 0.100 in Chapman-Shaoxing.
For PVC the reductions were larger, from 0.388 to 0.320, 0.356 to 0.294 and 0.272 to 0.204.

## Limits and uncertainty

Average precision uses the entire ranking and groups tied scores.
The top ten use gallery order to break ties.
A higher mAP can coexist with fewer matches in the first ten.
For PAC in PTB-XL, all nine numbers achieved precision at ten of 0.19 versus 0.18 with the early beat.
For LBBB, the QRS search returned no matching label in the first ten for 1 of 54 PTB-XL queries and 107 of 205 Chapman-Shaoxing queries.
Labels apply to entire recordings, so there is no guarantee that the highlighted beat prompted a label.
This experiment measures retrieval, with no clinical validation or comparison to a learned encoder.

One gallery ECG and one CPSC PVC query lacked enough detected peaks for the small timing and early-beat searches.
Missing gallery measurements rank last.
A missing query ties the gallery, receives AP equal to gallery prevalence and counts as a top-ten miss.
The waveform extractor retains its existing fallback for sparse peaks, including a QRS estimate and zeros for unavailable RR statistics.

The [results](../results/early_beat.json) include paired 95% bootstrap intervals for each chosen triple's mAP minus each comparator's mAP.
For PAC versus the typical beat these were 0.091 to 0.134 in PTB-XL, 0.101 to 0.113 in CPSC and 0.080 to 0.097 in Chapman-Shaoxing.
We used 2,000 resamples per cohort, clustering by patient for PTB-XL and by recording elsewhere, with the gallery fixed.
We explored tasks and subsets on these data before choosing the PAC example.
The other hypotheses extend that demonstration.
The intervals describe query sampling variability without accounting for this exploration, multiple comparisons or a different gallery.

## Reproduce from public waveforms

The checked-in HTML works offline without installing anything.
To rebuild from the repository root, use Python 3.11 or newer, uv and GNU Wget.
The first two downloads use the existing downloader.
The last one keeps the original Chapman-Shaoxing shard directories under `data/chapman_shaoxing/`.

```bash
uv run --no-project python scripts/download_data.py --dataset ptbxl
uv run --no-project python scripts/download_data.py --dataset cpsc
wget -r -np -nc -nH --cut-dirs=4 -P data -A '*.hea,*.mat,RECORDS' https://physionet.org/files/challenge-2021/1.0.3/training/chapman_shaoxing/
uv run --no-project --with . python scripts/run_early_beat.py
uv run --no-project --with '.[dev]' python -m pytest
```

The [script](../scripts/run_early_beat.py) verifies counts and patient separation, extracts the full gallery and all positive queries directly from waveforms, and regenerates the embedded examples, figure and aggregate JSON.
It leaves the original benchmark caches untouched.

## Publish the viewer

[GitHub Pages](https://shntnu.github.io/zerop_ecg/) serves the same standalone `demo.html` you can open locally.
The [Pages workflow](../.github/workflows/pages.yml) copies only that file to the site as `index.html`.
It runs when a push to `main` changes the viewer or the workflow, and can be rerun manually from GitHub Actions on `main`.
After rebuilding, check the local viewer and include the updated HTML, figure and JSON together in the commit.

## Credits

The experiment takes its inspiration from [Ron Boger's introduction to 0p](https://x.com/ronboger/status/2130820305799274944) and the [0p implementation](https://github.com/ronboger/zerop).
It borrows the principle of defining a search representation from domain knowledge.
The ECG detector and heart-vector projection build on existing signal processing and prior electrophysiology work described in the [full report](../BENCHMARKS.md).

Waveform excerpts and measurements are adapted from [Wagner et al., PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) and [Reyna et al., PhysioNet Challenge 2021](https://physionet.org/content/challenge-2021/1.0.3/), including [Liu et al., CPSC 2018](https://doi.org/10.1166/jmihi.2018.2442) and [Zheng et al., Chapman-Shaoxing](https://doi.org/10.1038/s41597-020-0386-x).
The excerpts were resampled, cropped or centered for display and are covered by [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The code is [MIT licensed](../LICENSE).
