# 0p-ECG

[Open the interactive demo](https://shntnu.github.io/zerop_ecg/) | [Compare five findings](https://shntnu.github.io/zerop_ecg/#findings)

**If you could keep just three numbers from an ECG, which would you choose?**

[Boger and Doudna's 0p](https://github.com/ronboger/zerop) uses protein geometry to define similarity before training anything.
Try the same idea on an ECG.
If you want to find other recordings with a premature atrial contraction (PAC), which beat would you keep?

[![A 10-second ECG with a typical beat and an early beat flanked by gaps of 596 ms and 956 ms](demo/beats.svg)](https://shntnu.github.io/zerop_ecg/)

Switch between the typical and early beats to see which ECGs the search returns.
For offline use, choose **Download demo** at the bottom of the page and open the saved HTML file in a browser.

## Change one thing

Measure the gaps **before** and **after** a beat relative to the usual spacing, then measure how closely its **shape** resembles the median beat.
Rank 17,418 reference ECGs by Euclidean distance between those triples.
The search fits no weights or gallery statistics.

Run it twice, changing only which beat represents each recording.
Pick the beat after the most typical gap, then try the one after the shortest gap.
Mean average precision (mAP) rewards retrieving ECGs with the same label early in the ranking.

| PAC queries | ECGs | Typical beat mAP | Early beat mAP |
| --- | ---: | ---: | ---: |
| PTB-XL, fold 10 | 40 | 0.021 | 0.133 |
| CPSC 2018 | 616 | 0.021 | 0.128 |
| Chapman-Shaoxing | 258 | 0.020 | 0.109 |

**For PAC, choosing the early beat increased mAP by a factor of 5.3 to 6.5.**
Even so, 242 of 914 queries returned no PAC label in the first ten.

## Change the question

Keep the gallery and distance rule fixed.
Try three ways to describe each ECG in three numbers.
The early beat preserves a single event, rhythm captures irregularity across beats, and QRS captures the width and ending shape of the main electrical deflection.
For comparison, put all nine measurements into a single unweighted distance.

| PTB-XL fold 10, mAP | Early beat | Rhythm | QRS | All nine |
| --- | ---: | ---: | ---: | ---: |
| Premature atrial contraction | **0.133** | 0.070 | 0.018 | 0.069 |
| Premature ventricular contraction | **0.388** | 0.200 | 0.054 | 0.302 |
| Atrial fibrillation | 0.212 | **0.429** | 0.068 | 0.274 |
| Left bundle branch block | 0.026 | 0.025 | **0.469** | 0.316 |
| Right bundle branch block | 0.025 | 0.026 | **0.591** | 0.424 |

**Three measurements chosen for the finding outperformed all nine together in all 15 comparisons.**
The best choice for each finding was the same across cohorts.
For atrial fibrillation, 16 timing statistics did better still in all three cohorts.

These exploratory searches measure agreement with recording labels.
CPSC uses a broader ventricular ectopics label as a proxy for premature ventricular contraction.
The searches have no clinical validation.
The [71-statement classification benchmark](BENCHMARKS.md) is a separate experiment using 2,054 features.

[Methods, controls and reproduction](demo/README.md) | [All results and uncertainty](results/early_beat.json)
