# 0p-ECG

[Open the interactive demo](https://shntnu.github.io/zerop_ecg/) | [Compare five findings](https://shntnu.github.io/zerop_ecg/#findings) | [71-statement benchmark](BENCHMARKS.md)

**Three physiologically chosen measurements from an ECG retrieve matching cardiac findings 6× to 24× better than random chance—with no model training, no fitted weights, and no corpus statistics.**
Inspired by [Boger and Doudna's 0p](https://github.com/ronboger/zerop) protein structure search, this repository tests how far domain-derived geometry can define similarity before any learning begins, and where a single general-purpose representation requires corpus whitening.

Across 7,210 query ECGs from three cohorts (PTB-XL fold 10 in Germany, plus external CPSC 2018 and Chapman-Shaoxing cohorts in China) ranked against 17,418 German reference ECGs, three measurements matched to the finding beat combining all nine measurements (both raw and Z-scored) and beat a whitened 2,037-feature waveform baseline on full-gallery mean average precision (mAP) in all 15 comparisons.

[![A 10-second ECG highlighting a typical beat (752 ms before, 696 ms after) versus an early beat (596 ms before, 956 ms after)](demo/beats.svg)](https://shntnu.github.io/zerop_ecg/)

*Click the trace above to open the interactive viewer (or download the standalone HTML via **Download demo** at the bottom of the page for offline use).*

## One beat changes everything

Selecting the right beat—holding every measurement and the distance metric fixed—raises premature atrial contraction (PAC) retrieval by a factor of 5.3 to 6.5 across all three cohorts.
A PAC is a single beat that fires early, triggers a compensatory pause, and conducts normally through the ventricles so its shape stays close to the usual beat; summarizing a recording by its typical or median beat erases the event.

To isolate that single domain choice, we represent every ECG by three numbers for one beat: the interval **before** it, the interval **after** it (both divided by that recording's median beat spacing), and the **shape** cosine similarity of its 180 ms 3D heart-vector window to the recording's median beat.
We rank all 17,418 gallery ECGs by plain Euclidean distance twice, changing only whether the selected beat follows the most typical interval or the shortest interval.
Because only 318 of 17,418 gallery ECGs carry a PAC label, random ranking achieves an mAP of `0.018`.

| PAC query cohort | ECGs | Chance | Typical beat mAP | Early beat mAP | Gain over typical |
| --- | ---: | ---: | ---: | ---: | ---: |
| PTB-XL (fold 10) | 40 | 0.018 | 0.021 | **0.133** | 6.5× |
| CPSC 2018 | 616 | 0.018 | 0.021 | **0.128** | 6.1× |
| Chapman-Shaoxing | 258 | 0.018 | 0.020 | **0.109** | 5.3× |

The typical beat sits at random chance (`1.1×`), whereas picking the early beat jumps to `6.0×–7.3×` chance with zero learned parameters.
Even so, retrieval remains far from solved: 242 of the 914 PAC queries (26.5%) returned no PAC-labeled ECG in the first ten results.

## Matching three numbers to the physiology

Keeping the same 17,418-ECG gallery and unweighted Euclidean distance, we tested three domain-motivated triples across five cardiac findings:

- **Early beat (PAC, PVC):** Incoming gap, outgoing gap, and beat-to-median shape similarity of the earliest beat. Both premature atrial contractions (PAC) and premature ventricular contractions (PVC) arrive early with a pause, while shape separates narrow, normal-looking PACs from wide, distorted PVCs.
- **Rhythm (AF):** Interquartile range of all RR intervals, root mean square of successive differences (both normalized by median spacing), and the fraction of successive changes exceeding 50 ms. Atrial fibrillation (AF) disrupts spacing across the entire strip rather than at a single beat.
- **QRS (LBBB, RBBB):** Median QRS duration (in 100 ms units) plus signed terminal deflection in chest leads V1 and V6. Both left and right bundle branch block widen the QRS complex, whereas which ventricle finishes depolarizing last flips the ending deflection in right-sided V1 versus left-sided V6—raising PTB-XL RBBB mAP from `0.209` (width alone) to `0.591`.

In held-out PTB-XL fold 10, the triple chosen for each finding led every row by a wide margin, and the exact same diagonal won in CPSC 2018 and Chapman-Shaoxing ([compare cohorts interactively](https://shntnu.github.io/zerop_ecg/#findings)):

| Finding (PTB-XL fold 10, mAP) | Chance | Early beat | Rhythm | QRS | All nine (raw) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Premature atrial contraction (PAC) | 0.018 | **0.133** | 0.070 | 0.018 | 0.069 |
| Premature ventricular contraction (PVC) | 0.053 | **0.388** | 0.200 | 0.054 | 0.302 |
| Atrial fibrillation (AF) | 0.070 | 0.212 | **0.429** | 0.068 | 0.274 |
| Left bundle branch block (LBBB) | 0.025 | 0.026 | 0.025 | **0.469** | 0.316 |
| Right bundle branch block (RBBB) | 0.025 | 0.025 | 0.026 | **0.591** | 0.424 |

Relative to gallery prevalence, the chosen three measurements reach `7.3×` chance on PAC, `7.4×` on PVC, `6.2×` on AF, `19.1×` on LBBB, and `23.8×` on RBBB.

## Why three beats nine on full recall—and where the trade-off flips

Adding unrelated measurements dilutes full-gallery recall, and standardizing feature scales does not fix it.
When we Z-score all nine measurements on the gallery before taking Euclidean distance, the chosen three still outperform all nine in all 15 finding-by-cohort comparisons (`+0.019` to `+0.230` mAP, every paired 95% bootstrap interval above zero).
Two recordings with RBBB may differ completely in heart rhythm or ectopy; in 3D QRS space they remain close neighbors, whereas in 9D or 2,037D space unrelated physiological axes scatter them across the gallery.

Top-10 precision reveals the complementary regime.
Because mAP integrates recall across all 318 to 1,211 positive matches in the gallery, a high-dimensional space can lose badly on mAP while matching or edging a 3-number search in the immediate top 10—where a 17,418-ECG library is dense enough to hold close "twins" that agree on multiple traits at once.
On Precision@10, `All nine` slightly edges the chosen three across all three cohorts for PAC (`0.190` vs. `0.180` in PTB-XL), AF (`0.553` vs. `0.535`), and RBBB (`0.654` vs. `0.646`), and the whitened `2,037D` waveform baseline edges 3-number QRS on LBBB (`0.709` vs. `0.644`) and RBBB (`0.687` vs. `0.646`) in PTB-XL and CPSC.
You can toggle between **mAP (full ranking)** and **Precision@10 (top 10)** directly in the [interactive comparison](https://shntnu.github.io/zerop_ecg/#findings).

Clear limits also bound three-number summaries.
For AF, 16 whitened RR timing statistics outperform the three-number rhythm triple in every cohort (`0.488`–`0.529` vs. `0.429`–`0.471` mAP).
Cross-cohort transfer can also drop sharply: for LBBB, the QRS search missed every labeled match in the first ten for 1 of 54 PTB-XL queries, but for 107 of 205 Chapman-Shaoxing queries (where external labels group complete and general block codes).

## From three numbers to one index for 71 findings

Three measurements work when a user already knows which physiological question to ask; serving dozens of findings with *one* shared representation runs straight into the dilution effect above.
Applying unlabeled gallery ZCA whitening and unit-sphere cosine similarity to all nine numbers illustrates the transition: it lifts 9-number PVC mAP from `0.302` to `0.500` in PTB-XL (outperforming the 3-number early beat across all three cohorts) and raises PAC Precision@10 to `0.237`, because spherical projection aligns recordings by *which* coordinates deviate from the population mean—yet single-distance 9D search still trails the chosen three on AF, LBBB, and RBBB whenever co-occurring abnormalities pull matching patients apart.

The companion [71-statement benchmark (BENCHMARKS.md)](BENCHMARKS.md) pushes that general-purpose regime to its full scale using 2,054 fixed biophysical ECG features across PTB-XL, PTB-XL+ (`Uni-G`, `12SL`, `ECGDeli`), and 6,877 CPSC 2018 records.
There, unwhitened cosine similarity stalls at `0.8433` macro AUROC across all 71 statements, whereas unlabeled ZCA whitening plus full-gallery density-ratio retrieval (`vMF LSE-LLR`) reaches `0.9298` (`0.9354` combined with `Uni-G`), while leave-one-block-out ablations test which biophysical priors (oriented 12-lead measurements vs. rotation-invariant 3D vectorcardiogram geometry) actually generalize across hospitals.

---

These are exploratory retrieval and benchmark experiments evaluated against recording-level labels, with no clinical validation.
CPSC 2018 uses a broader ventricular ectopics code as a proxy for PVC.

[Methods, full tables, controls, and reproduction](demo/README.md) | [71-statement classification benchmark](BENCHMARKS.md) | [Machine-readable results and bootstrap CIs](results/early_beat.json)
