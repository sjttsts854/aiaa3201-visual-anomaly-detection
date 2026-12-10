# Supplementary selective prediction and reliability

All 360 legacy configurations were evaluated without changing predictions or thresholds. Image AP is exact. Results below are equal-category means, then averaged across three seeds.

The confidence heuristic is absolute score distance from the 95th normal-calibration percentile divided by the calibration IQR. The primary UNCERTAIN band is 0.25. Bands 0.5 and 1.0 are predeclared sensitivity analyses. Labels assess policies only.

| 8-shot metric | Full bank | Balanced 25% |
|---|---:|---:|
| Image AP | 97.87% | 97.85% |
| Operational test FPR | 15.96% | 16.19% |
| Operational test FNR | 9.39% | 9.44% |
| Binary error risk | 11.75% | 12.02% |
| Primary band 0.25 coverage | 95.09% | 95.25% |
| Primary band 0.25 accepted risk | 10.15% | 10.36% |
| Sensitivity band 1 coverage | 81.24% | 80.94% |
| Sensitivity band 1 accepted risk | 6.88% | 6.48% |
| Evaluation-only FNR at FPR <= 5% | 15.56% | 16.17% |

The nominal 5% calibration FPR does not imply 5% test FPR: only 20 normal calibration images are available. ROC-derived thresholds use test labels and are evaluation-only; they are not used by the demo. Rejection reduces accepted coverage and sends uncertain images for review; it does not repair confident missed defects. Template confidence is often unhelpful, and its negative results remain in the complete summary.

Risk–coverage shading shows population SD of three seed-level category-macro curves. Plot curves are evaluated on a common coverage grid; AURC is computed from all confidence-tie endpoints.
