# Twelve-class operating-point and review-policy assessment

All288 full/balanced configurations are complete. These results reuse the prescribed thresholds and the original fixed margin0.25 review policy. The descriptive case selection is post-hoc; no test result chooses a threshold or confidence function.

| 8-shot method | Image AUROC | Test FPR | Test FNR | Review coverage | Accepted risk | Accepted-defect FNR |
|---|---:|---:|---:|---:|---:|---:|
| anomalydino | 92.95% | 13.76% | 24.17% | 92.69% | 16.42% | 23.06% |
| balanced_memory | 92.87% | 13.84% | 24.22% | 92.92% | 16.63% | 23.38% |

Per-category full-bank8-shot results (mean over all three seeds):

| Category | Image AUROC | Test FPR | Test FNR | Review coverage | Accepted-defect FNR |
|---|---:|---:|---:|---:|---:|
| candle | 93.47% | 16.33% | 10.00% | 93.33% | 8.34% |
| capsules | 98.13% | 9.44% | 10.00% | 95.21% | 7.70% |
| cashew | 94.62% | 3.33% | 29.67% | 95.78% | 29.13% |
| chewinggum | 98.87% | 18.67% | 1.67% | 96.67% | 1.34% |
| fryum | 98.11% | 12.67% | 3.33% | 93.56% | 2.73% |
| macaroni1 | 87.42% | 6.33% | 43.33% | 91.67% | 41.83% |
| macaroni2 | 75.48% | 29.33% | 34.00% | 84.50% | 32.04% |
| pcb1 | 92.92% | 18.67% | 12.67% | 91.50% | 9.97% |
| pcb2 | 88.18% | 11.00% | 31.00% | 92.83% | 27.73% |
| pcb3 | 92.97% | 3.63% | 45.00% | 93.53% | 43.66% |
| pcb4 | 98.77% | 0.33% | 67.67% | 87.73% | 71.25% |
| pipe_fryum | 96.49% | 35.33% | 1.67% | 96.00% | 1.05% |

PCB4 illustrates good image ranking with a poor operational threshold: image AUROC is 98.77%, while the prescribed normal-calibrated threshold misses 67.67% of defects. The fixed review policy retains 87.73% of images. Overall accepted risk changes from 33.83% to 31.05%, but accepted-defect FNR is 71.25%. Confident missed defects remain; reduced overall accepted risk is not a guarantee of safe defect acceptance.

Possible calibration-set mismatch is an explanation to investigate, not a demonstrated causal mechanism. Scores and margin confidence are not calibrated probabilities. Required-six and twelve-class summaries must remain separate: changing the category set changes the measured problem.

For the separate8-shot calibration-quantile distributions, empirical ROC operating points, and PCB4 figure, see [threshold-transfer findings](../analysis/threshold_transfer/findings.md) and [its results](../analysis/threshold_transfer/results.json). This summary adds allfourshot settings and fixed-review metrics; it does not constitute additional inference or threshold selection.
