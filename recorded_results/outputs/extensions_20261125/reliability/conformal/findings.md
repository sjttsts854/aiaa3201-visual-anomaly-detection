# Preset rank-calibration sensitivity analysis

The mandatory teacher 95th-percentile threshold remains primary. This supplement uses p=(1+number of calibration scores at least as large as the query)/21. At alpha=0.05 the decision is NG only when the query score exceeds the maximum of the 20 calibration scores. At alpha=0.01 no query can be NG: the smallest attainable p-value is 1/21. These are p-values, not anomaly probabilities.

| 8-shot method | Teacher FPR | Rank FPR, alpha .05 | Teacher FNR | Rank FNR, alpha .05 |
|---|---:|---:|---:|---:|
| template | 3.15% | 1.93% | 88.56% | 91.00% |
| anomalydino | 15.96% | 7.28% | 9.39% | 17.06% |
| random_memory | 16.80% | 5.22% | 8.94% | 18.56% |
| coverage_memory | 16.63% | 7.22% | 9.44% | 17.22% |
| balanced_memory | 16.19% | 7.06% | 9.44% | 17.11% |

All 360 configurations are retained. No test label sets a threshold or selects alpha. The higher alpha .05 threshold can lower false positives while increasing missed defects; it does not improve AUROC. Exchangeability is unverified because calibration uses the first sorted normal-training images; normal train/test shift can also occur. The marginal theorem therefore is not asserted as a guarantee for these data, and even under exchangeability it would not guarantee a particular realized calibration set has FPR below 5%.

Reference: Bates et al., Testing for Outliers with Conformal p-values, Ann. Statist. 51(1):149-178 (2023), Eq.(3), https://arxiv.org/abs/2104.08279.
