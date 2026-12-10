# Native supplementary metrics, complete original full/balanced grid

All 144 configurations were evaluated: two methods, six required categories, four shot counts, and three seeds. Pixel AUROC recomputed from native maps matches every preserved original value within absolute tolerance 2e-12. No original prediction or experiment record was modified.

| Method | Shot | Image AP | Native pixel AP | Native AUPRO0.30 |
|---|---:|---:|---:|---:|
| Full bank | 1 | 96.77 +/- 0.62 | 44.35 +/- 0.52 | 94.03 +/- 0.44 |
| Full bank | 2 | 97.16 +/- 0.27 | 45.86 +/- 1.03 | 94.59 +/- 0.39 |
| Full bank | 4 | 97.65 +/- 0.24 | 47.93 +/- 0.39 | 94.81 +/- 0.19 |
| Full bank | 8 | 97.87 +/- 0.33 | 48.64 +/- 0.99 | 95.14 +/- 0.10 |
| Balanced 25% | 1 | 96.78 +/- 0.57 | 44.37 +/- 0.63 | 93.91 +/- 0.40 |
| Balanced 25% | 2 | 97.17 +/- 0.26 | 45.78 +/- 1.09 | 94.54 +/- 0.31 |
| Balanced 25% | 4 | 97.64 +/- 0.29 | 47.90 +/- 0.42 | 94.75 +/- 0.18 |
| Balanced 25% | 8 | 97.85 +/- 0.36 | 48.60 +/- 1.01 | 95.02 +/- 0.12 |

Values are percentages: equal-category macro per seed, then mean and population SD across three seeds. Figure shading uses the same seed-level SD. This is not a confidence interval or a significance test.

The 25% balanced bank preserves nearly all ranking performance but has small losses in native localization metrics. At 8-shot its pixel AP is lower by 0.041 percentage points and its AUPRO by 0.120 points. These results support an efficiency tradeoff, not an accuracy-improvement claim.

Native AUROC is above 98% for both 8-shot methods, while native pixel AP is about 49%. The measures answer different questions: plentiful easy background pixels can coexist with limited precision on sparse defect pixels. The result does not imply an operating threshold with 98% defect-detection accuracy. Calibration-only binary decisions and review policies are assessed separately under reliability/.
