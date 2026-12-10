# Robustness results and interpretation

All 228 prespecified configurations are complete with native AUROC, AP, and AUPRO (FPR limit 0.30). The exact-scope audit passed: 36,480 raw maps, 41,040 image/calibration scores, 36 matching clean controls, and both inference/evaluation process exits equal to zero. Original baseline results were preserved.

The main comparison uses six categories, 8-shot references, and seeds 0/1/2. Metrics below are percentages, averaged across categories within each seed and then across seeds. Population seed SD and all per-seed values are in `runs_robustness/summary.json` and `qualitative/robustness/summary_table.csv`; error bars are not confidence intervals.

| Condition | Method | Image AUROC | Pixel AP | AUPRO | FPR | FNR |
|---|---|---:|---:|---:|---:|---:|
| clean | Full bank | 96.616 | 48.644 | 95.136 | 15.963 | 9.389 |
| clean | Balanced 25% | 96.596 | 48.602 | 95.015 | 16.185 | 9.444 |
| brightness_s1 | Full bank | 96.574 | 48.742 | 95.122 | 15.926 | 9.667 |
| brightness_s1 | Balanced 25% | 96.540 | 48.672 | 94.977 | 16.648 | 9.333 |
| noise_s1 | Full bank | 96.774 | 48.380 | 94.926 | 13.722 | 9.778 |
| noise_s1 | Balanced 25% | 96.707 | 48.316 | 94.749 | 13.500 | 10.444 |
| blur_s1 | Full bank | 96.752 | 48.846 | 95.059 | 16.148 | 9.333 |
| blur_s1 | Balanced 25% | 96.691 | 48.816 | 94.935 | 16.370 | 9.222 |
| rotation_s1 | Full bank | 93.991 | 46.318 | 92.664 | 40.278 | 9.333 |
| rotation_s1 | Balanced 25% | 93.431 | 45.866 | 91.818 | 48.611 | 8.611 |

The 25% bank closely tracks the full bank on clean images and the tested primary brightness/noise/blur perturbations. Small fluctuations under these perturbations do not establish a method improvement. The geometric condition exposes a larger cost: balanced compression loses 0.560 percentage points of image AUROC relative to full and adds 8.333 points of FPR under frozen clean calibration.

The geometric condition combines a -10 degree rotation, fit-to-canvas scaling, interpolation, and reflected fill. The model and official image-score aggregation see the full transformed image. Only native pixel metrics exclude invalid fill. Consequently these numbers must not be described as an isolated effect of physical pose. Native pixel AUROC remains high while pixel AP/AUPRO and operating FPR reveal additional problems.

## Post-hoc score-support diagnostic

After observing the geometric false alarms, a separate plan fixed two rules before computing their outputs: retain fully-valid patches or majority-valid patches. Both rules were evaluated on all 36 primary-rotation source configurations (72 derived variants), with no rule selection. Excluded raw patch scores are zeroed, the original full-grid top-1% count is retained, and clean thresholds are unchanged. No model inference or formal output replacement occurs.

| Method | Score rule | Image AUROC | FPR | FNR | Retained patches |
|---|---|---:|---:|---:|---:|
| Full bank | official | 93.991 | 40.278 | 9.333 | 100.000 |
| Full bank | fully_valid | 95.595 | 24.444 | 13.611 | 64.617 |
| Full bank | majority_valid | 95.215 | 26.111 | 13.333 | 69.650 |
| Balanced 25% | official | 93.431 | 48.611 | 8.611 | 100.000 |
| Balanced 25% | fully_valid | 95.246 | 30.963 | 12.944 | 64.617 |
| Balanced 25% | majority_valid | 94.854 | 32.944 | 12.444 | 69.650 |

Both support rules reduce false alarms, while increasing missed defects. Fully-valid scoring retains about 64.6% of patches; majority-valid scoring retains about 69.7%. This is evidence that score support contributes to part of the observed failure, with a decision tradeoff. It is not proof of production benefit: valid-patch features still contain global transformer context from reflected padding, and excluding boundary patches can remove useful evidence. These post-hoc variants are not substituted into the formal comparison.

The diagnostic verified 5,760 original rotation scores and 5,760 clean-score identities; maximum reaggregation discrepancy was 0.0. Full input/source hashes and per-image outputs are in `robustness_padding_diagnostic/analysis.json` and `per_image.json`.

## Scope and reporting

The four alternative levels use seed 0 only and remain separate sensitivity results. Brightness 0.7/1.3 and rotation -10/+10 degrees are opposite directions, not ordered strengths. Do not pool this one-seed sensitivity with the three-seed primary comparison.

The report should present clean compression as a storage/accuracy tradeoff, then show the geometric operating-point failure and the score-support diagnostic as limitations and mechanism analysis. No significance claim or universal robustness claim is supported. The fixed candle illustration retains the first sorted defective case even though both methods miss it under every displayed condition.

Figure index: `qualitative/robustness/index.md`. Main protocol and commands: `extensions/ROBUSTNESS_NOTES.md`. Exact-scope completion evidence: `robustness_completion_audit.json`. All outcomes, including failures and the infrastructure interruption/resume record, are retained.