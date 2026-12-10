# Optional baseline findings

This is descriptive analysis of the fixed formal experiments. No additional models were fitted and no settings were selected from these results. Values below are percentages; ± denotes population SD across three seeds after equal class averaging.

Native pixel evaluation complete for all 162 runs: **True**. A pending group is omitted from pixel summaries instead of mixing incomplete categories.

| Method | Shot marker | Image AUROC | Pixel AUROC | Pixel AP | AUPRO@0.30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| template_ssim | 1 | 60.97 ± 0.78 | 60.60 ± 0.51 | 3.09 ± 0.15 | 36.83 ± 0.65 |
| template_ssim | 8 | 63.69 ± 0.76 | 61.04 ± 0.11 | 3.55 ± 0.25 | 38.36 ± 0.16 |
| template_ecc_rgb | 1 | 52.73 ± 3.19 | 76.77 ± 0.21 | 11.29 ± 1.03 | 47.91 ± 0.53 |
| template_ecc_rgb | 8 | 61.16 ± 1.56 | 77.93 ± 0.29 | 13.36 ± 0.42 | 51.34 ± 0.15 |
| template_ecc_ssim | 1 | 56.28 ± 0.38 | 61.55 ± 0.44 | 3.88 ± 0.14 | 37.82 ± 0.35 |
| template_ecc_ssim | 8 | 63.21 ± 1.91 | 61.25 ± 0.06 | 4.10 ± 0.06 | 39.41 ± 0.29 |
| normal_cae | 0 | 77.22 ± 1.01 | 70.64 ± 2.74 | 4.74 ± 0.91 | 52.79 ± 1.53 |
| cutpaste_head | 1 | 75.84 ± 2.50 | 90.43 ± 0.36 | 35.86 ± 0.88 | 61.38 ± 4.00 |
| cutpaste_head | 8 | 76.12 ± 3.07 | 92.38 ± 0.48 | 39.76 ± 2.75 | 57.37 ± 6.57 |

## Category and seed variation in CAE

The CAE uses 128 normal training images per class, fixed 15 epochs, and no validation/test selection. Shot marker 0 indicates this separate data-budget regime.

| Category | Image AUROC seeds 0 / 1 / 2 | Final training MSE seeds 0 / 1 / 2 |
| --- | --- | --- |
| candle | 63.97 / 76.67 / 43.11 | 0.002896 / 0.002416 / 0.002797 |
| capsules | 80.35 / 74.00 / 82.93 | 0.005368 / 0.005777 / 0.004962 |
| cashew | 95.90 / 95.84 / 92.64 | 0.004948 / 0.004587 / 0.004674 |
| chewinggum | 77.70 / 64.84 / 79.72 | 0.003033 / 0.003075 / 0.003066 |
| fryum | 78.42 / 76.04 / 89.40 | 0.002464 / 0.002278 / 0.002694 |
| pipe_fryum | 60.24 / 83.92 / 74.30 | 0.038623 / 0.002805 / 0.000834 |

Candle reaches similarly low reconstruction MSE across seeds while its anomaly AUROC varies widely. The pipe_fryum seed-0 training curve plateaus at a substantially larger error than the other two seeds. All three runs remain included. These observations show that optimization of normal reconstruction alone does not guarantee defect ranking; the training trace alone does not prove a particular failure mechanism.

## Synthetic head transfer from 1 to 8 references

| Category | 1-shot image AUROC | 8-shot image AUROC | Paired mean change (pp) | Seeds improving |
| --- | ---: | ---: | ---: | ---: |
| candle | 75.57 ± 10.25 | 63.09 ± 5.02 | -12.48 | 1/3 |
| capsules | 84.75 ± 2.16 | 82.06 ± 2.19 | -2.69 | 1/3 |
| cashew | 51.27 ± 11.20 | 67.59 ± 10.50 | +16.32 | 3/3 |
| chewinggum | 86.23 ± 5.60 | 87.57 ± 5.47 | +1.34 | 2/3 |
| fryum | 84.37 ± 6.05 | 81.76 ± 6.13 | -2.61 | 1/3 |
| pipe_fryum | 72.85 ± 9.35 | 74.63 ± 6.21 | +1.77 | 2/3 |

All 36 classifiers completed; 36 converged before the fixed 300-iteration limit. Observed iteration range: 39–208. Synthetic images with no positive training patch: 0. Per-run class counts, synthetic-image counts, and iteration diagnostics are preserved in the JSON and checkpoint resources.

More normal references produce more synthetic training examples, but the learning target remains the generated patch corruption. Neither convergence nor extra synthetic examples guarantees transfer to natural industrial defects. The opposite category-level changes are consistent with reference/category dependence and possible synthetic-domain mismatch; they do not identify a causal explanation. The small overall 1-to-8-shot image-AUROC change should not be described as a significant improvement.

The native metrics show a tradeoff: from1 to8 references, macro pixel AUROC changes by+1.95pp and pixel AP by+3.89pp, while AUPRO@0.30 changes by-4.01pp. The head therefore should not be described as uniformly failing localization. Pixel ranking, image-level aggregation, and low-FPR region coverage assess different outcomes. These are three-seed descriptive differences, not significance claims or evidence of a unique causal mechanism.

One observed scale mismatch may help interpret regional transfer: the prescribed CutPaste generator samples nominal rectangular areas of2–12% of the image, whereas439/600 anomalous test images (73.17%) have total ground-truth defect area at most0.5%. This uses the existing native-mask geometry analysis after evaluation. It is a plausible contributor, not an isolated causal ablation; the synthesis settings were not retuned.

## Traceability

The adjacent JSON contains every run, per-category summaries, all 18 CAE loss traces, and all 36 synthetic fitting diagnostics. Raw inputs are the unchanged per-run metrics/resources under `../runs/`. Companion figures show fixed CAE training traces and the paired synthetic-head shot comparison. No reported timing here substitutes for the separate isolated benchmark.
