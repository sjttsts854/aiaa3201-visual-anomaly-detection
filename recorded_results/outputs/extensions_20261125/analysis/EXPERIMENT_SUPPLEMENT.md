# Expanded experimental supplement

This is repository material, not an assumed extra report appendix. The report remains limited to 6–8 body pages. Every value below is generated from saved results; no test result selects a new primary method.

Analysis snapshot: `outputs/extensions_20261125/analysis/expanded_analysis.json`; SHA256 `b2e401db4cb6d01873c6decd9ff8e23c6e238a36fd53e069f4ded72c4c7edcaa`. The clean evaluation is complete: 882 configurations (360 preserved + 522 new), with native pixel AUROC for every configuration and AP/AUPRO for all scheduled configurations.

All accuracy values are percentages. Category means use equal weights, then mean ± population SD over seeds0/1/2 (ddof=0). These SDs are not confidence intervals. For a single-category table, the mean and SD are directly over its three seeds. PENDING means at least one required category/seed/metric is missing; unfinished grids are never averaged. “Not scheduled” identifies metrics outside the declared optional scope.

Image AP ranks whole images; native pixel AP pools pixels within each category, including normal zero masks. AUPRO averages eight-connected defect regions and integrates background FPR only through0.30, normalized by0.30. Maps are not normalized per image. Pixel AUROC uses the same native masks, including normal images.

## Questions and comparisons
| Question | Fixed experiment | Interpretation boundary |
| --- | --- | --- |
| Does a smaller normal bank preserve useful coverage? | 10/25/50/100% retention; full-bank control | Retained float32 payload, construction cost, process RSS and GPU allocation are distinct. |
| Does foreground allocation help beyond coverage? | FG targets25/50/75/100% at fixed25% total retention | Targets are capacity-limited; selected_foreground_fraction records the realized value. Target100% is not hard foreground-only B. |
| Does protecting rotation groups matter? | Global vs grouped coverage at1-shot | Same reference, projection, retention and matching dimensions. |
| Do intermediate features retain useful detail? | A blocks6+12 vs last-layer full; A+E vs single-layer balanced | 768D matching doubles dimensions; A+E25% is50% of original384D payload. |
| Does hard background removal suppress false matches? | B foreground-only reference bank vs full | PCA is a heuristic; no ground-truth object mask fits the detector. |
| Can pixel similarity/alignment reduce nuisance responses? | SSIM/ECC variants vs RGB; ECC+SSIM vs SSIM | Fixed translation bounds and explicit unaligned fallbacks; preserve negative outcomes. |
| Do synthetic patch defects transfer? | C frozen-feature logistic logits vs full DINO, same k references | 16 synthetic images/reference; no additional normal training images; not full CutPaste reproduction. |
| Does reconstruction learn useful normality with more data? | CAE six categories ×3 initialization/batch seeds | Same first128 eligible normals for every seed;15 epochs; separate extra-data regime, no k-shot claim. |
| Do ranking metrics imply good decisions? | Teacher calibration, margin risk–coverage, rank-threshold sensitivity | Twenty normal calibration images; test ROC FNR@5%FPR is diagnostic, not a deployment threshold. |
| Do fixed thresholds survive controlled nuisance changes? | Full/balanced8-shot; level1 three seeds, level2 seed0 | 228 records include36 clean controls; geometry is rotation plus isotropic scaling. |
| Do results transfer beyond the six required categories? | Full/balanced across all12 at all4 shots | Report twelve-category macros separately; do not replace the required six. |

## Preserved full protocol: per-category results

All five original methods retain six categories ×four shots ×three seeds. Native optional AP/AUPRO are scheduled for full/balanced at every shot and RGB template at8-shot; random/grouped-coverage optional native AP/AUPRO and RGB1/2/4-shot optional native AP/AUPRO are not claimed.

### RGB template

**Image AUROC (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 49.413 ± 3.405 | 58.760 ± 10.955 | 59.730 ± 8.111 | 69.860 ± 5.842 |
| capsules | 58.033 ± 1.355 | 59.972 ± 1.662 | 60.656 ± 1.227 | 64.867 ± 1.438 |
| cashew | 55.080 ± 7.993 | 56.513 ± 6.803 | 57.727 ± 3.051 | 57.907 ± 8.802 |
| chewinggum | 44.360 ± 1.572 | 48.613 ± 6.237 | 51.073 ± 5.272 | 53.347 ± 2.268 |
| fryum | 62.193 ± 2.671 | 62.887 ± 2.824 | 67.527 ± 1.922 | 69.080 ± 4.550 |
| pipe_fryum | 49.933 ± 1.792 | 50.953 ± 2.575 | 50.953 ± 1.884 | 49.740 ± 1.766 |
| Six-category macro | 53.169 ± 0.527 | 56.283 ± 3.634 | 57.944 ± 2.851 | 60.800 ± 0.316 |

**Image AP (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 52.667 ± 5.764 | 63.066 ± 9.064 | 62.261 ± 5.967 | 70.766 ± 3.982 |
| capsules | 70.315 ± 1.295 | 72.858 ± 2.962 | 73.125 ± 1.195 | 76.209 ± 1.840 |
| cashew | 75.814 ± 5.387 | 76.688 ± 4.496 | 77.022 ± 1.972 | 76.425 ± 5.263 |
| chewinggum | 65.326 ± 0.498 | 68.327 ± 4.847 | 70.465 ± 4.682 | 72.508 ± 1.574 |
| fryum | 76.196 ± 1.442 | 78.379 ± 0.980 | 81.350 ± 0.606 | 82.126 ± 1.175 |
| pipe_fryum | 70.568 ± 1.518 | 71.682 ± 2.085 | 71.711 ± 2.126 | 70.285 ± 1.055 |
| Six-category macro | 68.481 ± 0.515 | 71.833 ± 3.500 | 72.656 ± 2.306 | 74.720 ± 0.219 |

**Native pixel AUROC (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 77.504 ± 0.962 | 78.199 ± 1.428 | 79.830 ± 0.658 | 80.404 ± 0.424 |
| capsules | 71.346 ± 1.638 | 73.743 ± 0.854 | 74.954 ± 1.130 | 75.436 ± 0.564 |
| cashew | 76.360 ± 1.226 | 77.078 ± 1.670 | 75.618 ± 2.070 | 74.606 ± 0.836 |
| chewinggum | 61.590 ± 2.496 | 60.618 ± 2.014 | 58.402 ± 0.531 | 59.598 ± 0.434 |
| fryum | 78.255 ± 1.061 | 77.903 ± 0.296 | 78.029 ± 0.269 | 78.768 ± 0.689 |
| pipe_fryum | 95.502 ± 0.516 | 96.116 ± 0.147 | 96.262 ± 0.203 | 96.293 ± 0.199 |
| Six-category macro | 76.759 ± 0.666 | 77.276 ± 0.480 | 77.182 ± 0.308 | 77.518 ± 0.320 |

**Native pixel AP (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | not scheduled | not scheduled | not scheduled | 0.499 ± 0.018 |
| capsules | not scheduled | not scheduled | not scheduled | 0.825 ± 0.021 |
| cashew | not scheduled | not scheduled | not scheduled | 22.583 ± 1.589 |
| chewinggum | not scheduled | not scheduled | not scheduled | 1.203 ± 0.054 |
| fryum | not scheduled | not scheduled | not scheduled | 11.380 ± 0.612 |
| pipe_fryum | not scheduled | not scheduled | not scheduled | 22.076 ± 2.040 |
| Six-category macro | not scheduled | not scheduled | not scheduled | 9.761 ± 0.262 |

**Native AUPRO@0.30 (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | not scheduled | not scheduled | not scheduled | 63.370 ± 2.169 |
| capsules | not scheduled | not scheduled | not scheduled | 30.431 ± 1.159 |
| cashew | not scheduled | not scheduled | not scheduled | 38.295 ± 2.437 |
| chewinggum | not scheduled | not scheduled | not scheduled | 27.857 ± 0.960 |
| fryum | not scheduled | not scheduled | not scheduled | 59.287 ± 0.984 |
| pipe_fryum | not scheduled | not scheduled | not scheduled | 83.489 ± 0.454 |
| Six-category macro | not scheduled | not scheduled | not scheduled | 50.455 ± 0.355 |

### Full DINO

**Image AUROC (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 90.010 ± 2.555 | 91.917 ± 0.967 | 92.797 ± 0.850 | 93.473 ± 0.285 |
| capsules | 97.694 ± 0.831 | 97.756 ± 0.574 | 98.061 ± 0.623 | 98.128 ± 0.719 |
| cashew | 93.573 ± 0.480 | 93.420 ± 0.156 | 93.307 ± 1.099 | 94.620 ± 0.611 |
| chewinggum | 98.500 ± 0.412 | 98.573 ± 0.198 | 98.953 ± 0.175 | 98.873 ± 0.269 |
| fryum | 95.727 ± 1.330 | 97.013 ± 0.760 | 97.413 ± 0.821 | 98.107 ± 0.852 |
| pipe_fryum | 92.140 ± 2.274 | 93.273 ± 1.849 | 96.380 ± 1.275 | 96.493 ± 1.734 |
| Six-category macro | 94.607 ± 0.839 | 95.325 ± 0.464 | 96.152 ± 0.401 | 96.616 ± 0.570 |

**Image AP (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 91.507 ± 2.173 | 92.793 ± 0.644 | 93.876 ± 0.709 | 94.277 ± 0.274 |
| capsules | 98.716 ± 0.439 | 98.697 ± 0.324 | 98.869 ± 0.357 | 98.912 ± 0.428 |
| cashew | 97.048 ± 0.165 | 96.911 ± 0.063 | 96.721 ± 0.576 | 97.348 ± 0.293 |
| chewinggum | 99.325 ± 0.159 | 99.362 ± 0.082 | 99.530 ± 0.087 | 99.507 ± 0.112 |
| fryum | 98.164 ± 0.552 | 98.713 ± 0.303 | 98.858 ± 0.341 | 99.151 ± 0.343 |
| pipe_fryum | 95.838 ± 1.376 | 96.481 ± 1.099 | 98.070 ± 0.772 | 98.008 ± 1.027 |
| Six-category macro | 96.766 ± 0.617 | 97.160 ± 0.270 | 97.654 ± 0.244 | 97.867 ± 0.325 |

**Native pixel AUROC (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 98.125 ± 0.052 | 98.267 ± 0.032 | 98.363 ± 0.013 | 98.385 ± 0.085 |
| capsules | 94.783 ± 0.236 | 94.994 ± 0.161 | 95.366 ± 0.097 | 95.590 ± 0.096 |
| cashew | 98.808 ± 0.084 | 99.115 ± 0.103 | 99.228 ± 0.063 | 99.323 ± 0.015 |
| chewinggum | 99.529 ± 0.014 | 99.536 ± 0.021 | 99.554 ± 0.010 | 99.548 ± 0.031 |
| fryum | 96.322 ± 0.136 | 96.646 ± 0.176 | 96.925 ± 0.161 | 97.212 ± 0.009 |
| pipe_fryum | 99.009 ± 0.030 | 98.990 ± 0.135 | 99.124 ± 0.038 | 99.188 ± 0.017 |
| Six-category macro | 97.763 ± 0.061 | 97.925 ± 0.066 | 98.093 ± 0.026 | 98.208 ± 0.020 |

**Native pixel AP (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 28.864 ± 1.100 | 29.541 ± 0.616 | 31.029 ± 0.283 | 30.927 ± 1.555 |
| capsules | 35.532 ± 2.654 | 37.243 ± 1.664 | 40.729 ± 0.391 | 42.719 ± 0.745 |
| cashew | 49.692 ± 1.527 | 54.939 ± 1.903 | 57.711 ± 0.990 | 60.219 ± 0.709 |
| chewinggum | 70.873 ± 2.804 | 71.845 ± 1.368 | 71.950 ± 1.301 | 68.132 ± 5.488 |
| fryum | 37.334 ± 0.821 | 39.124 ± 0.986 | 40.993 ± 1.260 | 42.881 ± 0.166 |
| pipe_fryum | 43.806 ± 1.162 | 42.494 ± 3.070 | 45.174 ± 1.055 | 46.983 ± 1.078 |
| Six-category macro | 44.350 ± 0.515 | 45.864 ± 1.028 | 47.931 ± 0.389 | 48.644 ± 0.989 |

**Native AUPRO@0.30 (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 95.832 ± 0.126 | 95.769 ± 0.183 | 95.978 ± 0.139 | 96.235 ± 0.133 |
| capsules | 93.243 ± 0.861 | 94.002 ± 0.740 | 94.867 ± 0.501 | 95.625 ± 0.380 |
| cashew | 94.875 ± 0.279 | 95.834 ± 0.690 | 95.332 ± 0.455 | 95.657 ± 0.116 |
| chewinggum | 91.417 ± 0.823 | 91.905 ± 0.592 | 92.327 ± 0.419 | 92.652 ± 0.161 |
| fryum | 92.682 ± 0.688 | 93.132 ± 0.393 | 93.202 ± 0.106 | 93.746 ± 0.239 |
| pipe_fryum | 96.122 ± 0.193 | 96.926 ± 0.539 | 97.145 ± 0.431 | 96.898 ± 0.502 |
| Six-category macro | 94.028 ± 0.440 | 94.595 ± 0.394 | 94.809 ± 0.186 | 95.136 ± 0.104 |

### Random 25%

**Image AUROC (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 89.590 ± 1.602 | 90.767 ± 1.537 | 92.307 ± 1.576 | 92.980 ± 0.029 |
| capsules | 97.278 ± 1.069 | 97.622 ± 0.808 | 97.694 ± 0.499 | 98.078 ± 0.905 |
| cashew | 91.233 ± 0.152 | 91.713 ± 1.035 | 92.100 ± 2.085 | 93.813 ± 0.661 |
| chewinggum | 98.673 ± 0.271 | 98.720 ± 0.312 | 98.927 ± 0.182 | 98.967 ± 0.164 |
| fryum | 95.320 ± 1.119 | 96.700 ± 0.626 | 97.480 ± 0.798 | 97.967 ± 1.093 |
| pipe_fryum | 92.660 ± 2.400 | 93.560 ± 1.953 | 96.573 ± 1.538 | 96.847 ± 1.635 |
| Six-category macro | 94.126 ± 0.675 | 94.847 ± 0.473 | 95.847 ± 0.482 | 96.442 ± 0.592 |

**Image AP (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 91.059 ± 1.596 | 91.793 ± 1.418 | 93.323 ± 1.452 | 93.941 ± 0.292 |
| capsules | 98.467 ± 0.570 | 98.578 ± 0.516 | 98.644 ± 0.293 | 98.928 ± 0.473 |
| cashew | 95.881 ± 0.094 | 96.158 ± 0.476 | 96.247 ± 0.933 | 97.066 ± 0.256 |
| chewinggum | 99.401 ± 0.086 | 99.415 ± 0.118 | 99.518 ± 0.104 | 99.548 ± 0.061 |
| fryum | 97.966 ± 0.470 | 98.568 ± 0.238 | 98.881 ± 0.361 | 99.084 ± 0.477 |
| pipe_fryum | 96.094 ± 1.457 | 96.598 ± 1.155 | 98.253 ± 0.795 | 98.243 ± 0.968 |
| Six-category macro | 96.478 ± 0.502 | 96.852 ± 0.361 | 97.478 ± 0.287 | 97.802 ± 0.348 |

**Native pixel AUROC (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 97.693 ± 0.122 | 97.973 ± 0.091 | 98.133 ± 0.032 | 98.224 ± 0.088 |
| capsules | 94.219 ± 0.274 | 94.511 ± 0.133 | 94.977 ± 0.161 | 95.218 ± 0.077 |
| cashew | 98.182 ± 0.333 | 98.794 ± 0.216 | 99.061 ± 0.063 | 99.210 ± 0.029 |
| chewinggum | 99.554 ± 0.033 | 99.525 ± 0.012 | 99.554 ± 0.023 | 99.550 ± 0.022 |
| fryum | 95.280 ± 0.042 | 95.826 ± 0.172 | 96.257 ± 0.229 | 96.685 ± 0.037 |
| pipe_fryum | 98.947 ± 0.039 | 98.924 ± 0.135 | 99.057 ± 0.046 | 99.145 ± 0.025 |
| Six-category macro | 97.313 ± 0.083 | 97.592 ± 0.047 | 97.840 ± 0.047 | 98.005 ± 0.007 |

### Grouped coverage 25%

**Image AUROC (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 90.610 ± 2.122 | 92.040 ± 0.744 | 92.783 ± 0.721 | 93.630 ± 0.166 |
| capsules | 97.817 ± 0.768 | 97.700 ± 0.461 | 98.117 ± 0.578 | 98.244 ± 0.496 |
| cashew | 93.060 ± 0.781 | 93.187 ± 0.728 | 93.340 ± 1.430 | 94.947 ± 0.831 |
| chewinggum | 98.413 ± 0.489 | 98.473 ± 0.090 | 98.827 ± 0.164 | 98.780 ± 0.302 |
| fryum | 95.833 ± 1.281 | 96.760 ± 0.875 | 97.367 ± 0.646 | 98.053 ± 1.070 |
| pipe_fryum | 91.880 ± 2.351 | 92.980 ± 2.016 | 96.300 ± 1.486 | 96.193 ± 1.965 |
| Six-category macro | 94.602 ± 0.730 | 95.190 ± 0.415 | 96.122 ± 0.403 | 96.641 ± 0.572 |

**Image AP (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 91.930 ± 1.911 | 92.767 ± 0.280 | 93.774 ± 0.707 | 94.217 ± 0.331 |
| capsules | 98.793 ± 0.396 | 98.723 ± 0.238 | 98.912 ± 0.326 | 98.989 ± 0.298 |
| cashew | 96.800 ± 0.234 | 96.809 ± 0.349 | 96.650 ± 0.782 | 97.463 ± 0.400 |
| chewinggum | 99.289 ± 0.202 | 99.332 ± 0.044 | 99.481 ± 0.095 | 99.470 ± 0.118 |
| fryum | 98.207 ± 0.542 | 98.609 ± 0.361 | 98.832 ± 0.261 | 99.127 ± 0.448 |
| pipe_fryum | 95.640 ± 1.399 | 96.256 ± 1.239 | 98.017 ± 0.902 | 97.839 ± 1.153 |
| Six-category macro | 96.776 ± 0.560 | 97.083 ± 0.222 | 97.611 ± 0.254 | 97.851 ± 0.329 |

**Native pixel AUROC (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 97.831 ± 0.049 | 97.963 ± 0.017 | 98.029 ± 0.028 | 98.231 ± 0.065 |
| capsules | 94.605 ± 0.259 | 94.724 ± 0.115 | 95.229 ± 0.103 | 95.470 ± 0.074 |
| cashew | 98.642 ± 0.100 | 99.051 ± 0.115 | 99.182 ± 0.089 | 99.299 ± 0.019 |
| chewinggum | 99.484 ± 0.016 | 99.504 ± 0.018 | 99.520 ± 0.017 | 99.515 ± 0.029 |
| fryum | 96.213 ± 0.135 | 96.575 ± 0.182 | 96.882 ± 0.211 | 97.211 ± 0.015 |
| pipe_fryum | 98.981 ± 0.020 | 98.984 ± 0.125 | 99.117 ± 0.036 | 99.191 ± 0.018 |
| Six-category macro | 97.626 ± 0.073 | 97.800 ± 0.049 | 97.993 ± 0.037 | 98.153 ± 0.024 |

### Balanced 25% / FG target75%

**Image AUROC (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 90.117 ± 2.139 | 91.997 ± 0.954 | 92.743 ± 0.888 | 93.527 ± 0.380 |
| capsules | 97.839 ± 0.994 | 97.656 ± 0.641 | 97.989 ± 0.734 | 98.261 ± 0.629 |
| cashew | 93.153 ± 0.250 | 93.460 ± 0.156 | 93.473 ± 1.123 | 94.613 ± 0.718 |
| chewinggum | 98.407 ± 0.439 | 98.593 ± 0.204 | 98.940 ± 0.283 | 98.847 ± 0.377 |
| fryum | 96.053 ± 1.442 | 97.040 ± 0.675 | 97.387 ± 0.706 | 98.093 ± 0.907 |
| pipe_fryum | 92.087 ± 2.251 | 93.213 ± 1.821 | 96.260 ± 1.488 | 96.233 ± 1.938 |
| Six-category macro | 94.609 ± 0.735 | 95.326 ± 0.499 | 96.132 ± 0.482 | 96.596 ± 0.628 |

**Image AP (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 91.610 ± 1.918 | 92.875 ± 0.526 | 93.804 ± 0.723 | 94.275 ± 0.404 |
| capsules | 98.813 ± 0.517 | 98.661 ± 0.362 | 98.849 ± 0.404 | 99.002 ± 0.361 |
| cashew | 96.863 ± 0.145 | 96.956 ± 0.093 | 96.805 ± 0.575 | 97.341 ± 0.356 |
| chewinggum | 99.286 ± 0.166 | 99.368 ± 0.083 | 99.520 ± 0.128 | 99.495 ± 0.148 |
| fryum | 98.286 ± 0.611 | 98.710 ± 0.271 | 98.838 ± 0.299 | 99.141 ± 0.373 |
| pipe_fryum | 95.816 ± 1.362 | 96.454 ± 1.059 | 98.005 ± 0.877 | 97.853 ± 1.151 |
| Six-category macro | 96.779 ± 0.566 | 97.171 ± 0.259 | 97.637 ± 0.287 | 97.851 ± 0.362 |

**Native pixel AUROC (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 97.960 ± 0.042 | 98.079 ± 0.027 | 98.194 ± 0.028 | 98.304 ± 0.066 |
| capsules | 94.575 ± 0.312 | 94.742 ± 0.128 | 95.259 ± 0.121 | 95.513 ± 0.145 |
| cashew | 98.809 ± 0.058 | 99.108 ± 0.103 | 99.228 ± 0.066 | 99.325 ± 0.016 |
| chewinggum | 99.507 ± 0.014 | 99.516 ± 0.016 | 99.538 ± 0.007 | 99.534 ± 0.036 |
| fryum | 96.359 ± 0.103 | 96.662 ± 0.205 | 96.959 ± 0.170 | 97.249 ± 0.011 |
| pipe_fryum | 99.004 ± 0.031 | 98.988 ± 0.138 | 99.120 ± 0.039 | 99.185 ± 0.017 |
| Six-category macro | 97.702 ± 0.072 | 97.849 ± 0.065 | 98.050 ± 0.031 | 98.185 ± 0.034 |

**Native pixel AP (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 29.103 ± 1.430 | 29.714 ± 0.610 | 31.104 ± 0.417 | 30.907 ± 1.564 |
| capsules | 35.217 ± 2.823 | 36.423 ± 1.866 | 40.282 ± 0.887 | 42.204 ± 0.965 |
| cashew | 49.808 ± 1.105 | 54.873 ± 1.870 | 57.843 ± 1.118 | 60.386 ± 0.808 |
| chewinggum | 70.919 ± 2.718 | 71.994 ± 1.445 | 71.962 ± 1.290 | 68.022 ± 5.699 |
| fryum | 37.369 ± 0.782 | 39.187 ± 1.076 | 41.091 ± 1.288 | 43.023 ± 0.128 |
| pipe_fryum | 43.820 ± 1.164 | 42.513 ± 3.065 | 45.146 ± 1.001 | 47.071 ± 1.042 |
| Six-category macro | 44.373 ± 0.625 | 45.784 ± 1.089 | 47.905 ± 0.416 | 48.602 ± 1.014 |

**Native AUPRO@0.30 (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 95.610 ± 0.276 | 95.621 ± 0.093 | 95.928 ± 0.253 | 95.998 ± 0.160 |
| capsules | 93.139 ± 0.962 | 94.028 ± 0.766 | 94.674 ± 0.346 | 95.363 ± 0.410 |
| cashew | 94.662 ± 0.298 | 95.729 ± 0.731 | 95.194 ± 0.388 | 95.440 ± 0.098 |
| chewinggum | 91.294 ± 0.665 | 91.702 ± 0.390 | 92.393 ± 0.453 | 92.617 ± 0.125 |
| fryum | 92.682 ± 0.580 | 93.228 ± 0.427 | 93.227 ± 0.155 | 93.747 ± 0.161 |
| pipe_fryum | 96.052 ± 0.147 | 96.907 ± 0.539 | 97.110 ± 0.421 | 96.928 ± 0.433 |
| Six-category macro | 93.907 ± 0.400 | 94.536 ± 0.308 | 94.754 ± 0.176 | 95.015 ± 0.116 |

## All new methods: declared scope and complete-grid macros

All rows here use the required six categories and all three seeds. Shot0 is solely a directory marker for CAE’s128-normal extra-data regime. It is never an8-shot result. A “18/18” inference count does not establish completion of its native pixel metrics.

| Method | Regime | Inference grid | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SSIM | 1-shot | 18/18 | 60.968 ± 0.784 | 71.570 ± 0.124 | 60.597 ± 0.512 | 3.095 ± 0.147 | 36.825 ± 0.647 |
| SSIM | 8-shot | 18/18 | 63.687 ± 0.756 | 74.108 ± 0.601 | 61.038 ± 0.114 | 3.554 ± 0.249 | 38.364 ± 0.162 |
| ECC + RGB | 1-shot | 18/18 | 52.735 ± 3.186 | 67.624 ± 2.313 | 76.769 ± 0.208 | 11.288 ± 1.026 | 47.907 ± 0.534 |
| ECC + RGB | 8-shot | 18/18 | 61.155 ± 1.558 | 74.635 ± 1.327 | 77.932 ± 0.292 | 13.361 ± 0.424 | 51.337 ± 0.148 |
| ECC + SSIM | 1-shot | 18/18 | 56.282 ± 0.383 | 68.837 ± 0.719 | 61.553 ± 0.440 | 3.880 ± 0.139 | 37.819 ± 0.353 |
| ECC + SSIM | 8-shot | 18/18 | 63.211 ± 1.912 | 73.994 ± 1.299 | 61.249 ± 0.063 | 4.095 ± 0.062 | 39.411 ± 0.287 |
| A: two layers | 1-shot | 18/18 | 94.890 ± 0.474 | 96.675 ± 0.383 | 97.633 ± 0.063 | 43.894 ± 0.728 | 93.788 ± 0.237 |
| A: two layers | 8-shot | 18/18 | 96.866 ± 0.505 | 98.026 ± 0.273 | 98.223 ± 0.039 | 49.119 ± 1.232 | 95.298 ± 0.123 |
| B: foreground-only bank | 1-shot | 18/18 | 93.510 ± 0.599 | 96.157 ± 0.507 | 97.642 ± 0.063 | 42.751 ± 0.544 | 93.625 ± 0.458 |
| B: foreground-only bank | 8-shot | 18/18 | 96.426 ± 0.656 | 97.750 ± 0.350 | 98.151 ± 0.021 | 47.689 ± 0.948 | 94.954 ± 0.126 |
| A+E: two layers + balanced25% | 1-shot | 18/18 | 94.761 ± 0.379 | 96.569 ± 0.327 | 97.449 ± 0.062 | 43.630 ± 0.822 | 93.338 ± 0.318 |
| A+E: two layers + balanced25% | 8-shot | 18/18 | 96.792 ± 0.541 | 97.972 ± 0.278 | 98.107 ± 0.057 | 48.972 ± 1.318 | 94.969 ± 0.184 |
| C: synthetic logit head | 1-shot | 18/18 | 75.841 ± 2.502 | 85.573 ± 0.730 | 90.431 ± 0.362 | 35.864 ± 0.883 | 61.379 ± 4.004 |
| C: synthetic logit head | 8-shot | 18/18 | 76.116 ± 3.070 | 85.507 ± 1.914 | 92.384 ± 0.480 | 39.759 ± 2.749 | 57.372 ± 6.570 |
| CAE:128 normals,15 epochs | 128 normals | 18/18 | 77.222 ± 1.013 | 83.929 ± 1.575 | 70.642 ± 2.742 | 4.743 ± 0.913 | 52.790 ± 1.526 |
| Balanced10% | 8-shot | 18/18 | 96.551 ± 0.517 | 97.793 ± 0.294 | 98.040 ± 0.045 | 48.324 ± 1.128 | 94.637 ± 0.170 |
| Balanced50% | 8-shot | 18/18 | 96.604 ± 0.556 | 97.862 ± 0.319 | 98.195 ± 0.025 | 48.548 ± 0.966 | 95.094 ± 0.131 |
| FG target25% | 8-shot | 18/18 | 96.557 ± 0.506 | 97.803 ± 0.303 | 98.065 ± 0.035 | 48.569 ± 1.112 | 94.681 ± 0.179 |
| FG target50% | 8-shot | 18/18 | 96.615 ± 0.642 | 97.853 ± 0.364 | 98.160 ± 0.050 | 48.703 ± 1.062 | 95.009 ± 0.117 |
| FG target100% | 8-shot | 18/18 | 96.528 ± 0.619 | 97.798 ± 0.330 | 98.156 ± 0.033 | 47.731 ± 0.984 | 94.956 ± 0.162 |
| Global coverage25% | 1-shot | 18/18 | 94.747 ± 0.916 | 96.830 ± 0.672 | 97.652 ± 0.058 | 44.354 ± 0.634 | 93.931 ± 0.339 |

## New methods: every required category

### SSIM

| Category | Regime | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- |
| candle | 1-shot | 56.243 ± 3.038 | 56.165 ± 1.746 | 62.397 ± 0.307 | 0.253 ± 0.020 | 45.061 ± 3.378 |
| capsules | 1-shot | 62.778 ± 1.221 | 71.271 ± 1.140 | 69.141 ± 1.571 | 0.677 ± 0.047 | 33.330 ± 2.043 |
| cashew | 1-shot | 73.680 ± 2.559 | 83.706 ± 1.421 | 35.699 ± 0.429 | 0.797 ± 0.006 | 2.739 ± 0.934 |
| chewinggum | 1-shot | 56.847 ± 1.319 | 70.959 ± 2.010 | 34.909 ± 0.428 | 0.389 ± 0.003 | 8.674 ± 0.630 |
| fryum | 1-shot | 61.060 ± 1.632 | 73.871 ± 2.901 | 67.157 ± 1.446 | 5.809 ± 0.270 | 47.746 ± 0.420 |
| pipe_fryum | 1-shot | 55.200 ± 5.379 | 73.449 ± 3.424 | 94.278 ± 0.499 | 10.644 ± 1.115 | 83.400 ± 1.407 |
| candle | 8-shot | 71.643 ± 2.937 | 71.519 ± 1.203 | 62.695 ± 0.991 | 0.261 ± 0.023 | 53.404 ± 0.679 |
| capsules | 8-shot | 63.650 ± 6.302 | 71.875 ± 5.841 | 69.760 ± 0.438 | 0.682 ± 0.026 | 35.157 ± 1.175 |
| cashew | 8-shot | 76.177 ± 1.624 | 84.803 ± 1.946 | 34.961 ± 0.511 | 0.786 ± 0.006 | 1.812 ± 0.232 |
| chewinggum | 8-shot | 52.313 ± 3.774 | 68.235 ± 2.272 | 36.061 ± 0.018 | 0.397 ± 0.000 | 5.587 ± 0.165 |
| fryum | 8-shot | 68.727 ± 1.042 | 79.111 ± 0.175 | 67.524 ± 0.578 | 6.472 ± 0.245 | 48.589 ± 0.745 |
| pipe_fryum | 8-shot | 49.613 ± 9.318 | 69.105 ± 5.060 | 95.229 ± 0.423 | 12.725 ± 1.298 | 85.639 ± 1.302 |

### ECC + RGB

| Category | Regime | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- |
| candle | 1-shot | 38.020 ± 12.369 | 45.617 ± 9.580 | 78.656 ± 1.132 | 0.414 ± 0.025 | 56.750 ± 2.101 |
| capsules | 1-shot | 59.117 ± 0.879 | 71.609 ± 0.459 | 71.450 ± 1.961 | 0.739 ± 0.033 | 24.904 ± 2.234 |
| cashew | 1-shot | 54.220 ± 11.367 | 71.793 ± 5.836 | 77.344 ± 0.989 | 29.004 ± 4.604 | 39.624 ± 2.341 |
| chewinggum | 1-shot | 53.960 ± 14.172 | 71.505 ± 8.836 | 60.676 ± 0.216 | 1.366 ± 0.195 | 26.167 ± 1.077 |
| fryum | 1-shot | 60.267 ± 1.396 | 75.017 ± 1.633 | 75.669 ± 0.872 | 8.601 ± 0.338 | 55.451 ± 1.522 |
| pipe_fryum | 1-shot | 50.827 ± 8.173 | 70.203 ± 4.711 | 96.818 ± 0.116 | 27.605 ± 2.235 | 84.548 ± 0.511 |
| candle | 8-shot | 68.443 ± 6.500 | 70.548 ± 6.535 | 81.783 ± 0.320 | 0.565 ± 0.021 | 66.419 ± 2.230 |
| capsules | 8-shot | 65.922 ± 1.439 | 77.075 ± 1.524 | 75.535 ± 0.622 | 0.817 ± 0.015 | 29.790 ± 1.048 |
| cashew | 8-shot | 51.353 ± 8.114 | 71.273 ± 4.721 | 75.981 ± 0.412 | 35.322 ± 0.617 | 39.432 ± 3.878 |
| chewinggum | 8-shot | 61.447 ± 9.609 | 77.225 ± 5.408 | 61.565 ± 0.296 | 2.065 ± 0.070 | 26.890 ± 0.977 |
| fryum | 8-shot | 67.827 ± 4.996 | 80.729 ± 2.484 | 75.945 ± 0.587 | 11.914 ± 0.462 | 59.680 ± 1.631 |
| pipe_fryum | 8-shot | 51.940 ± 1.736 | 70.961 ± 1.091 | 96.785 ± 0.247 | 29.482 ± 2.433 | 85.812 ± 0.965 |

### ECC + SSIM

| Category | Regime | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- |
| candle | 1-shot | 38.253 ± 7.500 | 43.756 ± 1.645 | 64.903 ± 0.263 | 0.257 ± 0.003 | 49.932 ± 2.683 |
| capsules | 1-shot | 63.072 ± 3.297 | 73.416 ± 3.679 | 70.821 ± 1.695 | 0.720 ± 0.055 | 35.317 ± 1.670 |
| cashew | 1-shot | 67.950 ± 0.891 | 80.323 ± 0.765 | 34.934 ± 0.343 | 0.782 ± 0.004 | 1.765 ± 0.220 |
| chewinggum | 1-shot | 52.833 ± 1.231 | 70.115 ± 1.267 | 37.852 ± 0.294 | 0.407 ± 0.002 | 3.935 ± 0.535 |
| fryum | 1-shot | 58.020 ± 3.122 | 71.487 ± 2.474 | 65.099 ± 1.071 | 5.699 ± 0.286 | 47.479 ± 1.365 |
| pipe_fryum | 1-shot | 57.563 ± 2.586 | 73.925 ± 0.912 | 95.707 ± 0.256 | 15.414 ± 0.840 | 88.483 ± 0.401 |
| candle | 8-shot | 70.740 ± 5.423 | 70.921 ± 6.181 | 65.419 ± 0.585 | 0.311 ± 0.009 | 59.497 ± 1.299 |
| capsules | 8-shot | 63.467 ± 4.936 | 72.257 ± 2.844 | 70.900 ± 0.636 | 0.692 ± 0.029 | 35.952 ± 1.054 |
| cashew | 8-shot | 71.953 ± 3.642 | 82.455 ± 1.790 | 34.489 ± 0.069 | 0.776 ± 0.001 | 1.675 ± 0.393 |
| chewinggum | 8-shot | 51.160 ± 4.727 | 69.061 ± 3.144 | 37.886 ± 0.110 | 0.408 ± 0.001 | 3.673 ± 0.159 |
| fryum | 8-shot | 69.500 ± 0.382 | 79.261 ± 2.447 | 62.791 ± 0.160 | 6.040 ± 0.118 | 46.727 ± 1.688 |
| pipe_fryum | 8-shot | 52.447 ± 4.180 | 70.009 ± 2.607 | 96.013 ± 0.102 | 16.344 ± 0.481 | 88.940 ± 0.590 |

### A: two layers

| Category | Regime | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- |
| candle | 1-shot | 89.277 ± 2.450 | 90.141 ± 3.082 | 98.313 ± 0.024 | 28.871 ± 0.837 | 95.839 ± 0.071 |
| capsules | 1-shot | 96.528 ± 1.204 | 97.983 ± 0.700 | 93.195 ± 0.340 | 28.305 ± 2.162 | 91.756 ± 0.607 |
| cashew | 1-shot | 93.120 ± 1.204 | 96.643 ± 0.608 | 98.708 ± 0.096 | 48.555 ± 1.429 | 94.469 ± 0.401 |
| chewinggum | 1-shot | 98.793 ± 0.241 | 99.459 ± 0.100 | 99.573 ± 0.007 | 67.354 ± 1.406 | 90.655 ± 1.064 |
| fryum | 1-shot | 96.920 ± 0.979 | 98.627 ± 0.425 | 96.834 ± 0.066 | 40.995 ± 0.177 | 93.512 ± 0.292 |
| pipe_fryum | 1-shot | 94.700 ± 1.250 | 97.199 ± 0.818 | 99.173 ± 0.048 | 49.288 ± 2.556 | 96.498 ± 0.127 |
| candle | 8-shot | 93.833 ± 0.274 | 94.515 ± 0.129 | 98.558 ± 0.059 | 30.073 ± 1.392 | 96.354 ± 0.065 |
| capsules | 8-shot | 97.944 ± 0.817 | 98.807 ± 0.455 | 94.940 ± 0.196 | 39.541 ± 1.660 | 94.987 ± 0.342 |
| cashew | 8-shot | 94.633 ± 1.079 | 97.419 ± 0.486 | 99.282 ± 0.025 | 58.806 ± 0.352 | 95.647 ± 0.265 |
| chewinggum | 8-shot | 98.847 ± 0.241 | 99.488 ± 0.104 | 99.606 ± 0.033 | 66.124 ± 6.570 | 93.012 ± 0.172 |
| fryum | 8-shot | 98.480 ± 0.471 | 99.303 ± 0.208 | 97.622 ± 0.016 | 46.958 ± 0.127 | 94.554 ± 0.263 |
| pipe_fryum | 8-shot | 97.460 ± 1.049 | 98.622 ± 0.599 | 99.334 ± 0.018 | 53.212 ± 1.134 | 97.231 ± 0.353 |

### B: foreground-only bank

| Category | Regime | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- |
| candle | 1-shot | 89.473 ± 2.637 | 91.049 ± 2.241 | 98.090 ± 0.055 | 28.506 ± 0.967 | 95.752 ± 0.131 |
| capsules | 1-shot | 96.356 ± 1.041 | 97.950 ± 0.586 | 94.368 ± 0.282 | 29.360 ± 2.104 | 92.309 ± 0.846 |
| cashew | 1-shot | 92.560 ± 0.711 | 96.546 ± 0.440 | 98.727 ± 0.054 | 48.605 ± 1.217 | 94.508 ± 0.293 |
| chewinggum | 1-shot | 98.327 ± 0.519 | 99.249 ± 0.211 | 99.510 ± 0.026 | 70.618 ± 3.003 | 90.801 ± 0.766 |
| fryum | 1-shot | 91.993 ± 2.209 | 96.174 ± 1.439 | 96.156 ± 0.110 | 35.842 ± 0.461 | 92.355 ± 0.639 |
| pipe_fryum | 1-shot | 92.353 ± 2.343 | 95.974 ± 1.436 | 98.997 ± 0.032 | 43.576 ± 1.311 | 96.023 ± 0.180 |
| candle | 8-shot | 93.180 ± 0.222 | 93.975 ± 0.140 | 98.371 ± 0.089 | 30.207 ± 1.846 | 96.216 ± 0.142 |
| capsules | 8-shot | 97.689 ± 0.770 | 98.697 ± 0.455 | 95.369 ± 0.116 | 38.763 ± 1.064 | 95.122 ± 0.470 |
| cashew | 8-shot | 94.793 ± 0.790 | 97.435 ± 0.351 | 99.303 ± 0.016 | 59.896 ± 0.798 | 95.488 ± 0.137 |
| chewinggum | 8-shot | 98.767 ± 0.313 | 99.460 ± 0.122 | 99.542 ± 0.032 | 68.118 ± 5.529 | 92.436 ± 0.174 |
| fryum | 8-shot | 97.580 ± 0.729 | 98.899 ± 0.316 | 97.135 ± 0.015 | 42.229 ± 0.232 | 93.585 ± 0.249 |
| pipe_fryum | 8-shot | 96.547 ± 1.810 | 98.033 ± 1.067 | 99.185 ± 0.018 | 46.922 ± 1.112 | 96.878 ± 0.503 |

### A+E: two layers + balanced25%

| Category | Regime | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- |
| candle | 1-shot | 89.307 ± 2.457 | 90.002 ± 3.086 | 98.015 ± 0.088 | 28.739 ± 0.790 | 95.187 ± 0.234 |
| capsules | 1-shot | 96.244 ± 0.987 | 97.774 ± 0.610 | 92.601 ± 0.458 | 27.714 ± 2.648 | 90.721 ± 0.930 |
| cashew | 1-shot | 92.787 ± 1.529 | 96.457 ± 0.785 | 98.673 ± 0.112 | 48.389 ± 1.617 | 93.964 ± 0.460 |
| chewinggum | 1-shot | 98.587 ± 0.296 | 99.376 ± 0.125 | 99.534 ± 0.016 | 67.099 ± 1.313 | 90.357 ± 1.179 |
| fryum | 1-shot | 96.967 ± 1.212 | 98.644 ± 0.530 | 96.709 ± 0.049 | 40.549 ± 0.058 | 93.358 ± 0.314 |
| pipe_fryum | 1-shot | 94.673 ± 1.342 | 97.163 ± 0.885 | 99.164 ± 0.037 | 49.287 ± 2.401 | 96.439 ± 0.144 |
| candle | 8-shot | 93.567 ± 0.149 | 94.237 ± 0.049 | 98.423 ± 0.061 | 29.926 ± 1.260 | 96.044 ± 0.069 |
| capsules | 8-shot | 98.044 ± 0.827 | 98.868 ± 0.444 | 94.421 ± 0.317 | 38.683 ± 2.176 | 93.811 ± 0.656 |
| cashew | 8-shot | 94.387 ± 1.389 | 97.326 ± 0.635 | 99.278 ± 0.029 | 58.973 ± 0.328 | 95.445 ± 0.437 |
| chewinggum | 8-shot | 98.787 ± 0.250 | 99.461 ± 0.105 | 99.587 ± 0.038 | 66.152 ± 6.758 | 92.745 ± 0.162 |
| fryum | 8-shot | 98.587 ± 0.426 | 99.355 ± 0.191 | 97.599 ± 0.016 | 46.860 ± 0.139 | 94.507 ± 0.092 |
| pipe_fryum | 8-shot | 97.380 ± 1.055 | 98.586 ± 0.602 | 99.333 ± 0.016 | 53.238 ± 1.081 | 97.264 ± 0.277 |

### C: synthetic logit head

| Category | Regime | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- |
| candle | 1-shot | 75.567 ± 10.248 | 78.477 ± 10.257 | 89.841 ± 3.379 | 13.891 ± 5.194 | 51.571 ± 26.245 |
| capsules | 1-shot | 84.750 ± 2.164 | 92.403 ± 0.905 | 96.250 ± 0.777 | 44.896 ± 5.394 | 82.782 ± 0.344 |
| cashew | 1-shot | 51.267 ± 11.196 | 71.224 ± 6.735 | 88.115 ± 7.667 | 32.991 ± 20.404 | 49.679 ± 20.712 |
| chewinggum | 1-shot | 86.233 ± 5.599 | 93.544 ± 2.660 | 97.209 ± 0.246 | 71.885 ± 4.353 | 68.470 ± 3.079 |
| fryum | 1-shot | 84.373 ± 6.050 | 92.347 ± 3.107 | 93.022 ± 1.454 | 38.712 ± 3.010 | 55.791 ± 9.471 |
| pipe_fryum | 1-shot | 72.853 ± 9.354 | 85.445 ± 4.735 | 78.149 ± 2.965 | 12.813 ± 7.730 | 59.979 ± 3.830 |
| candle | 8-shot | 63.090 ± 5.022 | 67.437 ± 5.799 | 88.621 ± 1.027 | 13.447 ± 8.152 | 41.702 ± 8.207 |
| capsules | 8-shot | 82.061 ± 2.189 | 90.787 ± 0.663 | 96.519 ± 1.409 | 49.468 ± 3.618 | 84.104 ± 3.336 |
| cashew | 8-shot | 67.587 ± 10.496 | 82.313 ± 6.977 | 94.513 ± 2.686 | 54.229 ± 9.899 | 47.025 ± 16.450 |
| chewinggum | 8-shot | 87.573 ± 5.469 | 94.423 ± 2.623 | 96.320 ± 1.354 | 64.569 ± 10.434 | 63.348 ± 5.375 |
| fryum | 8-shot | 81.760 ± 6.135 | 91.647 ± 2.787 | 90.932 ± 1.667 | 31.390 ± 3.294 | 43.228 ± 2.615 |
| pipe_fryum | 8-shot | 74.627 ± 6.206 | 86.435 ± 3.195 | 87.400 ± 3.718 | 25.453 ± 10.326 | 64.826 ± 11.563 |

### CAE:128 normals,15 epochs

| Category | Regime | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- |
| candle | 128 normals | 61.250 ± 13.835 | 60.927 ± 13.036 | 74.108 ± 1.486 | 0.671 ± 0.090 | 53.503 ± 3.968 |
| capsules | 128 normals | 79.094 ± 3.754 | 83.678 ± 1.284 | 86.477 ± 0.492 | 1.569 ± 0.026 | 55.656 ± 0.959 |
| cashew | 128 normals | 94.793 ± 1.523 | 96.549 ± 0.633 | 40.998 ± 7.173 | 2.344 ± 0.558 | 32.171 ± 4.786 |
| chewinggum | 128 normals | 74.087 ± 6.590 | 85.749 ± 3.523 | 60.002 ± 1.010 | 1.586 ± 0.408 | 27.265 ± 1.122 |
| fryum | 128 normals | 81.287 ± 5.819 | 91.386 ± 2.951 | 74.016 ± 3.738 | 9.760 ± 1.091 | 69.998 ± 0.632 |
| pipe_fryum | 128 normals | 72.820 ± 9.724 | 85.288 ± 5.837 | 88.251 ± 9.067 | 12.528 ± 4.454 | 78.147 ± 8.296 |

### Balanced10%

| Category | Regime | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- |
| candle | 8-shot | 93.693 ± 0.221 | 94.244 ± 0.427 | 97.972 ± 0.141 | 30.753 ± 1.385 | 95.383 ± 0.255 |
| capsules | 8-shot | 98.317 ± 0.595 | 99.046 ± 0.306 | 95.190 ± 0.154 | 41.914 ± 0.761 | 94.703 ± 0.349 |
| cashew | 8-shot | 94.167 ± 0.718 | 96.988 ± 0.376 | 99.259 ± 0.019 | 60.175 ± 0.414 | 94.976 ± 0.376 |
| chewinggum | 8-shot | 98.793 ± 0.313 | 99.468 ± 0.129 | 99.506 ± 0.035 | 67.479 ± 5.975 | 92.189 ± 0.234 |
| fryum | 8-shot | 98.173 ± 0.859 | 99.171 ± 0.355 | 97.138 ± 0.014 | 42.630 ± 0.381 | 93.734 ± 0.181 |
| pipe_fryum | 8-shot | 96.160 ± 1.579 | 97.840 ± 0.950 | 99.175 ± 0.026 | 46.991 ± 1.109 | 96.835 ± 0.411 |

### Balanced50%

| Category | Regime | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- |
| candle | 8-shot | 93.450 ± 0.216 | 94.254 ± 0.251 | 98.371 ± 0.087 | 30.851 ± 1.547 | 96.234 ± 0.123 |
| capsules | 8-shot | 98.161 ± 0.675 | 98.936 ± 0.400 | 95.535 ± 0.115 | 42.296 ± 0.770 | 95.470 ± 0.481 |
| cashew | 8-shot | 94.580 ± 0.589 | 97.333 ± 0.274 | 99.321 ± 0.014 | 60.184 ± 0.709 | 95.629 ± 0.116 |
| chewinggum | 8-shot | 98.847 ± 0.245 | 99.498 ± 0.103 | 99.548 ± 0.031 | 68.134 ± 5.490 | 92.607 ± 0.166 |
| fryum | 8-shot | 98.107 ± 0.852 | 99.151 ± 0.343 | 97.205 ± 0.008 | 42.845 ± 0.163 | 93.729 ± 0.242 |
| pipe_fryum | 8-shot | 96.480 ± 1.748 | 98.002 ± 1.033 | 99.188 ± 0.017 | 46.981 ± 1.077 | 96.894 ± 0.503 |

### FG target25%

| Category | Regime | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- |
| candle | 8-shot | 93.487 ± 0.351 | 94.150 ± 0.520 | 97.919 ± 0.130 | 30.669 ± 1.197 | 95.293 ± 0.219 |
| capsules | 8-shot | 98.567 ± 0.530 | 99.194 ± 0.287 | 95.420 ± 0.089 | 43.368 ± 0.868 | 95.018 ± 0.319 |
| cashew | 8-shot | 94.153 ± 0.025 | 96.988 ± 0.194 | 99.250 ± 0.016 | 60.180 ± 0.174 | 94.858 ± 0.447 |
| chewinggum | 8-shot | 98.873 ± 0.288 | 99.503 ± 0.130 | 99.505 ± 0.029 | 67.461 ± 5.941 | 92.302 ± 0.071 |
| fryum | 8-shot | 98.167 ± 0.727 | 99.170 ± 0.306 | 97.128 ± 0.024 | 42.708 ± 0.402 | 93.723 ± 0.182 |
| pipe_fryum | 8-shot | 96.093 ± 1.643 | 97.814 ± 0.980 | 99.168 ± 0.021 | 47.026 ± 1.226 | 96.893 ± 0.449 |

### FG target50%

| Category | Regime | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- |
| candle | 8-shot | 93.583 ± 0.546 | 94.267 ± 0.523 | 98.174 ± 0.119 | 31.021 ± 1.518 | 95.746 ± 0.168 |
| capsules | 8-shot | 98.461 ± 0.527 | 99.108 ± 0.316 | 95.501 ± 0.171 | 42.627 ± 1.042 | 95.622 ± 0.266 |
| cashew | 8-shot | 94.700 ± 0.594 | 97.334 ± 0.275 | 99.316 ± 0.016 | 60.444 ± 0.812 | 95.352 ± 0.127 |
| chewinggum | 8-shot | 98.820 ± 0.331 | 99.484 ± 0.136 | 99.525 ± 0.036 | 67.876 ± 5.768 | 92.670 ± 0.249 |
| fryum | 8-shot | 98.087 ± 0.925 | 99.142 ± 0.375 | 97.258 ± 0.018 | 43.146 ± 0.266 | 93.777 ± 0.203 |
| pipe_fryum | 8-shot | 96.040 ± 2.091 | 97.785 ± 1.211 | 99.183 ± 0.020 | 47.106 ± 0.988 | 96.889 ± 0.459 |

### FG target100%

| Category | Regime | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- |
| candle | 8-shot | 93.330 ± 0.163 | 94.032 ± 0.148 | 98.329 ± 0.088 | 30.209 ± 1.839 | 96.183 ± 0.199 |
| capsules | 8-shot | 97.772 ± 0.720 | 98.759 ± 0.414 | 95.412 ± 0.152 | 38.776 ± 1.150 | 94.981 ± 0.628 |
| cashew | 8-shot | 94.880 ± 0.822 | 97.475 ± 0.372 | 99.309 ± 0.017 | 59.999 ± 0.740 | 95.458 ± 0.146 |
| chewinggum | 8-shot | 98.767 ± 0.313 | 99.460 ± 0.121 | 99.537 ± 0.033 | 68.097 ± 5.611 | 92.554 ± 0.073 |
| fryum | 8-shot | 97.913 ± 0.745 | 99.053 ± 0.327 | 97.162 ± 0.012 | 42.386 ± 0.231 | 93.632 ± 0.252 |
| pipe_fryum | 8-shot | 96.507 ± 1.833 | 98.006 ± 1.085 | 99.184 ± 0.018 | 46.919 ± 1.090 | 96.929 ± 0.456 |

### Global coverage25%

| Category | Regime | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- |
| candle | 1-shot | 90.250 ± 2.213 | 91.577 ± 2.151 | 97.774 ± 0.053 | 28.659 ± 1.347 | 95.342 ± 0.296 |
| capsules | 1-shot | 97.967 ± 0.579 | 98.862 ± 0.314 | 94.639 ± 0.143 | 36.207 ± 2.780 | 93.674 ± 0.521 |
| cashew | 1-shot | 93.673 ± 0.581 | 97.095 ± 0.256 | 98.696 ± 0.103 | 49.418 ± 1.654 | 94.579 ± 0.170 |
| chewinggum | 1-shot | 98.447 ± 0.462 | 99.306 ± 0.184 | 99.487 ± 0.025 | 70.548 ± 2.533 | 91.465 ± 0.412 |
| fryum | 1-shot | 95.953 ± 1.252 | 98.251 ± 0.548 | 96.326 ± 0.207 | 37.605 ± 1.262 | 92.438 ± 0.795 |
| pipe_fryum | 1-shot | 92.193 ± 2.346 | 95.886 ± 1.416 | 98.993 ± 0.033 | 43.689 ± 1.293 | 96.085 ± 0.201 |

## Paired seed differences against fixed controls

Values are variant minus control, in percentage points. Within each seed, the six matched category differences are averaged; the table reports the mean and population SD of those three paired differences. Positive means higher ranking/localization score, not statistical significance. A missing paired category/seed invalidates the entire metric cell. No best seed or test-selected control is substituted.

| Variant | Control | Shot | Image AUROC Δpp | Image AP Δpp | Native pixel AUROC Δpp | Native pixel AP Δpp | Native AUPRO@0.30 Δpp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A: two layers | Full DINO | 1 | +0.282 ± 0.365 | -0.091 ± 0.520 | -0.130 ± 0.006 | -0.456 ± 0.230 | -0.240 ± 0.221 |
| A: two layers | Full DINO | 8 | +0.251 ± 0.164 | +0.159 ± 0.093 | +0.016 ± 0.025 | +0.476 ± 0.718 | +0.162 ± 0.019 |
| B: foreground-only bank | Full DINO | 1 | -1.097 ± 0.543 | -0.609 ± 0.309 | -0.121 ± 0.003 | -1.599 ± 0.180 | -0.404 ± 0.041 |
| B: foreground-only bank | Full DINO | 8 | -0.190 ± 0.117 | -0.117 ± 0.049 | -0.057 ± 0.005 | -0.954 ± 0.041 | -0.182 ± 0.025 |
| A+E: two layers + balanced25% | Balanced 25% / FG target75% | 1 | +0.151 ± 0.356 | -0.210 ± 0.559 | -0.253 ± 0.030 | -0.743 ± 0.199 | -0.569 ± 0.087 |
| A+E: two layers + balanced25% | Balanced 25% / FG target75% | 8 | +0.196 ± 0.143 | +0.121 ± 0.120 | -0.078 ± 0.043 | +0.370 ± 0.794 | -0.046 ± 0.105 |
| A+E: two layers + balanced25% | A: two layers | 1 | -0.129 ± 0.096 | -0.106 ± 0.099 | -0.183 ± 0.016 | -0.265 ± 0.098 | -0.451 ± 0.168 |
| A+E: two layers + balanced25% | A: two layers | 8 | -0.074 ± 0.050 | -0.053 ± 0.034 | -0.117 ± 0.023 | -0.147 ± 0.126 | -0.328 ± 0.060 |
| C: synthetic logit head | Full DINO | 1 | -18.767 ± 2.951 | -11.193 ± 1.024 | -7.332 ± 0.359 | -8.486 ± 1.081 | -32.650 ± 3.596 |
| C: synthetic logit head | Full DINO | 8 | -20.499 ± 2.555 | -12.360 ± 1.705 | -5.824 ± 0.467 | -8.884 ± 1.913 | -37.764 ± 6.468 |
| SSIM | RGB template | 1 | +7.799 ± 1.268 | +3.089 ± 0.410 | -16.163 ± 0.416 | not scheduled | not scheduled |
| SSIM | RGB template | 8 | +2.887 ± 0.939 | -0.612 ± 0.397 | -16.479 ± 0.207 | -6.207 ± 0.159 | -12.090 ± 0.399 |
| ECC + RGB | RGB template | 1 | -0.434 ± 3.581 | -0.857 ± 2.827 | +0.009 ± 0.517 | not scheduled | not scheduled |
| ECC + RGB | RGB template | 8 | +0.355 ± 1.815 | -0.084 ± 1.435 | +0.415 ± 0.209 | +3.600 ± 0.668 | +0.882 ± 0.481 |
| ECC + SSIM | RGB template | 1 | +3.113 ± 0.887 | +0.356 ± 0.352 | -15.207 ± 0.355 | not scheduled | not scheduled |
| ECC + SSIM | RGB template | 8 | +2.411 ± 2.160 | -0.726 ± 1.317 | -16.268 ± 0.276 | -5.666 ± 0.292 | -11.044 ± 0.594 |
| ECC + SSIM | SSIM | 1 | -4.686 ± 0.403 | -2.733 ± 0.657 | +0.956 ± 0.105 | +0.785 ± 0.164 | +0.993 ± 0.733 |
| ECC + SSIM | SSIM | 8 | -0.476 ± 1.249 | -0.114 ± 1.256 | +0.211 ± 0.072 | +0.542 ± 0.304 | +1.046 ± 0.412 |
| Balanced10% | Full DINO | 8 | -0.065 ± 0.153 | -0.074 ± 0.062 | -0.168 ± 0.027 | -0.320 ± 0.140 | -0.499 ± 0.085 |
| Balanced 25% / FG target75% | Full DINO | 8 | -0.020 ± 0.107 | -0.016 ± 0.053 | -0.023 ± 0.014 | -0.041 ± 0.055 | -0.120 ± 0.059 |
| Balanced50% | Full DINO | 8 | -0.012 ± 0.014 | -0.005 ± 0.006 | -0.013 ± 0.005 | -0.095 ± 0.024 | -0.042 ± 0.031 |
| FG target25% | Balanced 25% / FG target75% | 8 | -0.039 ± 0.146 | -0.048 ± 0.069 | -0.120 ± 0.010 | -0.033 ± 0.099 | -0.334 ± 0.087 |
| FG target50% | Balanced 25% / FG target75% | 8 | +0.019 ± 0.030 | +0.002 ± 0.011 | -0.025 ± 0.020 | +0.101 ± 0.054 | -0.006 ± 0.006 |
| FG target100% | Balanced 25% / FG target75% | 8 | -0.068 ± 0.025 | -0.054 ± 0.032 | -0.029 ± 0.008 | -0.871 ± 0.050 | -0.059 ± 0.095 |
| Global coverage25% | Grouped coverage 25% | 1 | +0.145 ± 0.195 | +0.053 ± 0.118 | +0.027 ± 0.040 | not scheduled | not scheduled |

## Optional all-twelve-category protocol

The same full and balanced methods use all four shots and three seeds. This table includes the original six categories and six additional categories; it is not a weighted merge of subsets. Every twelve-category macro requires all36 category/seed combinations.

| Method | Shot | Inference grid | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP | Native AUPRO@0.30 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full DINO | 1 | 36/36 | 88.246 ± 0.327 | 89.336 ± 0.123 | 97.508 ± 0.023 | 36.647 ± 0.346 | 91.388 ± 0.101 |
| Full DINO | 2 | 36/36 | 90.576 ± 0.702 | 91.371 ± 0.633 | 97.750 ± 0.047 | 38.782 ± 0.502 | 92.261 ± 0.115 |
| Full DINO | 4 | 36/36 | 92.152 ± 0.615 | 92.967 ± 0.605 | 97.937 ± 0.039 | 40.769 ± 0.111 | 92.841 ± 0.070 |
| Full DINO | 8 | 36/36 | 92.953 ± 0.497 | 93.737 ± 0.223 | 98.097 ± 0.019 | 41.664 ± 0.678 | 93.464 ± 0.047 |
| Balanced 25% / FG target75% | 1 | 36/36 | 88.011 ± 0.298 | 89.097 ± 0.117 | 97.397 ± 0.008 | 36.455 ± 0.204 | 91.055 ± 0.156 |
| Balanced 25% / FG target75% | 2 | 36/36 | 90.422 ± 0.721 | 91.199 ± 0.608 | 97.674 ± 0.027 | 38.676 ± 0.489 | 92.029 ± 0.043 |
| Balanced 25% / FG target75% | 4 | 36/36 | 92.014 ± 0.711 | 92.744 ± 0.644 | 97.869 ± 0.043 | 40.738 ± 0.157 | 92.706 ± 0.063 |
| Balanced 25% / FG target75% | 8 | 36/36 | 92.867 ± 0.506 | 93.596 ± 0.244 | 98.054 ± 0.019 | 41.576 ± 0.662 | 93.308 ± 0.010 |

### Full DINO: all12 categories

**Image AUROC (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 90.010 ± 2.555 | 91.917 ± 0.967 | 92.797 ± 0.850 | 93.473 ± 0.285 |
| capsules | 97.694 ± 0.831 | 97.756 ± 0.574 | 98.061 ± 0.623 | 98.128 ± 0.719 |
| cashew | 93.573 ± 0.480 | 93.420 ± 0.156 | 93.307 ± 1.099 | 94.620 ± 0.611 |
| chewinggum | 98.500 ± 0.412 | 98.573 ± 0.198 | 98.953 ± 0.175 | 98.873 ± 0.269 |
| fryum | 95.727 ± 1.330 | 97.013 ± 0.760 | 97.413 ± 0.821 | 98.107 ± 0.852 |
| macaroni1 | 82.990 ± 1.610 | 85.240 ± 1.480 | 86.363 ± 0.332 | 87.417 ± 1.152 |
| macaroni2 | 64.740 ± 2.532 | 69.993 ± 8.010 | 75.683 ± 4.539 | 75.480 ± 0.747 |
| pcb1 | 85.377 ± 1.225 | 89.247 ± 1.789 | 91.240 ± 1.343 | 92.917 ± 0.221 |
| pcb2 | 81.123 ± 3.244 | 84.397 ± 1.976 | 86.333 ± 1.644 | 88.180 ± 0.691 |
| pcb3 | 80.977 ± 4.324 | 89.419 ± 1.494 | 91.251 ± 0.996 | 92.970 ± 0.084 |
| pcb4 | 96.102 ± 0.324 | 96.670 ± 0.065 | 98.043 ± 0.729 | 98.772 ± 0.416 |
| pipe_fryum | 92.140 ± 2.274 | 93.273 ± 1.849 | 96.380 ± 1.275 | 96.493 ± 1.734 |

**Image AP (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 91.507 ± 2.173 | 92.793 ± 0.644 | 93.876 ± 0.709 | 94.277 ± 0.274 |
| capsules | 98.716 ± 0.439 | 98.697 ± 0.324 | 98.869 ± 0.357 | 98.912 ± 0.428 |
| cashew | 97.048 ± 0.165 | 96.911 ± 0.063 | 96.721 ± 0.576 | 97.348 ± 0.293 |
| chewinggum | 99.325 ± 0.159 | 99.362 ± 0.082 | 99.530 ± 0.087 | 99.507 ± 0.112 |
| fryum | 98.164 ± 0.552 | 98.713 ± 0.303 | 98.858 ± 0.341 | 99.151 ± 0.343 |
| macaroni1 | 84.343 ± 1.695 | 86.040 ± 1.507 | 87.572 ± 0.617 | 88.244 ± 0.793 |
| macaroni2 | 61.830 ± 0.354 | 66.509 ± 5.611 | 74.056 ± 3.638 | 74.269 ± 0.800 |
| pcb1 | 86.279 ± 1.162 | 89.809 ± 1.971 | 91.573 ± 1.542 | 93.607 ± 0.434 |
| pcb2 | 81.536 ± 3.241 | 86.265 ± 1.333 | 88.043 ± 1.887 | 90.181 ± 0.755 |
| pcb3 | 83.338 ± 3.307 | 90.413 ± 1.293 | 91.576 ± 0.988 | 93.074 ± 0.049 |
| pcb4 | 94.111 ± 0.188 | 94.463 ± 0.347 | 96.855 ± 1.431 | 98.270 ± 0.770 |
| pipe_fryum | 95.838 ± 1.376 | 96.481 ± 1.099 | 98.070 ± 0.772 | 98.008 ± 1.027 |

**Native pixel AUROC (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 98.125 ± 0.052 | 98.267 ± 0.032 | 98.363 ± 0.013 | 98.385 ± 0.085 |
| capsules | 94.783 ± 0.236 | 94.994 ± 0.161 | 95.366 ± 0.097 | 95.590 ± 0.096 |
| cashew | 98.808 ± 0.084 | 99.115 ± 0.103 | 99.228 ± 0.063 | 99.323 ± 0.015 |
| chewinggum | 99.529 ± 0.014 | 99.536 ± 0.021 | 99.554 ± 0.010 | 99.548 ± 0.031 |
| fryum | 96.322 ± 0.136 | 96.646 ± 0.176 | 96.925 ± 0.161 | 97.212 ± 0.009 |
| macaroni1 | 99.037 ± 0.094 | 99.259 ± 0.078 | 99.387 ± 0.027 | 99.485 ± 0.054 |
| macaroni2 | 97.659 ± 0.291 | 98.151 ± 0.156 | 98.388 ± 0.093 | 98.769 ± 0.090 |
| pcb1 | 99.047 ± 0.034 | 99.132 ± 0.012 | 99.186 ± 0.017 | 99.234 ± 0.004 |
| pcb2 | 95.411 ± 0.312 | 95.639 ± 0.223 | 95.860 ± 0.024 | 96.018 ± 0.076 |
| pcb3 | 96.366 ± 0.081 | 96.760 ± 0.061 | 96.924 ± 0.110 | 97.133 ± 0.014 |
| pcb4 | 95.998 ± 0.150 | 96.514 ± 0.292 | 96.944 ± 0.173 | 97.275 ± 0.036 |
| pipe_fryum | 99.009 ± 0.030 | 98.990 ± 0.135 | 99.124 ± 0.038 | 99.188 ± 0.017 |

**Native pixel AP (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 28.864 ± 1.100 | 29.541 ± 0.616 | 31.029 ± 0.283 | 30.927 ± 1.555 |
| capsules | 35.532 ± 2.654 | 37.243 ± 1.664 | 40.729 ± 0.391 | 42.719 ± 0.745 |
| cashew | 49.692 ± 1.527 | 54.939 ± 1.903 | 57.711 ± 0.990 | 60.219 ± 0.709 |
| chewinggum | 70.873 ± 2.804 | 71.845 ± 1.368 | 71.950 ± 1.301 | 68.132 ± 5.488 |
| fryum | 37.334 ± 0.821 | 39.124 ± 0.986 | 40.993 ± 1.260 | 42.881 ± 0.166 |
| macaroni1 | 21.716 ± 2.005 | 21.881 ± 0.542 | 22.673 ± 0.411 | 23.524 ± 1.160 |
| macaroni2 | 9.268 ± 0.202 | 10.237 ± 0.476 | 12.937 ± 1.087 | 13.563 ± 0.778 |
| pcb1 | 75.631 ± 0.810 | 78.588 ± 1.993 | 79.957 ± 1.076 | 80.462 ± 0.921 |
| pcb2 | 18.609 ± 2.039 | 21.940 ± 0.883 | 23.924 ± 1.187 | 25.892 ± 0.715 |
| pcb3 | 31.256 ± 3.086 | 38.305 ± 1.855 | 38.641 ± 0.600 | 38.911 ± 1.756 |
| pcb4 | 17.187 ± 1.360 | 19.243 ± 1.837 | 23.515 ± 1.077 | 25.754 ± 1.468 |
| pipe_fryum | 43.806 ± 1.162 | 42.494 ± 3.070 | 45.174 ± 1.055 | 46.983 ± 1.078 |

**Native AUPRO@0.30 (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 95.832 ± 0.126 | 95.769 ± 0.183 | 95.978 ± 0.139 | 96.235 ± 0.133 |
| capsules | 93.243 ± 0.861 | 94.002 ± 0.740 | 94.867 ± 0.501 | 95.625 ± 0.380 |
| cashew | 94.875 ± 0.279 | 95.834 ± 0.690 | 95.332 ± 0.455 | 95.657 ± 0.116 |
| chewinggum | 91.417 ± 0.823 | 91.905 ± 0.592 | 92.327 ± 0.419 | 92.652 ± 0.161 |
| fryum | 92.682 ± 0.688 | 93.132 ± 0.393 | 93.202 ± 0.106 | 93.746 ± 0.239 |
| macaroni1 | 95.820 ± 0.238 | 96.563 ± 0.258 | 96.883 ± 0.218 | 97.282 ± 0.209 |
| macaroni2 | 89.706 ± 0.397 | 91.246 ± 0.346 | 93.158 ± 0.614 | 94.594 ± 0.497 |
| pcb1 | 90.485 ± 1.116 | 91.608 ± 0.664 | 92.264 ± 0.358 | 93.143 ± 0.035 |
| pcb2 | 85.198 ± 1.651 | 85.943 ± 1.240 | 86.716 ± 0.206 | 87.434 ± 0.331 |
| pcb3 | 86.069 ± 0.748 | 87.471 ± 1.184 | 87.858 ± 1.237 | 88.864 ± 0.348 |
| pcb4 | 85.214 ± 0.633 | 86.728 ± 1.047 | 88.362 ± 0.760 | 89.432 ± 0.082 |
| pipe_fryum | 96.122 ± 0.193 | 96.926 ± 0.539 | 97.145 ± 0.431 | 96.898 ± 0.502 |

### Balanced 25% / FG target75%: all12 categories

**Image AUROC (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 90.117 ± 2.139 | 91.997 ± 0.954 | 92.743 ± 0.888 | 93.527 ± 0.380 |
| capsules | 97.839 ± 0.994 | 97.656 ± 0.641 | 97.989 ± 0.734 | 98.261 ± 0.629 |
| cashew | 93.153 ± 0.250 | 93.460 ± 0.156 | 93.473 ± 1.123 | 94.613 ± 0.718 |
| chewinggum | 98.407 ± 0.439 | 98.593 ± 0.204 | 98.940 ± 0.283 | 98.847 ± 0.377 |
| fryum | 96.053 ± 1.442 | 97.040 ± 0.675 | 97.387 ± 0.706 | 98.093 ± 0.907 |
| macaroni1 | 82.270 ± 2.179 | 84.800 ± 1.658 | 86.063 ± 0.210 | 87.493 ± 1.280 |
| macaroni2 | 65.223 ± 2.083 | 69.193 ± 7.404 | 74.397 ± 4.449 | 74.947 ± 0.550 |
| pcb1 | 85.547 ± 1.055 | 89.127 ± 1.599 | 91.273 ± 1.296 | 92.993 ± 0.125 |
| pcb2 | 80.647 ± 3.123 | 84.287 ± 1.593 | 86.043 ± 1.725 | 87.837 ± 0.619 |
| pcb3 | 78.637 ± 2.842 | 89.165 ± 1.326 | 91.541 ± 0.964 | 92.822 ± 0.133 |
| pcb4 | 96.149 ± 0.299 | 96.538 ± 0.117 | 98.059 ± 0.734 | 98.736 ± 0.410 |
| pipe_fryum | 92.087 ± 2.251 | 93.213 ± 1.821 | 96.260 ± 1.488 | 96.233 ± 1.938 |

**Image AP (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 91.610 ± 1.918 | 92.875 ± 0.526 | 93.804 ± 0.723 | 94.275 ± 0.404 |
| capsules | 98.813 ± 0.517 | 98.661 ± 0.362 | 98.849 ± 0.404 | 99.002 ± 0.361 |
| cashew | 96.863 ± 0.145 | 96.956 ± 0.093 | 96.805 ± 0.575 | 97.341 ± 0.356 |
| chewinggum | 99.286 ± 0.166 | 99.368 ± 0.083 | 99.520 ± 0.128 | 99.495 ± 0.148 |
| fryum | 98.286 ± 0.611 | 98.710 ± 0.271 | 98.838 ± 0.299 | 99.141 ± 0.373 |
| macaroni1 | 83.656 ± 2.163 | 85.738 ± 1.622 | 87.251 ± 0.509 | 88.120 ± 0.718 |
| macaroni2 | 61.809 ± 0.199 | 65.557 ± 5.024 | 71.801 ± 3.577 | 73.311 ± 0.625 |
| pcb1 | 86.428 ± 1.138 | 89.573 ± 1.597 | 91.593 ± 1.395 | 93.684 ± 0.217 |
| pcb2 | 81.173 ± 3.019 | 85.923 ± 1.182 | 87.824 ± 1.852 | 89.896 ± 0.708 |
| pcb3 | 81.268 ± 2.194 | 90.174 ± 1.163 | 91.776 ± 0.834 | 92.874 ± 0.100 |
| pcb4 | 94.159 ± 0.203 | 94.395 ± 0.182 | 96.859 ± 1.487 | 98.159 ± 0.773 |
| pipe_fryum | 95.816 ± 1.362 | 96.454 ± 1.059 | 98.005 ± 0.877 | 97.853 ± 1.151 |

**Native pixel AUROC (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 97.960 ± 0.042 | 98.079 ± 0.027 | 98.194 ± 0.028 | 98.304 ± 0.066 |
| capsules | 94.575 ± 0.312 | 94.742 ± 0.128 | 95.259 ± 0.121 | 95.513 ± 0.145 |
| cashew | 98.809 ± 0.058 | 99.108 ± 0.103 | 99.228 ± 0.066 | 99.325 ± 0.016 |
| chewinggum | 99.507 ± 0.014 | 99.516 ± 0.016 | 99.538 ± 0.007 | 99.534 ± 0.036 |
| fryum | 96.359 ± 0.103 | 96.662 ± 0.205 | 96.959 ± 0.170 | 97.249 ± 0.011 |
| macaroni1 | 98.800 ± 0.153 | 99.232 ± 0.182 | 99.360 ± 0.032 | 99.445 ± 0.043 |
| macaroni2 | 97.267 ± 0.397 | 97.869 ± 0.214 | 97.958 ± 0.180 | 98.549 ± 0.119 |
| pcb1 | 99.031 ± 0.040 | 99.125 ± 0.023 | 99.172 ± 0.019 | 99.224 ± 0.009 |
| pcb2 | 95.243 ± 0.311 | 95.526 ± 0.218 | 95.810 ± 0.054 | 95.955 ± 0.070 |
| pcb3 | 96.224 ± 0.012 | 96.664 ± 0.004 | 96.866 ± 0.069 | 97.071 ± 0.011 |
| pcb4 | 95.991 ± 0.040 | 96.576 ± 0.172 | 96.959 ± 0.138 | 97.297 ± 0.017 |
| pipe_fryum | 99.004 ± 0.031 | 98.988 ± 0.138 | 99.120 ± 0.039 | 99.185 ± 0.017 |

**Native pixel AP (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 29.103 ± 1.430 | 29.714 ± 0.610 | 31.104 ± 0.417 | 30.907 ± 1.564 |
| capsules | 35.217 ± 2.823 | 36.423 ± 1.866 | 40.282 ± 0.887 | 42.204 ± 0.965 |
| cashew | 49.808 ± 1.105 | 54.873 ± 1.870 | 57.843 ± 1.118 | 60.386 ± 0.808 |
| chewinggum | 70.919 ± 2.718 | 71.994 ± 1.445 | 71.962 ± 1.290 | 68.022 ± 5.699 |
| fryum | 37.369 ± 0.782 | 39.187 ± 1.076 | 41.091 ± 1.288 | 43.023 ± 0.128 |
| macaroni1 | 21.195 ± 2.196 | 21.916 ± 0.683 | 22.623 ± 0.382 | 23.293 ± 0.843 |
| macaroni2 | 8.741 ± 0.177 | 9.684 ± 0.598 | 12.305 ± 1.354 | 13.182 ± 0.575 |
| pcb1 | 75.851 ± 0.740 | 78.831 ± 1.905 | 80.113 ± 1.225 | 80.589 ± 0.885 |
| pcb2 | 18.216 ± 1.674 | 21.656 ± 0.587 | 23.894 ± 1.238 | 25.691 ± 0.703 |
| pcb3 | 29.969 ± 1.360 | 38.021 ± 1.597 | 38.858 ± 0.677 | 38.748 ± 1.924 |
| pcb4 | 17.253 ± 1.271 | 19.294 ± 1.568 | 23.641 ± 1.111 | 25.794 ± 1.968 |
| pipe_fryum | 43.820 ± 1.164 | 42.513 ± 3.065 | 45.146 ± 1.001 | 47.071 ± 1.042 |

**Native AUPRO@0.30 (%)**

| Category | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | --- | --- | --- | --- |
| candle | 95.610 ± 0.276 | 95.621 ± 0.093 | 95.928 ± 0.253 | 95.998 ± 0.160 |
| capsules | 93.139 ± 0.962 | 94.028 ± 0.766 | 94.674 ± 0.346 | 95.363 ± 0.410 |
| cashew | 94.662 ± 0.298 | 95.729 ± 0.731 | 95.194 ± 0.388 | 95.440 ± 0.098 |
| chewinggum | 91.294 ± 0.665 | 91.702 ± 0.390 | 92.393 ± 0.453 | 92.617 ± 0.125 |
| fryum | 92.682 ± 0.580 | 93.228 ± 0.427 | 93.227 ± 0.155 | 93.747 ± 0.161 |
| macaroni1 | 95.337 ± 0.437 | 96.203 ± 0.319 | 96.887 ± 0.130 | 97.332 ± 0.358 |
| macaroni2 | 88.447 ± 0.355 | 90.018 ± 0.651 | 92.351 ± 1.001 | 94.007 ± 0.492 |
| pcb1 | 90.567 ± 0.277 | 91.321 ± 0.811 | 91.941 ± 0.465 | 92.861 ± 0.143 |
| pcb2 | 84.299 ± 1.675 | 85.463 ± 1.238 | 86.417 ± 0.085 | 87.099 ± 0.333 |
| pcb3 | 85.166 ± 1.134 | 87.024 ± 0.633 | 87.918 ± 0.716 | 88.665 ± 0.370 |
| pcb4 | 85.405 ± 0.191 | 87.098 ± 0.584 | 88.436 ± 0.586 | 89.637 ± 0.249 |
| pipe_fryum | 96.052 ± 0.147 | 96.907 ± 0.539 | 97.110 ± 0.421 | 96.928 ± 0.433 |

## Controlled latency and independent process memory

Timing uses the six required categories, 8-shot seed 0, twenty calibration queries per category, one discarded warm-up round and three measured rounds. Latency mean and population SD are over three category-macro timing rounds, not three reference seeds. Build time includes fresh reference extraction and selection; it is excluded from query latency. The separate accuracy tables use seeds 0/1/2.

Memory uses 42 fresh Python workers (seven methods × six categories), each with one backbone and one bank. CPU columns use the Windows process-lifetime peak working set, including shared/private resident pages, imports, model load, bank construction and queries. They are not total system RAM. CUDA query peak comes from measured timing blocks; all-phase allocated/reserved peaks come from the fresh workers and exclude non-PyTorch driver allocations. Bank payload is only retained float32 vectors. No repeated-memory SD or uncertainty claim is available.

| Method | ms/image ± round SD | Build s | Bank MiB mean | CPU MiB mean | CPU MiB max | Query CUDA allocated MiB max | All-phase CUDA allocated MiB max | All-phase CUDA reserved MiB max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full DINO | 166.22 ± 0.46 | 1.88 | 119.50 | 1949.24 | 2049.09 | 121.48 | 122.09 | 152.00 |
| Balanced10% | 56.22 ± 0.57 | 2.78 | 11.95 | 1997.44 | 2097.59 | 121.48 | 122.09 | 152.00 |
| Balanced 25% / FG target75% | 76.73 ± 0.43 | 2.95 | 29.88 | 1998.53 | 2101.62 | 121.48 | 122.09 | 152.00 |
| Balanced50% | 106.74 ± 0.49 | 3.06 | 59.75 | 1997.69 | 2103.41 | 121.48 | 122.09 | 152.00 |
| A: two layers | 187.21 ± 0.26 | 2.02 | 239.00 | 2428.48 | 2626.27 | 123.73 | 124.34 | 152.00 |
| B: foreground-only bank | 92.20 ± 0.26 | 2.59 | 45.56 | 1653.98 | 1785.34 | 121.48 | 122.09 | 152.00 |
| A+E: two layers + balanced25% | 85.16 ± 0.39 | 3.23 | 59.75 | 2488.62 | 2690.32 | 123.73 | 124.34 | 152.00 |

Source `outputs/extensions_20261125/efficiency_expanded.json`, SHA256 `dee38306ca21f9ee5b4c2a39da2235fdfdb69d375849218cba9f2538c8b394b0`.
Source `outputs/extensions_20261125/memory_profiles/summary.json`, SHA256 `2e9ea44c6fbac2646d369f98cab1425ee8212de9a417d4252afa531048964d38`.
On this measured workload, the descriptive construction break-even is approximately 12.0 queries: extra build time (1.073 s) divided by per-query time saved (0.0895 s). This uses means, excludes common model initialization, and is not an uncertainty estimate or production guarantee.

### Baseline inference costs

| Method / regime | Execution device | ms/image ± round SD | CUDA allocated MiB | Shared-process RSS MiB |
| --- | --- | --- | --- | --- |
| RGB template | CPU | 35.09 ± 0.20 | N/A (CPU method) | 1847.12 |
| SSIM | CPU | 38.55 ± 0.35 | N/A (CPU method) | 1864.50 |
| ECC + RGB | CPU | 73.31 ± 0.17 | N/A (CPU method) | 1856.36 |
| ECC + SSIM | CPU | 105.01 ± 0.53 | N/A (CPU method) | 1874.57 |
| CAE:128 normals,15 epochs | CUDA | 15.16 ± 0.16 | 31.02 | 1846.24 |
| C: synthetic logit head | CUDA | 27.88 ± 0.22 | 124.66 | 1829.38 |

These six methods use the same six-category, twenty-normal-query workload and three measured rounds at seed 0. CPU template methods require no GPU; the saved 9.125 MiB allocator residual belongs to the shared process and is deliberately shown as N/A. Shared-process RSS includes other prepared models and must not be interpreted as isolated method RAM. CAE uses its separate 128-normal training regime. C exports blocks 5 and 11 to preserve the frozen feature identity but consumes only block 11; measured latency includes this implementation overhead. Training and checkpoint loading are excluded from query latency and recorded separately in the source setup records.
Source `outputs/extensions_20261125/benchmark_baselines.json`, SHA256 `7a68de1c2bc67c110aa060cf856bcd0f6bd8540cea611fad3c2c97507a6af74f`.

Plots and their source manifest are under `outputs/extensions_20261125/analysis/resource_tradeoffs/`: latency versus image AUROC, retained vectors versus lifetime CPU/GPU peaks, and per-phase sampled RSS maxima. Phase RSS is sampled every 10 ms and may miss short transients; a phase peak is neither incremental allocation nor the cumulative Windows lifetime maximum. Each chart labels category mean/max aggregation and the different accuracy/timing variability sources.

## Reliability, robustness, efficiency and qualitative evidence

| Evidence | Project-relative source | Scope / caveat |
| --- | --- | --- |
| Selective prediction | outputs/extensions_20261125/reliability/summary.json | All360 original configurations; primary margin band0.25, sensitivities0.5/1.0; report accepted risk with coverage. |
| Rank calibration | outputs/extensions_20261125/reliability/conformal/summary.json | All360; p-values not anomaly probabilities. Exchangeability is unverified; mandatory percentile threshold unchanged. |
| Twelve-category reliability | outputs/extensions_20261125/reliability/twelve_class_summary.json | All288 full/balanced configurations; accepted risk and accepted-defect FNR have different denominators. |
| Threshold transfer | outputs/extensions_20261125/analysis/threshold_transfer/findings.md | Post-hoc PCB4 ranking/threshold mismatch; observed calibration/test quantiles do not establish drift as the cause. |
| Training-baseline diagnosis | outputs/extensions_20261125/analysis/optional_baseline_findings.md | All162 optional-baseline runs; CAE training traces, classifier convergence, and opposite category/metric trends are retained. |
| Corruption metrics | outputs/extensions_20261125/runs_robustness/summary.json | Level 1 full six-category/three-seed macros; seed-0 sensitivity separate. Native AP/AUPRO, normal zero masks and geometry-valid pixels. |
| DINO isolated timing | outputs/extensions_20261125/efficiency_expanded.json | All six categories,8-shot seed0,20 calibration queries,1 warm-up +3 rounds; fresh extraction. |
| Baseline isolated timing | outputs/extensions_20261125/benchmark_baselines.json | Same normal-query workload; CAE separate128-normal model; no training inside query timer. |
| Isolated process memory | outputs/extensions_20261125/memory_profiles/summary.json | 42 separate fresh processes: one backbone/one bank. Distinguish Windows peak working set, sampled phase RSS, CUDA allocated and reserved memory. |
| Template nuisance follow-up | outputs/extensions_20261125/template_mechanism/findings.md | 216 normal-only records: six categories × three seeds × four template variants × three conditions. Chosen after clean results and fixed before execution; no FNR or localization claim from normal-only data. |
| Defect geometry | outputs/extensions_20261125/qualitative/defect_geometry_analysis.json | Post-hoc size/border groups; category/type confounding and small subgroup support disclosed. |
| Actual failures | outputs/extensions_20261125/qualitative/cross_category_selections.json | Six lowest-scoring defects and six highest-scoring normals under full1-shot seed0; selected after evaluation. |
| Background diagnostic | outputs/extensions_20261125/qualitative/ | Matched foreground intervention; do not equate unannotated normal background with an available product mask. |

Each artifact records its own scope and completion status. Cached-feature experiment wall times do not replace isolated deployment timings. CPU process RSS, float32 vector payload, and GPU allocated memory are separate quantities.

## Explicit limitations and publication status

Official AnomalyCLIP assets remain unavailable; its adapter and directionD fusion have no formal results. No ordinary CLIP or random weights substitute for them. Public GitHub publication, the abstract URL, author names/student IDs and optional arXiv submission remain external actions. This supplement does not claim those requirements are fulfilled.

Original test results were known before this follow-up design. New configurations were fixed before their own formal outcomes; test labels serve evaluation and disclosed post-hoc diagnosis. Small differences and three deterministic reference selections do not establish statistical significance, equivalence, or guaranteed industrial error rates.
