# Threshold transfer: ranking and fixed OK/NG decisions

Post-hoc audit of all 12 categories, full and balanced-25% DINO, 8 shots, seeds 0/1/2 (72 runs). No model, preprocessing, reference bank, calibration image, decision threshold or rejection rule was changed. PCB4 was selected after observing its high AUROC and high calibrated FNR; the figure is illustrative rather than a randomly selected example.

The deployed rule remains `NG iff score > percentile(calibration20, 95, method='linear')`. Normal-test quantiles are descriptions, not replacement thresholds. The diagnostic ROC column uses labeled test data to report the lowest FNR at an empirical FPR no greater than 5%; it is not a deployment result or a test-selected policy.

## Observations

- Full-bank PCB4 has 98.772% mean image AUROC but 67.667% calibrated FNR and 0.330% FPR. The diagnostic test-ROC FNR at FPR<=5% is 2.333%. These measurements demonstrate useful ranking that is poorly matched to this fixed operating threshold.
- For PCB4 full-bank seeds 0/1/2, calibration thresholds are 0.25398/0.24245/0.21020; normal-test 95th percentiles are 0.16290/0.16659/0.16198. The high calibration upper tail places the unchanged threshold above many abnormal test scores.
- Full-bank PCB3 has 45.000% calibrated FNR versus 31.000% diagnostic ROC FNR. Macaroni2 has 75.480% AUROC and 77.000% diagnostic ROC FNR, showing that threshold placement alone does not explain every difficult category.

A mismatch between calibration and normal-test score distributions is directly observable. Distribution drift or an unrepresentative small calibration sample are plausible interpretations, not proven causes. The sample consists of the first 20 sorted normal training files and is fixed across seeds. For 20 samples, the linear 95th percentile is 95% of the second-highest score plus 5% of the highest; a few upper-tail calibration cases can therefore materially affect this rule. The three seeds vary reference banks, not calibration draws. No p-values, confidence intervals, probability calibration or target-FPR guarantee are inferred.

![PCB4 empirical score distributions](pcb4_score_distributions.png)

## Category results

Values are percentages and mean ± population SD across the three reference seeds. FPR/FNR use the unchanged normal-calibrated threshold. ROC FNR is diagnostic only.

| Category | Method | AUROC | Fixed FPR | Fixed FNR | Diagnostic ROC FNR @ FPR<=5% |
| --- | --- | ---: | ---: | ---: | ---: |
| candle | Full bank | 93.473 ± 0.285 | 16.333 ± 2.867 | 10.000 ± 2.944 | 23.333 ± 5.185 |
| candle | Balanced 25% | 93.527 ± 0.380 | 20.667 ± 4.110 | 8.333 ± 2.625 | 24.333 ± 6.018 |
| capsules | Full bank | 98.128 ± 0.719 | 9.444 ± 0.786 | 10.000 ± 5.715 | 11.667 ± 4.110 |
| capsules | Balanced 25% | 98.261 ± 0.629 | 7.778 ± 2.079 | 9.667 ± 6.549 | 11.667 ± 4.110 |
| cashew | Full bank | 94.620 ± 0.611 | 3.333 ± 0.943 | 29.667 ± 5.249 | 21.333 ± 1.247 |
| cashew | Balanced 25% | 94.613 ± 0.718 | 3.333 ± 0.943 | 30.333 ± 3.399 | 22.333 ± 1.700 |
| chewinggum | Full bank | 98.873 ± 0.269 | 18.667 ± 8.380 | 1.667 ± 0.943 | 3.667 ± 1.247 |
| chewinggum | Balanced 25% | 98.847 ± 0.377 | 18.667 ± 8.055 | 2.000 ± 0.816 | 3.667 ± 1.247 |
| fryum | Full bank | 98.107 ± 0.852 | 12.667 ± 0.943 | 3.333 ± 1.886 | 8.667 ± 1.700 |
| fryum | Balanced 25% | 98.093 ± 0.907 | 14.000 ± 1.633 | 3.667 ± 2.357 | 8.000 ± 2.449 |
| macaroni1 | Full bank | 87.417 ± 1.152 | 6.333 ± 0.471 | 43.333 ± 3.682 | 44.667 ± 4.190 |
| macaroni1 | Balanced 25% | 87.493 ± 1.280 | 7.667 ± 2.494 | 42.667 ± 1.247 | 43.667 ± 1.886 |
| macaroni2 | Full bank | 75.480 ± 0.747 | 29.333 ± 2.625 | 34.000 ± 2.944 | 77.000 ± 5.099 |
| macaroni2 | Balanced 25% | 74.947 ± 0.550 | 28.000 ± 2.944 | 36.333 ± 3.399 | 79.000 ± 0.816 |
| pcb1 | Full bank | 92.917 ± 0.221 | 18.667 ± 4.497 | 12.667 ± 1.886 | 29.667 ± 3.399 |
| pcb1 | Balanced 25% | 92.993 ± 0.125 | 18.000 ± 4.546 | 12.000 ± 2.160 | 29.667 ± 1.247 |
| pcb2 | Full bank | 88.180 ± 0.691 | 11.000 ± 2.828 | 31.000 ± 3.266 | 41.333 ± 4.643 |
| pcb2 | Balanced 25% | 87.837 ± 0.619 | 12.000 ± 2.160 | 28.667 ± 0.943 | 43.333 ± 3.300 |
| pcb3 | Full bank | 92.970 ± 0.084 | 3.630 ± 2.034 | 45.000 ± 11.225 | 31.000 ± 2.160 |
| pcb3 | Balanced 25% | 92.822 ± 0.133 | 2.970 ± 1.617 | 45.667 ± 9.741 | 31.333 ± 3.682 |
| pcb4 | Full bank | 98.772 ± 0.416 | 0.330 ± 0.467 | 67.667 ± 10.656 | 2.333 ± 0.471 |
| pcb4 | Balanced 25% | 98.736 ± 0.410 | 0.330 ± 0.467 | 68.667 ± 11.954 | 2.333 ± 1.247 |
| pipe_fryum | Full bank | 96.493 ± 1.734 | 35.333 ± 11.116 | 1.667 ± 2.357 | 24.667 ± 13.021 |
| pipe_fryum | Balanced 25% | 96.233 ± 1.938 | 32.667 ± 9.843 | 2.667 ± 3.771 | 27.000 ± 13.441 |

## Every seed

Score quantiles below retain original units. A positive calibration-minus-test-normal Q95 difference means that the fixed threshold sits above the normal-test 95th percentile; this is descriptive and not a recommendation to change it.

| Category | Method | Seed | Calibration Q95 | Normal-test Q95 | Fixed FPR (%) | Fixed FNR (%) | ROC FNR @ FPR<=5% (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| candle | Full bank | 0 | 0.151733 | 0.177390 | 13.000 | 11.000 | 27.000 |
| candle | Full bank | 1 | 0.153008 | 0.181128 | 20.000 | 6.000 | 16.000 |
| candle | Full bank | 2 | 0.161624 | 0.194405 | 16.000 | 13.000 | 27.000 |
| candle | Balanced 25% | 0 | 0.151879 | 0.188479 | 20.000 | 7.000 | 30.000 |
| candle | Balanced 25% | 1 | 0.155196 | 0.183513 | 26.000 | 6.000 | 16.000 |
| candle | Balanced 25% | 2 | 0.163406 | 0.197393 | 16.000 | 12.000 | 27.000 |
| capsules | Full bank | 0 | 0.137105 | 0.138755 | 8.333 | 17.000 | 17.000 |
| capsules | Full bank | 1 | 0.125061 | 0.130960 | 10.000 | 3.000 | 7.000 |
| capsules | Full bank | 2 | 0.136455 | 0.138515 | 10.000 | 10.000 | 11.000 |
| capsules | Balanced 25% | 0 | 0.146370 | 0.144251 | 5.000 | 18.000 | 17.000 |
| capsules | Balanced 25% | 1 | 0.131607 | 0.137989 | 10.000 | 2.000 | 7.000 |
| capsules | Balanced 25% | 2 | 0.142670 | 0.144331 | 8.333 | 9.000 | 11.000 |
| cashew | Full bank | 0 | 0.170795 | 0.143627 | 2.000 | 37.000 | 20.000 |
| cashew | Full bank | 1 | 0.161490 | 0.150945 | 4.000 | 25.000 | 21.000 |
| cashew | Full bank | 2 | 0.161795 | 0.145998 | 4.000 | 27.000 | 23.000 |
| cashew | Balanced 25% | 0 | 0.170831 | 0.145384 | 2.000 | 35.000 | 20.000 |
| cashew | Balanced 25% | 1 | 0.169336 | 0.155404 | 4.000 | 29.000 | 23.000 |
| cashew | Balanced 25% | 2 | 0.163008 | 0.148191 | 4.000 | 27.000 | 24.000 |
| chewinggum | Full bank | 0 | 0.137514 | 0.164934 | 30.000 | 1.000 | 5.000 |
| chewinggum | Full bank | 1 | 0.127432 | 0.136387 | 16.000 | 1.000 | 2.000 |
| chewinggum | Full bank | 2 | 0.136058 | 0.149219 | 10.000 | 3.000 | 4.000 |
| chewinggum | Balanced 25% | 0 | 0.141465 | 0.165775 | 30.000 | 1.000 | 4.000 |
| chewinggum | Balanced 25% | 1 | 0.136210 | 0.141899 | 14.000 | 2.000 | 2.000 |
| chewinggum | Balanced 25% | 2 | 0.139412 | 0.154430 | 12.000 | 3.000 | 5.000 |
| fryum | Full bank | 0 | 0.113850 | 0.118753 | 14.000 | 6.000 | 11.000 |
| fryum | Full bank | 1 | 0.107875 | 0.113658 | 12.000 | 2.000 | 7.000 |
| fryum | Full bank | 2 | 0.111472 | 0.122059 | 12.000 | 2.000 | 8.000 |
| fryum | Balanced 25% | 0 | 0.114793 | 0.121922 | 16.000 | 7.000 | 11.000 |
| fryum | Balanced 25% | 1 | 0.109076 | 0.114236 | 14.000 | 2.000 | 5.000 |
| fryum | Balanced 25% | 2 | 0.112216 | 0.123757 | 12.000 | 2.000 | 8.000 |
| macaroni1 | Full bank | 0 | 0.128296 | 0.129675 | 6.000 | 48.000 | 49.000 |
| macaroni1 | Full bank | 1 | 0.128048 | 0.128284 | 6.000 | 39.000 | 39.000 |
| macaroni1 | Full bank | 2 | 0.124548 | 0.128172 | 7.000 | 43.000 | 46.000 |
| macaroni1 | Balanced 25% | 0 | 0.130336 | 0.134479 | 11.000 | 43.000 | 45.000 |
| macaroni1 | Balanced 25% | 1 | 0.135475 | 0.135367 | 5.000 | 41.000 | 41.000 |
| macaroni1 | Balanced 25% | 2 | 0.132290 | 0.133589 | 7.000 | 44.000 | 45.000 |
| macaroni2 | Full bank | 0 | 0.136422 | 0.153262 | 33.000 | 31.000 | 70.000 |
| macaroni2 | Full bank | 1 | 0.138623 | 0.161954 | 28.000 | 38.000 | 82.000 |
| macaroni2 | Full bank | 2 | 0.136501 | 0.157669 | 27.000 | 33.000 | 79.000 |
| macaroni2 | Balanced 25% | 0 | 0.142854 | 0.161853 | 32.000 | 35.000 | 79.000 |
| macaroni2 | Balanced 25% | 1 | 0.144946 | 0.165872 | 25.000 | 33.000 | 80.000 |
| macaroni2 | Balanced 25% | 2 | 0.145737 | 0.165395 | 27.000 | 41.000 | 78.000 |
| pcb1 | Full bank | 0 | 0.125715 | 0.155016 | 24.000 | 10.000 | 33.000 |
| pcb1 | Full bank | 1 | 0.131973 | 0.157061 | 19.000 | 14.000 | 31.000 |
| pcb1 | Full bank | 2 | 0.133551 | 0.151727 | 13.000 | 14.000 | 25.000 |
| pcb1 | Balanced 25% | 0 | 0.127628 | 0.156235 | 24.000 | 9.000 | 30.000 |
| pcb1 | Balanced 25% | 1 | 0.136514 | 0.158954 | 17.000 | 14.000 | 31.000 |
| pcb1 | Balanced 25% | 2 | 0.138911 | 0.157437 | 13.000 | 13.000 | 28.000 |
| pcb2 | Full bank | 0 | 0.129274 | 0.145165 | 15.000 | 27.000 | 43.000 |
| pcb2 | Full bank | 1 | 0.133925 | 0.140370 | 9.000 | 31.000 | 35.000 |
| pcb2 | Full bank | 2 | 0.137919 | 0.150915 | 9.000 | 35.000 | 46.000 |
| pcb2 | Balanced 25% | 0 | 0.135287 | 0.151391 | 15.000 | 28.000 | 44.000 |
| pcb2 | Balanced 25% | 1 | 0.134766 | 0.146853 | 11.000 | 28.000 | 39.000 |
| pcb2 | Balanced 25% | 2 | 0.141840 | 0.154508 | 10.000 | 30.000 | 47.000 |
| pcb3 | Full bank | 0 | 0.181903 | 0.147854 | 0.990 | 60.000 | 30.000 |
| pcb3 | Full bank | 1 | 0.153156 | 0.143044 | 3.960 | 42.000 | 29.000 |
| pcb3 | Full bank | 2 | 0.153340 | 0.154361 | 5.941 | 33.000 | 34.000 |
| pcb3 | Balanced 25% | 0 | 0.184732 | 0.153073 | 0.990 | 59.000 | 31.000 |
| pcb3 | Balanced 25% | 1 | 0.158228 | 0.145251 | 2.970 | 42.000 | 27.000 |
| pcb3 | Balanced 25% | 2 | 0.157816 | 0.157242 | 4.950 | 36.000 | 36.000 |
| pcb4 | Full bank | 0 | 0.253976 | 0.162899 | 0.000 | 80.000 | 2.000 |
| pcb4 | Full bank | 1 | 0.242451 | 0.166588 | 0.990 | 69.000 | 3.000 |
| pcb4 | Full bank | 2 | 0.210195 | 0.161981 | 0.000 | 54.000 | 2.000 |
| pcb4 | Balanced 25% | 0 | 0.260069 | 0.171802 | 0.000 | 82.000 | 2.000 |
| pcb4 | Balanced 25% | 1 | 0.248495 | 0.174314 | 0.990 | 71.000 | 4.000 |
| pcb4 | Balanced 25% | 2 | 0.214212 | 0.163125 | 0.000 | 53.000 | 1.000 |
| pipe_fryum | Full bank | 0 | 0.148083 | 0.245748 | 46.000 | 0.000 | 38.000 |
| pipe_fryum | Full bank | 1 | 0.157542 | 0.192784 | 40.000 | 0.000 | 7.000 |
| pipe_fryum | Full bank | 2 | 0.184626 | 0.240152 | 20.000 | 5.000 | 29.000 |
| pipe_fryum | Balanced 25% | 0 | 0.155178 | 0.251415 | 44.000 | 0.000 | 37.000 |
| pipe_fryum | Balanced 25% | 1 | 0.163617 | 0.196125 | 34.000 | 0.000 | 8.000 |
| pipe_fryum | Balanced 25% | 2 | 0.194488 | 0.258580 | 20.000 | 8.000 | 36.000 |

## Reproduction and integrity

Run `.venv\Scripts\python.exe -m extensions.analyze_threshold_transfer` from the project root. `per_seed.csv` contains all 72 rows and distribution quantiles; `category_summary.csv` contains all 24 category/method summaries; `results.json` retains filenames, raw scores, source hashes, calibration tails and every audit result. The source predictions were only read. Dataset filenames, first-20 calibration membership, reference disjointness, category manifest hashes, finite scores and exact prediction membership were verified. Available saved AUROC, threshold and error counts were independently cross-checked. Quantiles use raw image scores; scores are not normalized across images or treated as probabilities.
