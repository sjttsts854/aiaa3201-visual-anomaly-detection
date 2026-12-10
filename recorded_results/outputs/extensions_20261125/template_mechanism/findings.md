# Template illumination and translation mechanism diagnostic

This normal-only follow-up was chosen after the clean results. Perturbations and scope were fixed before it ran; no model, threshold, or parameter was fitted or selected from the observations. All six classes, 8-shot references, and seeds0/1/2 are included. Each clean normal-test and calibration score was recomputed and required to equal its saved value exactly.

The threshold remains the original clean20-normal95th percentile. Brightness uses the existing factor0.7 operator; translation moves by(+3% width,-3% height), with linear interpolation and reflected padding. Every mask is zero. These results measure false alarms only and cannot establish false-negative or localization performance.

| Method | Condition | Macro FPR (%) ± seed SD | Paired change (pp) |
| --- | --- | ---: | ---: |
| template | clean | 3.15 ± 0.30 | +0.00 |
| template | brightness_0p7 | 9.26 ± 2.46 | +6.11 |
| template | translation_xp03_ym03 | 26.39 ± 3.62 | +23.24 |
| template_ssim | clean | 10.81 ± 1.01 | +0.00 |
| template_ssim | brightness_0p7 | 1.44 ± 0.16 | -9.37 |
| template_ssim | translation_xp03_ym03 | 24.80 ± 3.46 | +13.98 |
| template_ecc_rgb | clean | 7.54 ± 3.86 | +0.00 |
| template_ecc_rgb | brightness_0p7 | 12.52 ± 3.49 | +4.98 |
| template_ecc_rgb | translation_xp03_ym03 | 16.39 ± 5.71 | +8.85 |
| template_ecc_ssim | clean | 12.83 ± 1.71 | +0.00 |
| template_ecc_ssim | brightness_0p7 | 1.98 ± 0.69 | -10.85 |
| template_ecc_ssim | translation_xp03_ym03 | 23.93 ± 4.84 | +11.09 |

Completed216/216 configuration records:72 clean controls and144 perturbed records. All360 unique normal test images are included; records contain12960 scores. Macro FPR gives each category equal weight before averaging seeds. Paired changes compare the same images, reference bank, seed, and fixed threshold. A smaller change alone need not mean a lower absolute false-alarm rate.

Per-category counts, new/resolved false alarms, alignment fallbacks, exact clean parity evidence, original input/source identities, and every attempt are retained in the adjacent JSON/run folders. Neutral and adverse effects are preserved. This is a controlled synthetic perturbation study, not a claim of real production-domain transfer.
