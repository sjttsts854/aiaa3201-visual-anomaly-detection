# Interpretation of the fixed normal-only follow-up

At the original clean calibration thresholds, ECC+RGB reduces translated-image macro FPR from 26.39% for RGB to 16.39%. Its translation-induced change is +8.85 pp, versus +23.24 pp for RGB. This conditional benefit has a tradeoff: clean FPR is 7.54% for ECC+RGB versus 3.15% for RGB.

Dimming gives SSIM a macro FPR of 1.44% and ECC+SSIM 1.98%, compared with 9.26% for RGB and 12.52% for ECC+RGB. The SSIM rates decrease relative to their own clean rates. That is evidence of fewer normal false alarms under this fixed perturbation, not evidence of improved defect sensitivity: a downward anomaly-score shift could also hide defects, which this normal-only study cannot test.

All observations use six categories and three seeds, with the originally fixed thresholds. The tables and figure retain seed variation and adverse effects. The study was selected after clean results, its parameters were locked before execution, and it is not a causal isolation of every internal mechanism or a production-domain evaluation. No model or threshold was retuned.
