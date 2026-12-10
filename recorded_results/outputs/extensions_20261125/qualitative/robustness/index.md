# Robustness supplement

All 228 configurations use native pixel evaluation. The main comparison averages six categories within each seed, then reports three-seed mean and population standard deviation. The alternative levels are a separate seed-0 sensitivity study. Clean calibration thresholds remain fixed.

[Complete result table (CSV)](summary_table.csv) · [Plot provenance and paired seed changes](plot_provenance.json)

## Main conditions and paired changes

![Main robustness results](primary_operating_points.png)

## Seed-0 sensitivity

Brightness and rotation levels are opposite directions, not ordered strengths. No uncertainty estimate is inferred from a single seed.

![Sensitivity results](seed0_sensitivity.png)

## Fixed qualitative case

The first sorted defective candle image is retained regardless of prediction quality. Gray display shading marks reflected pixels excluded from pixel evaluation; the model receives reflected RGB fill.

![Fixed candle case](fixed_candle_corruptions.png)
