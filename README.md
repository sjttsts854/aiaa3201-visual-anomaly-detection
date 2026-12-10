# Few-Shot Industrial Visual Anomaly Detection

AIAA3201 Introduction to Computer Vision, Project 2. This controlled VisA study
examines normal-memory compression, frozen-feature representations, and the gap
between anomaly ranking and calibrated OK/NG decisions.

**Scope:** 882 clean configurations (360 original + 522 additional), 684 scheduled
native AP/AUPRO evaluations, 228 robustness configurations including 36 clean
controls, and separate mechanism, reliability, timing, and memory analyses.
**AnomalyCLIP and Direction D are not evaluated:** official assets were unavailable.

## Read and reproduce

- [Report PDF](report_expanded/main.pdf) and [LaTeX source](report_expanded/main.tex): eight body pages plus references.
- [Complete reproduction instructions](README_EXPANDED.md), including environment, training and evaluation commands.
- [Core setup instructions](README_CORE.md): pinned upstream source, data and backbone preparation.
- [Chinese results overview](README_RESULTS_ZH.md).
- [Experiment tables and analysis](recorded_results/outputs/extensions_20261125/analysis/EXPERIMENT_SUPPLEMENT.md).
- [All clean results CSV](recorded_results/outputs/extensions_20261125/analysis/expanded_runs.csv).
- [Robustness results](recorded_results/outputs/extensions_20261125/runs_robustness/summary.json).
- [Execution plan](extensions/EXECUTION_PLAN.md) and [requirement checklist](extensions/REQUIREMENTS_CHECKLIST.md).
- [Attribution and upstream licenses](NOTICE.md).

## Main measured results

Required six categories, 8-shot, equal category weights and three reference seeds.
AUROC is a ranking metric, not classification accuracy. Reported differences are
descriptive; these experiments do not establish statistical significance.

| Method | Image AUROC (%) | Pixel AP (%) | AUPRO@0.30 (%) |
| --- | ---: | ---: | ---: |
| Official AnomalyDINO, full bank | 96.62 | 48.64 | 95.14 |
| Foreground-budget bank, 25% retained | 96.60 | 48.60 | 95.02 |
| Two-layer DINO features | 96.87 | 49.12 | 95.30 |
| Synthetic-defect scoring head | 76.12 | 39.76 | 57.37 |
| CAE, extra 128 normal training images | 77.22 | 4.74 | 52.79 |

The 25% bank reduces vector payload by 75% and measured fresh-feature latency
from 166.22 to 76.73 ms/image. This is not a 75% reduction in RAM or VRAM.
Under the fixed rotation-plus-canvas-scaling perturbation, full/compressed FPR
increases to 40.28/48.61%. Twelve-category 8-shot image AUROC is 92.95/92.87%.
See the report for fitting budgets, negative results, and protocol limitations.

![Actual cross-category missed defects](report_expanded/assets/failures_compact.png)

## Recorded results and large artifacts

`recorded_results/outputs/` contains historical evidence, including failures.
Do not copy it into an active `outputs/` directory or use it to resume a new run.
Local absolute path prefixes are redacted in this public copy; measured values
and reference filenames are preserved. [Publication provenance](provenance/PUBLIC_COPY.md)
explains original versus public file hashes.

Dataset images, raw raster maps, feature caches and local environments are not
part of this repository. Prepare upstream sources, data and weights using the
documented commands. The updated report PDF and LaTeX source are available in
[Release v1.0.1](https://github.com/sjttsts854/aiaa3201-visual-anomaly-detection/releases/tag/v1.0.1).
The validated demo ZIP and video remain available in
[Release v1.0.0](https://github.com/sjttsts854/aiaa3201-visual-anomaly-detection/releases/tag/v1.0.0).
[Release-artifact metadata](provenance/release_assets.json) records their hashes.

The demo supports ten methods and 114 calibrated configurations. Its original
fresh-unpack check reproduced ten fixed cases exactly using the existing dependency
environment; a clean dependency installation has not been validated.

Public repository: https://github.com/sjttsts854/aiaa3201-visual-anomaly-detection. Group: Jiatong SHEN (50027187) and Kingfung LUO (50012352).
No arXiv submission has occurred.
