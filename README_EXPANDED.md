# Expanded AIAA3201 Project 2 study

This extension preserves the completed original project described in `README.md`.
Its primary scientific question is how normal-reference representation, memory
budget and decision calibration affect few-shot industrial inspection.

The frozen design and amendments are in `extensions/EXECUTION_PLAN.md`. New
experiments, checkpoints, maps, protocols and validation records are confined to
`outputs/extensions_20261125/`. Original source/results/report/submission archives
remain available; their hashes are recorded in
`outputs/extensions_20261125/preserved_core_manifest.json`.

## Scope and data regimes

| Component | Formal scope | Fitting information |
|---|---|---|
| Original five methods | Required 6 categories, 1/2/4/8 shots, 3 seeds | k normal references |
| SSIM, ECC+RGB, ECC+SSIM | Required 6 categories, 1/8 shots, 3 seeds | Same k references |
| Two DINO layers, foreground bank, two layers + 25% bank | Required 6 categories, 1/8 shots, 3 seeds | Same k references |
| Memory retention: 10/25/50/100% | Required 6 categories, 8 shots, 3 seeds | Same 8 references |
| Foreground targets: 25/50/75/100% | Required 6 categories, 8 shots, 3 seeds | Same 8 references |
| Grouped/global coverage | Required 6 categories, 1 shot, 3 seeds | Same 1 reference |
| Synthetic logit head | Required 6 categories, 1/8 shots, 3 seeds | CutPaste-inspired pseudo-defects from k references |
| Convolutional autoencoder | Required 6 categories, 3 seeds | Extra-data regime: 128 eligible normals, 15 epochs |
| Twelve-category extension | Full/balanced DINO, 1/2/4/8 shots, 3 seeds | Same reference protocol in each category |
| Selective prediction | All 360 original configurations | Fixed normal-calibrated confidence policy |
| Robustness | Full/balanced, required 6 categories, 8 shots; level 1 with 3 seeds, level 2 with seed 0 | Clean references and clean thresholds |
| Post-hoc template nuisance diagnostic | 216 records: 4 methods, required 6 categories, 8 shots, 3 seeds; clean, brightness and translation conditions | Normal test images only; unchanged references and clean thresholds; no new fitting |
| AnomalyCLIP / calibrated CLIP fusion | Implemented; official assets unavailable | Official MVTec auxiliary training; fusion additionally uses 32 disjoint development normals |

The 20 sorted normal calibration files per category never fit a reference bank,
autoencoder or synthetic classifier. They calibrate the prescribed 95th-percentile
binary threshold. Interactive demo calibration is separately recomputed under
the interactive per-image PCA RNG policy. Direction D, if resources become
available, reserves 32 different normal development images for score fusion and
explicitly discloses this extra-data regime.

## Reproduction

Use the existing measured Python 3.12/PyTorch CUDA environment and core dependencies
in `requirements-expanded-lock.txt`. Do not copy the local virtual environment to
another computer. The fixed upstream source/weight installers in the original
README remain the prerequisite. The measured dependency inventory is in
`outputs/extensions_20261125/environment_versions.json`; the expanded dependency
entry point is `requirements-expanded.txt`.

The original core lock remains unchanged. During the expanded audit, NumPy
reported runtime version **2.0.1**, while installed distribution metadata reported
**2.0.0**. The expanded lock uses the imported runtime version; both observations
are preserved in `outputs/extensions_20261125/runtime_import_versions.json`.
No package was changed during experiments. Other imported package versions matched their distribution versions
(OpenCV uses its normal shorter module-version spelling). A clean reinstall of
the expanded lock has not been performed on this machine.

For the measured Windows/CUDA environment, start with a fresh Python 3.12
environment and install the recorded CUDA pair explicitly:

```powershell
python -m pip install torch==2.11.0+cu130 torchvision==0.26.0+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-expanded.txt
```

The official CUDA index requires internet access on the destination machine.
These are recorded environment pins, not a claim that arbitrary newer versions
produce identical scores. The report also requires a local CVPR-compatible
LaTeX installation; this machine's existing Tectonic cache supports offline builds.

Frozen feature identities include input bytes, geometry, layer selection,
upstream source/weights and library versions. Custom extraction semantics use
`extensions.dino_engine.CACHE_VERSION = 1`. Any future change to image decoding
or feature extraction must increment that version; scoring-only changes need
not invalidate the backbone cache. Cached experiment wall times are not used
as deployment latency measurements.

From the project directory:

```powershell
python -m extensions.prepare_extended_data
python -m extensions.dino_validation --gpu
python -m extensions.baseline_validation
python -m pytest extensions/tests

# Execute GPU stages sequentially. These commands support checkpoints/resume.
python -m extensions.run_dino --stage all --skip-pixel
python -m extensions.run_baselines --stage template --skip-pixel
python -m extensions.run_baselines --stage cae --skip-pixel
python -m extensions.run_baselines --stage synthetic --skip-pixel
python extensions/run_robustness.py --skip-pixel

# Native pixel evaluation can use disjoint CPU workers; see module help.
python -m extensions.run_baselines --stage template --evaluate-only
python -m extensions.run_baselines --stage cae --evaluate-only
python -m extensions.run_baselines --stage synthetic --evaluate-only
python -m extensions.evaluate_completed --watch
python extensions/run_robustness.py --evaluate-only --pixel-mode native-all --metric-device cpu

# Supplementary legacy metrics and fixed decision analyses
python -m extensions.ext_evaluate --legacy
# Existing preserved workspace (its RGB maps were pruned earlier):
python -m extensions.recover_template_metrics
# Fresh full-suite reproduction with all RGB maps retained: use this instead:
# python -m extensions.evaluate_retained_template
python -m extensions.reliability
python -m extensions.conformal_supplement
python -m extensions.summarize_twelve_reliability
python -m extensions.analyze_threshold_transfer

# Separate post-hoc, normal-only template mechanism follow-up
python -m extensions.template_mechanism
python -m extensions.audit_template_mechanism --require-complete

python -m extensions.analyze_expanded --require-complete
python -m extensions.analyze_baselines
python -m extensions.write_supplement
```

On a **new machine**, first reproduce the original core using `setup_sources.py`,
`bootstrap_model.py`, `download_data.py`, `prepare_data.py`, and
`run_suite.py --stage full` as documented in the core README. Retain its raw maps;
use `evaluate_retained_template` instead of historical map recovery. The expanded anchor
checks deliberately compare against the resulting original raw maps and scores.
Then run the commands above. The review archive keeps frozen historical outputs
under `recorded_results/outputs/`, separate from a new run's `outputs/`. Do not
copy those historical manifests/configurations into the active output directory:
they contain the original absolute paths, and incompatible resumes are refused.
The code-only archive starts with no active results. The separate standalone
demo supports immediate inference without re-running this entire study.

To regenerate the core report assets on a new machine, also follow the core
README's `final_analysis.py`, isolated `benchmark_efficiency.py`, and
`final_figures.py` commands. Supplied PDFs and prose describe the recorded study;
check narrative numbers against regenerated tables before using them for a new
measurement environment. The historical preservation/recovery and final-delivery
audits verify this release's existing workspace, while experiment completeness
gates and retained-map evaluation support fresh scientific reproduction.

Only run isolated efficiency benchmarks after other CPU/GPU experiment jobs stop.
Cached-feature query wall time is not end-to-end latency. The expanded DINO
benchmark explicitly includes fresh feature extraction, PCA masking, CPU FAISS
and score aggregation; rendering, file writes and evaluation are excluded.

After every inference/evaluation/diagnostic process has exited, run the three
measurement commands **sequentially**, with no other project workloads:

```powershell
python -m extensions.benchmark_expanded
python -m extensions.benchmark_baselines
python -m extensions.profile_memory --run
```

`profile_memory` creates 42 fresh processes (one method/category each). It
distinguishes vector payload, Windows process-lifetime working-set peak,
10-ms sampled phase RSS, and CUDA allocated/reserved peaks. Its phase durations
are diagnostic; the separate repeated benchmarks establish latency.

See `extensions/ROBUSTNESS_NOTES.md` for the optional two-worker native evaluation
queue and fixed-case plots; `extensions/BASELINES.md` for training and diagnostic
details; and `extensions/DEMO_BUILD.md` for 114-configuration calibration, H.264 video,
archive construction and fresh-unpacked inference checks. Rebuild the manuscript
using `report_expanded/README.md`, then run `extensions.delivery_audit` before
`extensions.package_review`. No packaging command publishes externally.

AnomalyCLIP requires authentic official source, the MVTec-trained VisA-target
prompt checkpoint, and the official CLIP backbone. See
`extensions/CLIP_PROVENANCE.md` and `extensions/BLOCKERS.json`.
No substitute/random checkpoint or unperformed result is reported. Once those
resources are supplied locally, `python -m extensions.run_clip --stage check`
verifies them before any inference.

## Evaluation and interpretation

Native pixel AUROC, AP and AUPRO@0.30 include normal zero-mask images, use unchanged
scores, and weight connected defect regions equally for PRO. The exact streaming
algorithm preserves native small regions; it does not use histogram or raster
approximations. See `extensions/METRICS_AND_RELIABILITY.md`.

Macro means weight categories equally within each seed; variability is population
SD across seeds 0, 1 and 2. Three deterministic reference selections do not establish
statistical significance or equivalence. All fixed variants and failures remain
in the result inventory. Different fitting-data regimes and optional 12-category
results must remain separate from the required six-category comparison.

Two-layer fusion concatenates zero-based blocks 5 and 11 (blocks 6 and 12), producing
768-dimensional vectors. A 25% two-layer bank occupies 50% of the payload of the
original 384-dimensional full bank, not 25%. Foreground target fractions may differ
from realized fractions when a reference view lacks sufficient foreground.

The optional UNCERTAIN recommendation accompanies the mandatory OK/NG decision.
Its accepted-error rate must always be shown alongside coverage and deferred
defect counts. Empirical test ROC operating points are evaluation summaries, not
deployable thresholds selected without labels.

## Visual evidence

The [pipeline diagram](report_expanded/assets/pipeline.pdf) describes the shared
frozen-feature and reference-memory workflow. These six cross-category panels
show **actual false negatives**, selected post hoc for diagnosis; their displayed
colors use fixed calibration limits, while evaluation uses unchanged raw scores.

![Six real cross-category missed defects](report_expanded/assets/failures_compact.png)

The [eight-shot success gallery](recorded_results/outputs/extensions_20261125/qualitative/success_examples_8shot/index.md)
adds twelve successful examples across the six categories and full/compressed
methods. These are explicitly selected from successful detections for illustration;
the fixed first-normal/first-defect demo walkthrough separately retains every miss.

Complete per-category, shot and seed tables, fixed-control paired differences,
research questions and metric scopes are in
`outputs/extensions_20261125/analysis/EXPERIMENT_SUPPLEMENT.md`. In the combined
review archive, use `recorded_results/outputs/` for those historical records.

## Deliverables and status

The original 7-body-page report and validated demo remain in their original
locations. The expanded study has 882 clean configurations, 228 robustness
configurations (including 36 clean controls), 216 template nuisance records and
72 separately labeled post-hoc padding-score variants. All 882 native pixel
AUROCs and 684 scheduled native AP/AUPRO evaluations are complete. Optional
metrics not scheduled for other historical controls are explicitly labeled.

New isolated timing covers seven DINO variants and six baseline methods; every
timed calibration-score group matches its formal record exactly. All 42 fresh
process memory profiles are complete. A 75% vector reduction does not imply the
same reduction in CPU/GPU peak memory: full/balanced25 mean CPU lifetime peaks
are 1949.24/1998.53 MiB, while fresh-feature latency is 166.22/76.73 ms/image.

Expanded report sources are in `report_expanded/`; final local deliverables use
`submission/expanded/`. Its exact-name `anomaly_demo.zip` contains 114 calibrated
configurations and a 48-second H.264 walkthrough. Fresh offline extraction
reproduced scores, raw maps and native maps exactly for ten fixed method cases.
`outputs/extensions_20261125/delivery_audit.json` gates the final report, hashes,
original-file preservation and complete experiment grids. See
`README_RESULTS_ZH.md` for the final Chinese overview and file inventory.

The user authorized public GitHub publication on 2026-12-10. Repository: https://github.com/sjttsts854/aiaa3201-visual-anomaly-detection. Author names and student IDs remain for the group to supply. No arXiv submission has been performed.
