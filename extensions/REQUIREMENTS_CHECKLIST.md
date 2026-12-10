# Requirements and evidence checklist

Source: the supplied **Project 2: Few-Shot Industrial Visual Anomaly Detection**
instruction, pp.1–4. The source says the required scientific work is Parts 1 and
2 plus **one** justified Part 3 improvement. Improvement of the principal metric
is not required if controlled experiments and failure analysis explain the
outcome. All twelve classes and AnomalyCLIP are optional, and a larger dataset
is explicitly not necessary for a high score. This document does not predict a
grade. The expanded scope below follows the user's additional request.

## Required course work

| Requirement | Evidence | Completion interpretation |
|---|---|---|
| Template Difference baseline | `template.py`, original `outputs/template/` | Original 72 formal configurations preserved |
| Official unchanged AnomalyDINO | `third_party/AnomalyDINO`, `outputs/source_versions.json` | Original official source and 72 formal configurations preserved |
| At least one Part 3 improvement | `memory_selection.py`, original random/coverage/balanced runs | Original three compression variants complete; negative and small differences retained |
| Six specified classes, 1/2/4/8 shots, seeds 0/1/2 | `outputs/reference_manifest.json`, original 360 configurations | Full mandatory grid preserved |
| First 20 sorted normals for calibration only | Original and expanded manifests and individual configs | Excluded from every bank and model fit; future D uses a separate development set |
| Image AUROC, pixel AUROC, equal-class macro and seed SD | Original metrics; expanded aggregation | Normal images have zero masks; raw scores are not normalized per image |
| Runtime and peak GPU memory | `efficiency_expanded.json`, `benchmark_baselines.json` and completion audits | New isolated benchmarks complete: all 42 DINO and 36 baseline calibration groups exactly match formal scores; feature extraction included |
| Difficult examples and categorized failures | Original report and new `qualitative/` | Actual errors across six classes; no invented fixed failure count |
| CVPR report, 6–8 body pages | `report_expanded/main.pdf`, `qa/final_build.json` | Final expanded PDF: 8 body pages plus 1 reference page; every page independently inspected |
| Reading-list citations, methods and visuals | `report_expanded/references.bib`, generated assets | Ten required reading-list papers plus dataset and implementation provenance |
| Public GitHub code and abstract link | Local release candidate and README | **Not yet fulfilled publicly**: publication awaits the user's explicit final approval |
| Runnable or recorded demo with score, OK/NG, heatmap | Original validated demo; `demo/unpacked_validation.json` | Expanded 114-config gate passed; fresh offline extraction reproduced score/raw/native maps exactly for ten methods |
| Video and representative outputs in `anomaly_demo.zip` | `submission/expanded/anomaly_demo.zip` | Exact required filename present; 48-second H.264 video and twelve fixed real cases, including misses; original archive preserved |
| Two-student group identity | Blank report fields | The instruction specifies two students; both names and student IDs must be supplied by the group |

## User-requested technical extensions

The frozen design is `EXECUTION_PLAN.md`. The live state and final validation
records, rather than an implementation's mere existence, establish completion.

| Extension | Implementation | Predeclared formal evidence |
|---|---|---|
| SSIM and ECC template variants | `baselines.py` | 108 configs: three methods × six classes × 1/8 shots × three seeds |
| Convolutional autoencoder | `baselines.py` | 18 fits: six classes × three seeds; 128 extra normals, 15 fixed epochs |
| A: multilayer features | `dino_engine.py` | 36 configs; normalized concatenation of blocks 6 and 12 |
| B: background suppression | `dino_engine.py` | 36 configs; reference foreground bank; unchanged query PCA policy |
| C: synthetic defect head | `synthetic_logits.py`, `baselines.py` | 36 configs; 16 pseudo-defects/reference, frozen DINO, lightweight logistic head |
| D: CLIP/DINO fusion | `clip_method.py`, `run_clip.py` | **Blocked, unevaluated**; official CLIP resources unavailable |
| E: memory and efficiency | Original selector plus expanded DINO runner | Retention 10/25/50/100%, foreground allocation, grouping, isolated timings |
| F: selective prediction | `reliability.py`, `conformal_supplement.py` | All 360 original configurations; risk–coverage and threshold tradeoffs |
| A+E combination | `dino_engine.py` | 36 configs; 768D compressed bank costs half the original 384D full payload |
| All 12 VisA classes | `prepare_extended_data.py`, `run_dino.py` | Full/balanced at all four shots and three seeds; original six reported separately |
| Image AP, pixel AP, AUPRO@0.30 | `extra_metrics.py`, `ext_evaluate.py` | Exact native masks and scores, eight-connected regions, including normal images |
| Robustness | `robustness.py`, `run_robustness.py` | Complete 228 configs including 36 clean controls; primary conditions three seeds, secondary conditions seed 0; rotation also scales to fit the canvas |
| Defect characteristics | `qualitative.py` | Size/location analysis and actual cross-category failures; small subgroups disclosed |

AnomalyCLIP evaluation and Direction D are the only predeclared scientific
extensions blocked by external assets. Their implemented adapters are not
results. All other planned scientific grids are complete: 882 clean configurations
(360 preserved + 522 new), 882 native pixel AUROCs, and 684 scheduled native
AP/AUPRO evaluations. Separate mechanism studies contain 216 template normal-only
records and 72 post-hoc padding-score variants; the latter do not replace the
228 formal robustness records. The final delivery audit separately gates all
42 fresh-process memory profiles and the final report review, both now complete.
ArXiv submission is optional
and has not been performed. Extra repository materials are not treated as
permission for an overlength report appendix.
