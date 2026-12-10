# AIAA3201 Project 2 — Few-Shot Industrial Visual Anomaly Detection

Frozen DINOv2 features, normal-reference retrieval, and a controlled study of
memory-bank compression. The selected course extension is **Direction E:
Memory & Efficiency**. Author names, student IDs and the public repository URL
are intentionally blank pending the group's details.

## Final deliverables

| Deliverable | Location |
|---|---|
| Final report, 7 body pages + 1 reference page | `output/pdf/project2_report.pdf` |
| Editable report source and referenced figures | `report/` |
| Core code, frozen result records and report archive | `submission/project2_repository.zip` |
| Independently checked standalone demo package | `submission/anomaly_demo.zip` |
| Portable pipeline code and setup guide for sharing | `submission/project2_pipeline_code.zip` |
| English midterm slides and narration | `midterm/deliverables/` |

The demo ZIP contains a 20-second walkthrough made from measured saved outputs;
it is **not a live screen recording or the five-minute midterm video**.
No file has been published to GitHub or submitted to Canvas by these scripts.

## Core code

| Files | Responsibility |
|---|---|
| `protocol.py`, `prepare_data.py` | Fixed dataset split, shared reference lists and calibration separation |
| `template.py` | Closest-normal RGB-difference baseline |
| `memory_selection.py` | Random, grouped coverage and foreground-budgeted memory selection |
| `run_experiment.py`, `run_suite.py` | Official AnomalyDINO inference, experiment records and sequential execution |
| `metrics.py`, `audit_results.py` | Image/pixel AUROC and result consistency checks |
| `summarize.py`, `final_analysis.py`, `final_figures.py`, `compare.py` | Summaries, final tables, figures and failure diagnostics |
| `benchmark_efficiency.py` | Interleaved repeated inference timing |
| `demo.py` | Desktop or command-line image-to-score, OK/NG and heatmap demo |
| `restore_template_maps.py` | Explicit, verified regeneration of pruned template test maps |
| `setup_sources.py`, `bootstrap_model.py`, `download_data.py` | Fixed source, pretrained-model and dataset setup |
| `package_demo.py`, `package_submission.py`, `package_pipeline.py` | Explicit demo, submission and code-only packaging |

The project reuses official AnomalyDINO preprocessing, frozen DINOv2 feature
extraction, rotation augmentation, query PCA masking, nearest-neighbor matching
and score aggregation. The compression adapter changes the bank's stored vectors.
It does not train the backbone or change the query scoring algorithm.

## Measured protocol and results

- Official VisA `1cls` split; candle, capsules, cashew, chewinggum, fryum and
  pipe_fryum; 960 test images in total.
- 1 / 2 / 4 / 8 normal references and three matched deterministic reference
  selections. They follow the official sorted-file slices, not independent
  random draws. Filenames are recorded in `outputs/reference_manifest.json`.
- Twenty separate normal training images per category calibrate thresholds.
  They do not enter the reference bank. The decision threshold is their
  score's 95th percentile; scores are not probabilities.
- DINOv2 ViT-S/14, short edge 448, float32 features, CPU FAISS with four threads.
  No task-specific gradient training is used.
- Five methods across the full grid: **360 completed configurations**.
  The historical full audit reports 360 verified, zero missing and zero failed.
  After disk cleanup, a separate metadata audit verifies all 360 retained records.

**Image AUROC (%), six-category macro mean +/- population SD across the three
reference selections:**

| Method | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| Template | 53.17 +/- 0.53 | 56.28 +/- 3.63 | 57.94 +/- 2.85 | 60.80 +/- 0.32 |
| Full AnomalyDINO bank | 94.61 +/- 0.84 | 95.33 +/- 0.46 | 96.15 +/- 0.40 | 96.62 +/- 0.57 |
| Random 25% | 94.13 +/- 0.67 | 94.85 +/- 0.47 | 95.85 +/- 0.48 | 96.44 +/- 0.59 |
| Grouped coverage 25% | 94.60 +/- 0.73 | 95.19 +/- 0.42 | 96.12 +/- 0.40 | 96.64 +/- 0.57 |
| Foreground + coverage 25% | 94.61 +/- 0.73 | 95.33 +/- 0.50 | 96.13 +/- 0.48 | 96.60 +/- 0.63 |

The complete method retains 25% of vectors, allocates budgets across reference
views, targets a 75% foreground / 25% background allocation, and selects coverage
representatives. A 32-dimensional random projection is used for selection only;
final matching uses the original 384-dimensional features. Coreset selection and
PCA masks are established ideas, not claimed as new mechanisms.

Stored CPU vectors decrease by 75%. In the repeated 8-shot timing benchmark,
full-bank inference averages 156.41 ms/image and the complete compressed method
69.37 ms/image, a 2.25-fold speedup on the measured machine. Timing includes
feature extraction and score aggregation, excludes bank construction, discards
one warm-up round and uses three measured rounds on normal calibration images.

This does not mean peak RAM or VRAM decreases by 75%; construction still forms
the complete bank. It adds selection cost. The small observed AUROC differences
do not establish statistical equivalence. Compression preserves several normal
false alarms and small-defect misses. Additional budgets, DINOv3 and selective
prediction are not part of the completed experiments.

![Paired accuracy differences](report/assets/full_paired_differences.png)

## Running and reproducing

Use Python 3.12 and a PyTorch/torchvision build appropriate for the machine.
The measured CUDA environment uses torch 2.11.0+cu130 and torchvision
0.26.0+cu130 on an RTX 5080. Install remaining dependencies from
`requirements.txt`; `requirements-repro-lock.txt` records the complete
independently checked environment. The local `.venv` reuses the existing host
environment and should not be copied to another computer.

Run these commands from the project directory in the selected environment:

```powershell
python setup_sources.py
python bootstrap_model.py
python download_data.py
python prepare_data.py
python run_suite.py --stage full
python audit_results.py --stage full
python final_analysis.py
python benchmark_efficiency.py
python final_figures.py
```

Completed experiment configurations are skipped; incompatible settings are
rejected rather than overwriting recorded experiments. Run GPU workloads
sequentially. `--skip-pixel` is only a diagnostic option; use `--evaluate-only`
to finish missing pixel evaluation before treating a configuration as complete.

Open the desktop demo or inspect one image:

```powershell
python demo.py
python demo.py --image data/course_view/candle/test/bad/068.JPG --category candle --method balanced_memory
```

The template method is CPU-only. The current DINO demo path uses CUDA. Select
the known product category; the application does not infer the category itself.
Only configurations with available references and calibrated thresholds appear.
Interactive PCA resets its seed per image, while batch evaluation follows the
official random sequence. The checked examples match, but this is not a claim
of bitwise equality for every arbitrary input and evaluation order.

Generate a diagnostic comparison or rebuild the core repository archive:

```powershell
python compare.py --category candle --shot 1 --seed 0
python package_submission.py --inventory-only
python package_submission.py
```

`package_demo.py` can rebuild the standalone demo from local weights and saved
maps. Rebuilding it changes the package hash and requires a fresh independent
verification before it is treated as the previously validated release.
Compile `main.tex` from the `report` directory using Tectonic or a standard
LaTeX toolchain. The final PDF and its source are already included.

## Results, validation and local-only files

`outputs/` retains every per-run configuration, metric, resource record and
prediction score. Final summaries are
in `final_analysis.json`, `results.csv` and `efficiency_benchmark.json`; reference
lists, source versions and audit/validation records preserve provenance.
Pixel AUROC is exact at the original mask resolution, includes normal zero
masks, and does not normalize scores separately for each image.

The authorized disk cleanup removed redundant dataset downloads, unused
calibration heatmaps, and most high-resolution template test maps. All DINO
test maps remain. The 200 template test maps for candle / 1-shot / seed 0 remain
for the default qualitative comparison. An additional restored example may
remain from the recovery verification. Prepared datasets, extracted VisA data,
active model weights, the active environment and all formal deliverables remain.
The archived duplicate environment and pip download cache were also deleted.
`outputs/storage_cleanup.json` records the cleanup scope and verification.

For the cleaned workspace, check retained records without requiring pruned maps:

```powershell
python audit_results.py --stage full --metadata-only
```

This writes `audit_full_metadata.json`; it does not replace the historical
`audit_full.json`, inspect omitted arrays, or recompute pixel AUROC. To inspect
or re-evaluate a pruned template configuration, restore its test maps first:

```powershell
python restore_template_maps.py --categories candle --shots 8 --seeds 0 --dry-run
python restore_template_maps.py --categories candle --shots 8 --seeds 0
```

Use `--files bad/068.JPG` to restore one test image. The explicit `--all` option
restores the full template grid and can recreate about 12 GiB. Only missing maps
are generated; measured result records stay unchanged. Original hashes in
`outputs/pruned_template_maps.json` verify byte-exact recovery. Run the regular
audit after restoration to check raw arrays as well; the audit itself does not
recompute pixel AUROC. Calibration maps are unnecessary for these checks.

The recorded validation includes 15 project tests and 30 packaged-demo
configurations in an independent environment. The latter checked each
category's first normal query for score/map agreement. These are historical
checks, not guarantees covering every future code change or arbitrary image.
Six upstream auxiliary tests had Windows path assumptions; the project uses
its independently checked local evaluator.

Development tests, one-off validation scripts, old report drafts and intermediate
presentation files have been
archived outside this project. They are not required for core execution.
The secondary verification environment was subsequently deleted to reclaim
space; its dependency lock and historical validation records remain.

The repository ZIP uses an explicit allowlist. It includes core scripts, the
report, dependency locks and frozen JSON result records under `results/`.
It excludes datasets, weights, environments, caches, temporary files, development
tests and large raw maps. New reproduction runs write to `outputs/`; the frozen
`results/` directory in the archive preserves the submitted evidence.

## Sharing the pipeline code

Send `submission/project2_pipeline_code.zip` for a small, code-only handoff.
Its English README covers environment setup, fixed upstream sources, model/data
downloads, a small first experiment, the full experiment grid, evaluation and
the desktop/command-line demo. It includes dependency locks, attribution and a
SHA-256 file manifest; data, weights, experiment results and reports are separate.
The recipient needs initial internet access and a CUDA GPU for the DINO route;
the template baseline can run on CPU. See `sharing/README.md` for the full guide.

```powershell
python package_pipeline.py
```

## Attribution

See `NOTICE.md` and `report/references.bib` for full attribution. AnomalyDINO,
DINOv2 and VisA sources are fixed to the versions recorded in
`outputs/source_versions.json`. Source setup refuses to silently replace a
different or modified checkout. Keep the upstream sources and license files
intact; their helper/test files are part of the verified source trees.

- AnomalyDINO: https://github.com/dammsi/AnomalyDINO
- DINOv2: https://github.com/facebookresearch/dinov2
- VisA: https://github.com/amazon-science/spot-diff (CC BY 4.0 images)
- PatchCore / coreset prior work: https://arxiv.org/abs/2106.08265
