# Few-Shot Industrial Visual Anomaly Detection

Code for AIAA3201 Project 2 by **Jiatong SHEN (50027187)** and
**Kingfung LUO (50012352)**.

This repository implements the RGB template baseline, official AnomalyDINO
inference, and normal-memory selection for few-shot industrial inspection on VisA.
The main extension is **Direction E: Memory & Efficiency**, retaining 25% of
normal patch vectors through reference/view grouping, PCA foreground allocation,
and coverage selection.

The repository contains source code, tests, dependency specifications, this
guide, and a small gallery of visual results. Reports, full experiment records,
datasets, weights, and packaged demos are kept separately. Commands below
generate results locally in `outputs/`.

## Setup

Run commands from the repository root in a Python 3.12 environment. The recorded
CUDA environment uses PyTorch 2.11.0+cu130 and torchvision 0.26.0+cu130 on an RTX 5080.
The template baseline runs on CPU; the documented DINO experiment/demo path uses CUDA.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0+cu130 torchvision==0.26.0+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-expanded.txt
python setup_sources.py
python bootstrap_model.py
python download_data.py
python prepare_data.py
```

The setup scripts pin upstream sources and verify downloaded assets.
`requirements-expanded-lock.txt` records the expanded experiment environment;
`requirements-repro-lock.txt` records the core environment. Data, sources, model
weights, and caches are created locally and excluded from version control.

## Core experiments

```powershell
python run_suite.py --stage full
python audit_results.py --stage full
python final_analysis.py
python benchmark_efficiency.py
python final_figures.py
python compare.py --category candle --shot 1 --seed 0
```

The full suite evaluates five methods: RGB template, full AnomalyDINO, random 25%
memory, grouped coverage 25%, and foreground-budgeted coverage 25%. It uses:

- The official VisA `1cls` split for candle, capsules, cashew, chewinggum, fryum,
  and pipe_fryum.
- 1/2/4/8 normal references and three matched deterministic selections, seeds 0/1/2.
- Twenty separate normal training images per category for the 95th-percentile
  decision threshold. Calibration images never enter the reference bank.
- Frozen DINOv2 ViT-S/14, short edge 448, float32 features, and CPU FAISS.
- Image and native-resolution pixel AUROC, including normal-image zero masks.
  Categories are averaged within each seed; reported variation is population SD
  across the three seed means.

This produces 360 method/category/shot/seed configurations. Completed compatible
runs are skipped. Keep raw maps for later native pixel evaluation. Run experiment
and benchmark jobs sequentially; benchmark after other workloads finish.

## Representative visual results

These saved VisA predictions compare the official **Full DINO** bank with
**Balanced 25%** memory. Each figure shows the input, ground-truth defect overlay,
and both methods' heatmaps. `s` is the image anomaly score and `t` is the
category- and method-specific threshold: **NG when `s > t`, otherwise OK**.
Brighter heatmap regions indicate a stronger anomaly response.

### Detected defect

Cashew, 8-shot, seed 0: both methods detect the defective image and respond near
the annotated blemishes. The compressed bank preserves this successful detection.

![Cashew defect: input, ground-truth annotation, and Full DINO versus Balanced 25% heatmaps with NG decisions](docs/images/cashew_detected_defect.png)

### Correctly accepted normal image

Candle, 8-shot, seed 0: both methods return OK. The ground-truth mask is empty.
The heatmaps respond to legitimate product boundaries, while both image scores
remain below their thresholds.

![Normal candles: empty defect annotation and Full DINO versus Balanced 25% heatmaps with OK decisions](docs/images/candle_normal.png)

The two examples above are the lower-median-score images among the full bank's
correct predictions for their category and label. Heatmap display ranges are
fixed at zero to 1.5 times each method's calibration threshold; images are not
normalized separately.

### Difficult cases across all six categories

At 1-shot, seed 0, the gallery below shows each category's lowest-scoring
defective image under Full DINO. All six are missed by the full bank. Balanced
25% detects the selected capsules defect but still misses the other five.
Cyan insets enlarge the largest annotated defect region. These examples show
that compression can retain both useful responses and small-defect limitations.

![Six difficult VisA cases with input, defect annotation, zoomed regions, and paired full-bank and compressed-bank predictions](docs/images/difficult_cases.png)

After completing the core suite, regenerate the galleries from saved predictions:

```powershell
python -m extensions.qualitative
python -m extensions.qualitative_successes
```

The generated figures are saved under `outputs/extensions_20261125/qualitative/`.
Example images and masks are from VisA (CC BY 4.0); see [NOTICE.md](NOTICE.md).

## Optional extensions

The `extensions/` modules cover two-layer features, foreground-only memory,
memory-budget ablations, SSIM/ECC baselines, a synthetic-defect scoring head,
an extra-data autoencoder, 12-category evaluation, robustness, and selective
prediction. The autoencoder uses 128 normal training images and is a separate
training regime from the k-shot methods.

After completing the core suite:

```powershell
python -m extensions.prepare_extended_data
python -m extensions.run_dino --stage all --skip-pixel
python -m extensions.run_baselines --stage template --skip-pixel
python -m extensions.run_baselines --stage cae --skip-pixel
python -m extensions.run_baselines --stage synthetic --skip-pixel
python extensions/run_robustness.py --skip-pixel

python -m extensions.run_baselines --stage template --evaluate-only
python -m extensions.run_baselines --stage cae --evaluate-only
python -m extensions.run_baselines --stage synthetic --evaluate-only
python -m extensions.evaluate_completed --watch
python extensions/run_robustness.py --evaluate-only --pixel-mode native-all --metric-device cpu
python -m extensions.ext_evaluate --legacy
python -m extensions.evaluate_retained_template
python -m extensions.reliability
python -m extensions.conformal_supplement
python -m extensions.summarize_twelve_reliability
python -m extensions.analyze_threshold_transfer
python -m extensions.template_mechanism
python -m extensions.audit_template_mechanism --require-complete
python -m extensions.analyze_expanded --require-complete
python -m extensions.analyze_baselines

python -m extensions.benchmark_expanded
python -m extensions.benchmark_baselines
python -m extensions.profile_memory --run
python -m extensions.write_supplement
```

`--skip-pixel` separates inference from the later native pixel evaluation; complete
both stages before reporting results. Expanded outputs are written to
`outputs/extensions_20261125/`. The supplement and CSV tables are generated under
its `analysis/` directory. AP/AUPRO use native masks and unchanged scores;
reliability analyses retain the normal-calibrated thresholds.

Optional AnomalyCLIP/fusion adapters are provided in `clip_setup.py`,
`clip_method.py`, and `run_clip.py` under `extensions/`. They require authentic
official checkpoints and are not included in the reported experiments. Use
`python -m extensions.clip_setup --help` for asset setup and
`python -m extensions.run_clip --stage check` to verify local resources.

## Demo

After core inference has saved references and thresholds, launch the GUI or
process one image:

```powershell
python demo.py
python demo.py --image data/course_view/candle/test/bad/068.JPG --category candle --method balanced_memory
```

The demo returns an anomaly score, calibrated OK/NG decision, and heatmap. Select
the product category explicitly. For completed expanded configurations, calibrate
the interactive inference policy and launch the expanded demo:

```powershell
python -m extensions.demo_expanded --calibrate
python -m extensions.demo_expanded --list
python -m extensions.demo_expanded
```

## Code and checks

| Files | Purpose |
| --- | --- |
| `protocol.py`, `prepare_data.py` | Data splits, reference selections, calibration separation |
| `template.py`, `memory_selection.py` | Template baseline and memory selection |
| `run_experiment.py`, `run_suite.py` | Official AnomalyDINO adaptation and core experiments |
| `metrics.py`, `audit_results.py` | Metrics and experiment consistency checks |
| `extensions/extra_metrics.py`, `extensions/ext_evaluate.py` | Native AP/AUPRO evaluation |
| `extensions/resource_validation.py` | Complete timing-grid and isolated-memory validation |
| `extensions/tests/` | Automated metric, calibration, and corruption tests |

```powershell
python -m pytest extensions/tests
python -m extensions.baseline_validation
python -m extensions.dino_validation --gpu
```

See [NOTICE.md](NOTICE.md) for upstream sources, pinned revisions, and attribution.
