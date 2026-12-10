# AnomalyCLIP extension: provenance, protocol, and availability

## Scope

The adapter in `clip_method.py` calls the official AnomalyCLIP implementation;
it does not rebrand standard CLIP, random prompts, or a newly trained surrogate.
`clip_setup.py` installs and hashes the official source, prompt checkpoint, and
OpenAI CLIP backbone. Missing resources cause an explicit error before inference.

## Correct checkpoint for VisA

- Official repository: <https://github.com/zqhang/AnomalyCLIP>
- Official test command: <https://github.com/zqhang/AnomalyCLIP/blob/main/test.sh>
- Training command documenting the auxiliary data:
  <https://github.com/zqhang/AnomalyCLIP/blob/main/train.sh>
- Inference logic: <https://github.com/zqhang/AnomalyCLIP/blob/main/test.py>
- Paper: <https://arxiv.org/abs/2310.18961>

VisA evaluation uses
`checkpoints/9_12_4_multiscale_visa/epoch_15.pth`. Despite the filename suffix,
the corresponding command in `train.sh` uses `--dataset mvtec`.
The source README also specifies MVTec AD auxiliary training for datasets other
than MVTec AD. The neighboring checkpoint without `_visa` is trained on VisA
and must not be used to claim target-independent VisA evaluation.

AnomalyCLIP learns from auxiliary MVTec AD anomaly data, including labels and
segmentation supervision. It is therefore an externally supervised zero-shot
transfer comparison, not a method trained only on the selected VisA normal
references. No VisA reference, calibration, or test image fits its prompts.

## Backbone

The official implementation uses OpenAI CLIP `ViT-L/14@336px`.

- URL: <https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt>
- Expected SHA-256:
  `3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02`.

This URL/hash was also confirmed against the installed `open_clip/pretrained.py`
OpenAI model registry. The backbone's original pretraining uses OpenAI's large
image-text corpus; the task-specific learned prompts use MVTec AD.

## Evaluation settings

The observed official `test.sh` uses prompt length 12, text prompt depth 9,
compound text prompt length 4, final visual layer `[24]`, input size 518, and
DPAM at layer 20. `AnomalyCLIPPredictor` preserves those defaults. Multi-layer
inference can be requested explicitly and must be labeled as a separate variant.

The adapter loads the backbone and prompts in float32. Its preprocessing is a
518 x 518 square bicubic resize followed by CLIP normalization. The default is
not identical to AnomalyDINO's aspect-preserving short-edge-448 preprocessing;
this difference must be disclosed in comparisons. A 448 x 448 adapter variant
is available for resolution sensitivity, but still uses square geometry.

The image score follows the official global image/text abnormal-class softmax
at temperature 0.07. The pixel map follows the official selected-layer local
similarities, sum aggregation, and Gaussian smoothing (sigma 4). Returned maps
are already smoothed: resize once for the common evaluator and do not apply a
second DINO smoothing step. No per-image score or map normalization is applied.
The model's abnormal softmax is a ranking score; no calibrated probability claim
is made. A separate per-category 95th-percentile normal calibration threshold
provides the demo OK/NG decision.

## Setup and resume

From the Project2 root:

```powershell
python -m extensions.clip_setup --check-only
python -m extensions.clip_method --image data/course_view/candle/test/bad/068.JPG --device cuda
```

The resumable evaluation runner is separate from installation:

```powershell
python -m extensions.run_clip --stage clip --resolutions 518 448
python -m extensions.run_clip --stage dino-development --shots 1 8 --seeds 0 1 2
python -m extensions.run_clip --stage fusion --resolutions 518 448 --shots 1 8 --seeds 0 1 2
```

By default it evaluates the six required categories. Supply `--categories` with
all 12 names to use the extended manifest. Zero-shot CLIP is run only once per
category/resolution; it does not have reference-selection seeds. DINO/CLIP fusion
reuses these same CLIP outputs across matched DINO reference selections and does
not interpret them as independent CLIP repetitions. CLIP raw maps and all 20
normal calibration maps are retained under
`outputs/extensions_20261125/clip/{resolution}/{category}/raw_maps/`.

Online setup resolves the official repository to a full commit before downloading
the source archive. An already downloaded official source ZIP and CLIP backbone
can be supplied without network access:

```powershell
python -m extensions.clip_setup --source-zip PATH_TO_OFFICIAL_SOURCE.zip --base-weights PATH_TO_ViT-L-14-336px.pt
```

If a main-branch ZIP has no recoverable commit, its content remains pinned by the
archive SHA-256, per-file source hashes, and prompt-checkpoint SHA-256; a commit
must not be invented. Setup records the actual identity in
`third_party/AnomalyCLIP/SOURCE_VERSION.json`. Dependencies already found in the
working environment include torch, torchvision, numpy, scipy, Pillow, ftfy,
regex, and timm. The upstream source may require `thop`; setup/inference should
report any missing dependency explicitly rather than changing the working
environment silently.

## Direction D: calibrated fusion

`CalibratedScoreFusion` supports a predeclared equal-weight fusion. Each model's
image scores use a global location/scale calculated from 32 separate normal
development images (median and interquartile range). The fixed pool is sorted
training filenames at indices 44:76: it excludes the first 20 calibration images
and every reference selected across 1/2/4/8-shot and seeds 0/1/2. This is an
explicit extra-32-normal regime, not the original few-shot data budget. The two standardized scores
are averaged with a fixed 0.5 CLIP weight. No test labels select the weight or
normalization. Only after fitting these scales is the fused decision threshold
derived from the first 20 normal calibration images. Those 20 images do not fit
the score fusion or affect its ranking. The development runner restarts all 32
queries together after a partial run to preserve sequential PCA randomness.
The threshold's finite-sample limitations must be disclosed. This utility specifies
image-score fusion. The runner deliberately retains the unchanged DINO map and
pixel metric, labeling that choice in configuration and results. This isolates
the effect of text/visual image-score fusion and does not claim fused localization.
Joint runtime is not inferred from a measured arithmetic-only fusion call:
the sum of existing component timings is labeled an estimate until a complete
joint pipeline is separately timed.

## Availability observed on 2026-11-25

Official documentation and inference code were readable through web retrieval.
Executor downloads to GitHub, raw.githubusercontent.com, api.github.com, and
codeload.github.com were blocked with Windows socket permission error 10013.
The subsequent browser attempt and saved-policy retry were denied by the
existing permission policy. The user could not locate the permission setting
and explicitly requested proceeding with the remaining experiments. No further
download through alternate routes, mirrors, or shells is authorized.
At implementation time the official source and model binaries were absent.
Consequently the adapter was syntax-checked and its resource checks/fusion
utility tested on CPU, but no AnomalyCLIP model prediction or accuracy result
was claimed. `extensions/BLOCKERS.json` records the exact missing assets and
offline installation commands. Run `clip_setup --check-only` to inspect the
current machine state; installation/evaluation remains pending resources.
