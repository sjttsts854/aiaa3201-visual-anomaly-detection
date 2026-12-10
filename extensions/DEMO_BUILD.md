# Expanded demo and recorded walkthrough

The project instructions require a runnable demo or recorded demonstration
accepting a product image and showing an image anomaly score, binary OK/NG, and
a pixel heatmap. The video and representative outputs belong in
`anomaly_demo.zip`. The supplied instructions do not specify a video duration.
The preserved original archive contains a 20-second, 300-frame, 15-FPS,
1280x800 MP4. The expanded walkthrough uses 48 seconds to show twelve actual
cases legibly: four seconds per case, 15 FPS, 1440x900, H.264/AVC in MP4.
The native Windows MSMF backend is preferred. A ten-frame full-resolution probe
decoded as actual `h264`, with an AVC configuration box and all ten frames
present; its evidence is `outputs/extensions_20261125/demo/video_codec_probe.json`.
If H.264 fails, the builder tries VP9 WebM and retains a clearly named MPEG4-Part2
MP4 fallback. It does not mislabel an MPEG4-Part2 file as browser-compatible H.264.

## Evidence and case selection

The application always displays the required OK/NG decision. UNCERTAIN is an
additional review option using the predeclared 0.25-IQR margin, never a
replacement for the required binary output. Neither score nor confidence is a
calibrated defect probability.

The recorded walkthrough uses the first sorted normal test image and first
sorted defective test image for each required category. These method settings
were fixed before viewing the resulting demonstration outputs:

| Category | Method | Normal references |
|---|---|---:|
| candle | Foreground-budget25% DINO | 8 |
| capsules | Multi-layer DINO | 1 |
| cashew | Foreground-suppressed DINO | 8 |
| chewinggum | SSIM template | 8 |
| fryum | Convolutional autoencoder | 128 extra training normals; shot0 |
| pipe_fryum | CutPaste-inspired synthetic logit head | 8 |

Every selected false positive, missed defect, and UNCERTAIN output is retained.
There is no search for appealing examples and no simulated successful result.
These twelve cases illustrate behavior; they do not estimate benchmark accuracy.
Ground truth is used only to annotate correct/incorrect outputs after scoring.

The video is rendered from saved real model predictions, **not a live screen
recording**. That distinction appears onscreen and in the video manifest. The
runnable GUI separately accepts arbitrary product-image files of the chosen
category. Template comparisons require matching product-image aspect ratios,
as in their formal evaluation; unsupported image geometry raises an explicit
error rather than silently changing preprocessing.

## Generate the actual demo predictions

Run from the full Project2 directory, after formal native-raster evaluation has
finished and the experiment controller grants the GPU stage:

```powershell
.\.venv\Scripts\python.exe -m extensions.demo_expanded --list
.\.venv\Scripts\python.exe -m extensions.demo_expanded --calibrate
```

This uses the existing checkpoints and normal reference images, with deployment
feature caching disabled. DINO query PCA resets to seed0 for each image. All
twenty held-out calibration images are rescored under that identical policy.
Their 95th percentile determines the independent demo threshold; formal batch
thresholds and results remain unchanged. The method never fits on those twenty
images. CAE is explicitly the 128-extra-normal training regime; no retraining
occurs during demo calibration.

For each configuration the command verifies the first defective image's raw
score/map against the formal first query. It also records the first normal
image; sequential-batch versus interactive-PCA differences are disclosed.
Only these verified examples establish parity, not every possible future image.
The chosen six walkthrough configurations save `walkthrough_good.png/.json`
and `walkthrough_bad.png/.json` next to their `demo_calibration.json` records.

Resuming reuses complete records only when source, weights, references, policy,
and runtime identities match. Changed assets require inspection and the explicit
`--overwrite-calibration` option. This does not overwrite formal experiments.

An actual checkpoint-parity check found that the initial CAE demo adapter had
not applied the formal experiment's `cudnn.deterministic=True` setting. The
unchanged checkpoint's image-score difference was3.34e-6, but its raw-map maximum
difference was2.01e-4 and failed the unchanged1e-5 tolerance. A controlled check
recovered bitwise-equal maps with the recorded deterministic policy. The demo
now applies each CAE configuration's cuDNN flags inside every prediction and
restores the caller's flags afterward. Models, fitting code and formal results
were unchanged. All46 earlier demo calibration records were archived, and
all114 configurations were rescored under the corrected, hash-bound adapter.
`cae_runtime_policy_amendment.json` and the diagnosis records preserve the cause,
source identities and measured checks; no old hash was silently rebound.

## Render and validate the video, without inference

```powershell
.\.venv\Scripts\python.exe -m extensions.demo_video --check-only
.\.venv\Scripts\python.exe -m extensions.demo_video
.\.venv\Scripts\python.exe -m extensions.demo_video --validate outputs/extensions_20261125/demo/package_expanded/demo_walkthrough_expanded.mp4
```

Equivalent video-only build:

```powershell
.\.venv\Scripts\python.exe -m extensions.package_expanded_demo --video-only
```

The builder requires all twelve genuine saved cases and refuses to skip missing
outputs. It verifies identity, the fixed first-image selection, image SHA256,
the score recorded during inference verification, the twenty-normal threshold,
and both binary/selective decisions. No GPU, network connection, model fitting,
or synthetic display data is used by this stage.

Outputs under `outputs/extensions_20261125/demo/package_expanded/`:

- `demo_walkthrough_expanded.mp4`: the 48-second H.264 walkthrough. If a codec
  fallback is needed, the primary filename is listed in `video_manifest.json`.
- `video_manifest.json`: input/calibration/image hashes, scores, decisions,
  frame intervals, video hash, codec, font hash, and software versions.
- `video_validation.json`: all 720 frames decoded successfully, with resolution,
  FPS, duration, actual decoded FOURCC, encoder/decoder backend and hash checks.
  H.264 MP4 validation additionally requires the AVC decoder-configuration box.
- `video_poster.png` and `video_storyboard.png`: first-frame preview and twelve
  scene thumbnails generated from the same real cases.

The same `--validate` command accepts the primary `.webm` filename if VP9 fallback
was needed. Byte-identical encoding is not promised across different OpenCV/codec/font
versions. The manifest records those versions and hashes the produced artifact.
The saved prediction inputs and decisions remain auditable independently.

## Package and verify the expanded deliverable

```powershell
.\.venv\Scripts\python.exe -m extensions.package_expanded_demo --check-only
.\.venv\Scripts\python.exe -m extensions.package_expanded_demo
```

Packaging requires all 114 registered seed0 configurations: nine few-shot
methods at1/8 references across six categories, plus six CAEs. Every included
configuration must have native AUROC/AP/AUPRO0.30, verified inference assets and
independent demo calibration. A smoke test cannot satisfy this gate.

The packager writes two identical archives:

- `submission/anomaly_demo_expanded.zip`
- `submission/expanded/anomaly_demo.zip` — the exact assignment filename.

The packaged installation entry point is `requirements-expanded.txt`, which
includes `requirements-expanded-lock.txt`; install the recorded CUDA torch pair
first as shown in README_DEMO.md. The NumPy pin2.0.1 reflects the imported runtime
version, while distribution metadata reported2.0.0. Both inventories are bundled
as runtime_import_versions.json and environment_versions.json under the recorded
outputs directory. Original locks remain for provenance, not the expanded
installation command. No runtime package was changed during this work, and a
fresh reinstall of the expanded lock has not been tested on this machine.

The original `submission/anomaly_demo.zip` remains unchanged. The expanded
archive includes code, dependency locks, official DINO weights/source, required
normal references, fitted CAE/synthetic checkpoints, native metrics, twenty
calibration score records, twelve example inputs, representative outputs,
video, storyboard, manifest and licenses. It excludes feature caches, all
calibration images, and the full test dataset. AnomalyCLIP and fusion are
explicitly unavailable because official assets remain blocked.

After extracting the expanded archive into a clean directory:

On Windows, use a short directory such as `C:\Users\<username>\cvdemo` and enter
its `anomaly_demo_expanded` folder. Deep parent directories can exceed the
Windows path-length limit for bundled upstream source. No registry/admin changes
are needed; the fresh-unpacked validator uses short project-local `tmp/p2v_*`
folders and checks path lengths before extraction. The advertised `C:\workspace`
root was rejected by the actual OS; that failed attempt is preserved and no
permissions were changed.

```powershell
python verify_package.py
python -m extensions.demo_expanded --list
python -m extensions.demo_video --validate representative_outputs/demo_walkthrough_expanded.mp4
python -m extensions.demo_expanded
```

ZIP CRC/SHA256 verification and video decoding are distinct from fresh-unpacked
model inference. The package metadata must record the latter separately after
it is actually run. Video rebuilding and recalibration need the full project
inputs; packaged inference needs only the bundled references and checkpoints.

## Fresh-unpacked inference verification

After the GPU controller authorizes the final demo stage, build the archive
once, then run the following from the full project:

```powershell
.\.venv\Scripts\python.exe -m extensions.demo_unpacked_validation --plan
.\.venv\Scripts\python.exe -m extensions.demo_unpacked_validation
```

The validator creates a new extraction directory and refuses to reuse an old
one. It checks the actual archive SHA256, verifies that
`submission/expanded/anomaly_demo.zip` is identical, validates all bundled
payload hashes, and runs a fresh `python -I` subprocess. That subprocess uses
the extracted module path and bundled references/checkpoints exclusively;
TORCH_HOME points to the extracted weights, frozen-feature caching is disabled,
and socket connections are blocked. It uses the installed dependency environment
but does not rely on the full project's code, training images, test dataset,
or feature/model cache for inference.

Ten fixed first-defect queries cover all ten deployed methods, including full
DINO, compressed/multi-layer/foreground variants, the CUDA synthetic logit head,
the CUDA autoencoder, and CPU SSIM/ECC templates. Real raw maps, native heatmaps,
and scores are saved from that isolated subprocess. Only after it exits does
the coordinator compare them with existing measured first-query evidence using
absolute tolerance1e-5. This is bounded example verification, not an exhaustive
guarantee for every image/configuration.

The final record is
`outputs/extensions_20261125/demo/unpacked_validation.json`. A successful record
contains `complete:true`, the exact `archive_sha256`, extraction location,
subprocess exit code, module-location evidence and per-case numeric agreement.
Failures retain `complete:false` and their error/traceback. The package metadata
is updated only after actual inference and comparisons succeed.
Child validation, all ten case JSONs, payload/video/environment provenance and
their hashes are copied back into `outputs/extensions_20261125/demo/unpacked_evidence_<hash>/`
before reporting completion, so the review evidence survives outside the short
temporary extraction directory. Failed attempts and partial extractions remain
preserved separately.

Do not rebuild either archive after this verification without repeating the
validation: even a harmless archive change invalidates its SHA256 binding.
