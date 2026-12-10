# Optional baselines and synthetic patch head

This implementation is isolated from the original baseline source and result directories. The frozen run manifest is `outputs/extensions_20261125/manifest.json`. The current queue files and per-run status files determine completion; the commands below are not evidence that a run has finished.

| Method tag | Fixed experimental scope | Training/reference regime |
| --- | --- | --- |
| `template_ssim` | Six required classes, 1/8-shot, seeds 0/1/2: 36 runs | Exactly the matched normal references |
| `template_ecc_rgb` | Same 36 runs | Exactly the matched normal references |
| `template_ecc_ssim` | Same 36 runs | Exactly the matched normal references |
| `normal_cae` | Six required classes, seeds 0/1/2: 18 runs | First 128 eligible normal training images; separate extra-data regime, directory marker `shot_0` |
| `cutpaste_head` | Six required classes, 1/8-shot, seeds 0/1/2: 36 runs | Exactly the matched normal references; 16 synthetic images per reference; frozen DINOv2 |

These optional experiments do not replace or imply completion of the original six-class 1/2/4/8-shot, three-seed protocol. The CAE has a different normal-data budget and must be labeled separately in tables.

## Shared geometry and evaluation

All three template variants and the CAE use the original RGB loader: bicubic resize to shortest edge 448, then top-left crop to multiples of 14, float32 RGB in [0,1]. Synthetic features use the official DINOv2 preprocessing at shortest edge 448. Reference identities are taken from the shared manifest; the first 20 sorted normal training images never enter fitting or reference banks.

The image score is the mean of the top 1% of raw-map elements. Dense template and reconstruction maps receive Gaussian smoothing with sigma 1 before this aggregation. Native pixel evaluation uses the shared evaluator: bilinear resize followed by Gaussian sigma 4. It includes every normal test image with its all-zero mask, never normalizes scores separately per image, and reports image AP, pixel AP, pixel AUROC, and AUPRO at FPR <= 0.30. The demo threshold is the 95th percentile of the 20 held-out normal calibration scores. Native pixel-map rendering is excluded from core prediction latency and stated explicitly in the benchmark plan.

## Template ablations

The closest reference is selected by mean unaligned RGB absolute difference, as in the original template baseline. `template_ssim` changes only the discrepancy map to RGB SSIM dissimilarity, `(1 - mean(channel SSIM)) / 2`, using an 11x11 Gaussian window, sigma 1.5, `C1=(0.01)^2`, and `C2=(0.03)^2`. Local covariance is bounded by the local standard deviations for numerical stability.

`template_ecc_rgb` adds translation-only ECC alignment and keeps RGB absolute difference. `template_ecc_ssim` combines alignment and SSIM. ECC has 50 iterations, tolerance 1e-5, a 5-pixel Gaussian filter, and a maximum translation of 10% of either image dimension. Nonconvergence, nonfinite estimates, and excessive shifts explicitly fall back to the original unaligned reference. Invalid warp borders retain unaligned differences; SSIM's valid region is additionally eroded by its window size. Each prediction retains alignment status, and run resources contain fallback counts and reasons. Alignment is not assumed to improve performance.

Relevant primary descriptions: [SSIM](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf), [ECC](https://sites.google.com/site/georgeevangelidis/ecc), and [OpenCV 4.11 alignment API](https://docs.opencv.org/4.11.0/dc/d6b/group__video__track.html).

## Convolutional autoencoder

The compact network uses four stride-2 encoder convolutions with channels 16/32/64/64 and a mirrored transposed-convolution decoder, ReLU hidden activations, and sigmoid RGB output. There are no skip connections. Decoder output is resized to the input shape when needed. Training uses MSE, Adam at learning rate 0.001, batch size 8, and exactly 15 epochs; there is no early stopping or test-based model selection. All three seeds use the same first 128 eligible normal images, with seed-dependent initialization and batch ordering. cuDNN deterministic mode is enabled and benchmarking is disabled; cross-device bitwise identity is not promised.

Anomaly maps are channel-mean absolute reconstruction errors. This baseline can reconstruct anomalies or respond strongly to normal texture/pose changes; its inclusion evaluates that limitation rather than assuming reconstruction error is a reliable defect score. `cae.json` records exact image signatures, configuration, loss history, steps, fit time and peak training GPU allocation; `cae.pt` holds fitted weights. The inference-only loader is `ConvAutoencoderDetector.from_checkpoint(checkpoint_dir, device='cuda')`.

The loader restores weights and evaluation mode but inherits process-wide cuDNN settings. CUDA prediction must also apply the formal runtime policy, `cudnn.deterministic=True` and `cudnn.benchmark=False`, for the duration of each CAE prediction. The expanded demo uses a CAE-only context that preserves cuDNN enabled/TF32 settings and restores prior flags afterwards, so this policy cannot leak into DINO or synthetic-head inference. Merely setting flags while loading the checkpoint is insufficient if another method later changes them.

The recorded compatibility diagnosis in `outputs/extensions_20261125/demo/cae_runtime_diagnosis/diagnosis.json` found a maximum raw-map difference of approximately `2.01e-4` under the default nondeterministic policy, despite an image-score difference of only `3.34e-6`. Restoring the formal cuDNN policy recovered exact score/map equality for the checked checkpoint and image at both 2 and 4 CPU threads. No weights, formal results, scoring rule, or parity tolerance changed. This verifies the recorded local case; it does not promise bitwise identity across devices or library versions.

## Synthetic defects and lightweight scoring head (direction C)

The generator is CutPaste-inspired, not a reproduction of the full CutPaste training pipeline. It relocates a patch within a normal reference and applies fixed-range color changes: area fraction [0.02,0.12], log-uniform aspect ratio [0.5,2], gain [0.75,1.25], and per-channel offset [-25,25]. The synthetic pixel mask follows the same resize and crop as the DINO features. A patch is positive at mask occupancy >= 0.5, negative at occupancy 0, and otherwise excluded. Up to 128 patches from each class are sampled per synthetic image, plus up to 128 clean patches per reference.

The head fits L2-normalized last-layer DINOv2 ViT-S/14 features, a training-only StandardScaler, and balanced L2-regularized logistic regression with C=1 and at most 300 LBFGS iterations. The backbone is never tuned. Convergence and positive/negative patch counts are recorded; failed or nonconverged attempts are not silently removed.

Formal inference uses `SyntheticLogitHead` from `synthetic_logits.py`: raw classifier logits are aggregated before any sigmoid. This scoring rule was fixed before formal C experiments to avoid float32 sigmoid saturation and artificial ties. Logits are ranking values, not calibrated real-defect probabilities. The frozen fitting helper's metadata describes its original probability interface; the additional `synthetic_logits.json` is authoritative for the formal score transform and binds the adapter source, classifier weights, fit metadata, and actual feature identity.

The feature signature is SHA256 of `json.dumps(engine.identity, sort_keys=True).encode('utf-8')`. It binds DINO weights/source, model settings, library versions, and backend. Both runner and demo use `feature_identity_signature(engine.identity)`. Demo loading must use the matching CUDA engine with layers `(5,11)`; substituting a CPU engine or changing feature settings deliberately fails identity validation. The API is `SyntheticLogitHead.from_checkpoint(checkpoint_dir, engine.feature_extractor, feature_signature=feature_identity_signature(engine.identity))`.

Real-image frozen features reuse the shared cache; one-use synthetic arrays do not create cache files. Recorded formal C query times are therefore cached-feature scoring times, not end-to-end latency. The separate final benchmark always re-extracts features.

## Reproduction and scheduling

Run from the Project2 directory using the project virtual environment. GPU stages are sequential and must not overlap other GPU experiments. CPU native evaluation can be queued separately; it must stop before isolated timing.

```powershell
.\.venv\Scripts\python.exe -m extensions.baseline_validation
.\.venv\Scripts\python.exe -m extensions.synthetic_logits_validation

# Brief real-device check in the allocated GPU slot; separate from formal evidence.
.\.venv\Scripts\python.exe -m extensions.baseline_cuda_smoke

.\.venv\Scripts\python.exe -m extensions.run_baselines --stage template --skip-pixel
.\.venv\Scripts\python.exe -m extensions.run_baselines --stage cae --skip-pixel
.\.venv\Scripts\python.exe -m extensions.run_baselines --stage synthetic --skip-pixel

.\.venv\Scripts\python.exe -m extensions.run_baselines --stage template --evaluate-only
.\.venv\Scripts\python.exe -m extensions.run_baselines --stage cae --evaluate-only
.\.venv\Scripts\python.exe -m extensions.run_baselines --stage synthetic --evaluate-only

# Run only after all other inference/evaluation and timing processes have stopped.
.\.venv\Scripts\python.exe -m extensions.benchmark_baselines
```

`--categories`, `--shots`, and `--seeds` can restrict a diagnostic run; the default formal scope is fixed in the table above. Restricting a run does not constitute completing the full declared protocol. There is a 12 GiB free-space guard, atomic progress saving every 20 predictions, checkpoint reuse, and configuration/source identity checks. A mismatched existing experiment is rejected instead of overwritten.

## Outputs and timing interpretation

Runs are under `outputs/extensions_20261125/runs/{method}/{category}/shot_{k}/seed_{s}/`. Each contains `config.json`, `status.json`, `predictions.json`, raw test maps in `raw_maps/{good,bad}/*.npy`, `resources.json`, and `metrics.json`; trained methods also contain `checkpoint/`. Calibration scores are retained, while unnecessary calibration maps are omitted. Image-only metrics are preserved as `metrics_image_only.json` when native evaluation replaces them. CPU process RSS is sampled every 100 ms and is not an exact allocation peak. GPU statistics are PyTorch allocated bytes, not reserved memory, and are distinct from CPU RSS or vector storage. Counters with legacy `_mb` suffixes divide bytes by `2**20`; their actual unit is MiB, not decimal MB.

The isolated baseline benchmark covers the six classes, 8-shot seed 0 (CAE `shot_0`), and all 20 calibration images per class. It uses one warmup and three measured rounds, seeded method-block interleaving, identical query images, fresh C features, and CUDA synchronization. Reference preparation, model loading, and historical training times are reported separately. Inactive GPU models are parked on CPU outside timing, and GPU peaks reset per method block. CPU RSS still includes all prepared CPU models and is not a per-model memory estimate. Formal calibration scores are checked for agreement, and the benchmark refuses concurrent known project workloads. A six-category result has scope `formal six-category benchmark`; explicitly restricted diagnostic scopes must not be reported as full results.

Before any final timing run, the benchmark's OpenCV cap was aligned to 4 threads, matching its BLAS/PyTorch cap and the common DINO timing policy. This changes the isolated measurement procedure only: completed formal baseline experiments and the normal-only mechanism follow-up retain their original OpenCV 1 / BLAS 2 settings. The benchmark still checks every timed calibration score against the saved formal result with the original tolerances; a failed comparison stops measurement and saves the score differences, without loosening tolerances. The premeasurement amendment is recorded in `outputs/extensions_20261125/benchmark_baselines_premeasurement_amendment.json`.

The second premeasurement amendment matches cuDNN policy to each method's formal inference process. Initial model setup uses `deterministic=False`; before each timed method block, only CAE switches to `deterministic=True`, while C and the CPU methods use `False`. cuDNN benchmarking remains disabled for every method. These switches occur outside the timer, and both the planned policy and actual flags are saved per method. DINO's convolutional patch embedding therefore retains the same policy as formal C inference. This follows the recorded CAE runtime diagnosis and changes no checkpoints, features, scores, or parity tolerances. The evidence is in `outputs/extensions_20261125/benchmark_baselines_premeasurement_amendment_02.json`.

C timing preserves the implemented frozen feature identity: the engine exports blocks 5 and 11, while the head consumes only block 11. The additional block-5 normalization/export/copy overhead remains included in the measured query cost and is disclosed in the benchmark plan. The checkpoint, model feature identity, and inference rule are unchanged.

Run `python -m extensions.analyze_baselines` to regenerate descriptive category/seed tables, all CAE training traces, and the paired 1-to-8-shot synthetic-head comparison in `outputs/extensions_20261125/analysis/`. This reads existing results only and never fits or selects a model. Native groups remain marked pending until every run in the group has pixel metrics. The analysis separates observed patterns from possible explanations and preserves negative results.

The separate normal-only mechanism follow-up is run with `python -m extensions.template_mechanism --prepare-only`, then `python -m extensions.template_mechanism`, and audited with `python -m extensions.audit_template_mechanism --require-complete`. Its locked 216-record scope compares four template variants at 8-shot across six classes and three seeds: matched clean controls, brightness factor0.7 using the shared robustness operator, and one translation of(+3% width,-3% height) with reflected padding. It evaluates all360 normal test images using unchanged clean calibration thresholds. Every clean test/calibration score is checked for exact parity before reuse. It is explicitly a post-hoc mechanism follow-up with settings fixed before execution, cannot measure false negatives or localization, and is separate from the main clean and DINO robustness tables. Output plan, attempts, paired scores, findings and independently audited readiness are under `outputs/extensions_20261125/template_mechanism/`. External execution interruptions are retained separately from model/experiment exceptions.
