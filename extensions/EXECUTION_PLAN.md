# Expanded project execution protocol

Recorded 2026-11-25, Asia/Shanghai. This expansion is designed after the original
six-category results have already been inspected. New settings below are fixed
before expanded test evaluation; test results will not select hyperparameters.

## Preserve the completed core

The original 360 runs, original reference manifest, scripts, PDF and submission
archives remain intact. New experiments use outputs/extensions_20261125. The
existing six-category 1/2/4/8-shot x seeds 0/1/2 protocol stays the primary anchor.
The previous report is retained as the completed core version. Expanded report
and bundles will be separately named until their checks pass.

## Fixed expansion matrix

1. Template ablations: SSIM, translation ECC+RGB, ECC+SSIM; six required
   categories, 1 and 8 shots, seeds 0/1/2 (108 configurations).
2. CAE: compact convolutional reconstruction, up to first 128 eligible normal
   training images per category, 15 fixed epochs, seeds 0/1/2 (18 fits). This is
   explicitly an extra-normal-data regime, not a matched few-shot method.
3. Synthetic head C: CutPaste-inspired pseudo-defects from the selected references,
   16 synthetic images/reference, frozen DINO final-layer features, balanced
   logistic head; six categories, 1/8 shots, seeds 0/1/2 (36 fits).
4. A: normalized concatenation of DINO layers 5 and 11; six categories,
   1/8 shots, seeds 0/1/2. Original last-layer query PCA mask remains unchanged.
5. B: normal-reference foreground suppression; same formal scope as A.
6. A+E: two-layer features with balanced 25% memory; same formal scope as A.
7. E budget: balanced retention 10/25/50/100%, six categories, 8 shots,
   seeds 0/1/2. Existing25%/100% results reused only after parity verification.
8. E foreground allocation:25/50/75/100% foreground target at25% bank budget,
   six categories,8 shots,seeds0/1/2;75% already exists. Global-versus-grouped
   coverage ablation uses1 shot,all six categories,seeds0/1/2 to bound exact
   farthest-first construction cost.
9. Twelve-category extension: full and balanced25% AnomalyDINO at1/2/4/8 shots,
   seeds0/1/2; reuse verified legacy6 results and evaluate remaining6 categories.
10. AnomalyCLIP: official MVTec-trained VisA-target checkpoint and official CLIP
    weights; primary official518 square resolution,448 square sensitivity. No
    VisA fitting or test-label prompt selection. D is fixed equal-weight image
   score fusion with scales estimated from a separate32-normal development pool
   (sorted training indices44:76, disjoint from the first20 demo-calibration
   images and all24 candidate references). This is an extra-normal-data extension;
    localization inherits DINO unless a separately specified map-fusion study is
    completed. Missing official assets are blockers, never random substitutes.
11. F: all360 original runs; fixed confidence margin band0.25, sensitivity bands
    reported without changing primary. Test ROC operating points and deployed
    calibration thresholds are separately identified. Runtime may reject as
    UNCERTAIN; all accepted-risk/coverage results include counts.
12. Robustness: all6 categories,8 shots,3 seeds,full/balanced; brightness0.7,
    noise std0.03,blur sigma1,rotation-10deg are formal level1. Level2 sensitivity
    uses seed0 all6categories (brightness1.3,noise.06,blur2,rotation+10deg).
    Clean thresholds are reused. Geometric masks transform together; invalid
    reflected-fill pixels are excluded from segmentation evaluation.

## Evaluation and execution

- All official test images are included, including normal zero masks. Extra AP
  and AUPRO use exact native-resolution streaming evaluation,8-connected regions,
  equal weighting per region,FPR limit0.30. No per-image score normalization.
- Core6 and optional12 results stay separate. Macro category means and paired
  seed differences are reported. Three seeds do not establish equivalence or
  statistical significance by themselves.
- Cache hits and CPU FAISS times are diagnostic only. A separate repeat-controlled
  benchmark must include fresh feature extraction for end-to-end latency claims.
- One shared GPU queue. CPU feature search/evaluation jobs may run sequentially;
  isolated final timings run after competing experiment jobs stop.
- Every failed or interrupted configuration is retained with explicit status.
- Reproducibility checkpoints hash source, references, weights and configurations.
- Disk use is monitored. The project started with approximately71.6GiB free on C:.
  Frozen features are reusable; large native raster maps are reconstructed from
  retained patch maps. Only generated temporary caches may be removed.

## Deliverables

Expanded source/README, full experiment records and limitations; a6-8-page CVPR
body plus references; separate repository supplement; runnable demo, measured
walkthrough and anomaly_demo_expanded.zip; local publication-ready bundle.
Author fields remain blank. GitHub/arXiv publication waits for user confirmation.

## Initial validation

- Original360 metadata/image-metric audits passed in the preceding review.
- All288 DINO raw-map configurations passed; one200-image native pixel AUROC
  was independently recomputed and matched exactly.
- All12 official data categories available offline;10821 image rows verified.
- New DINO engine full-bank first-query score/map parity is bitwise exact;
  cache extraction parity,100%retention and RNG isolation checks passed.
- New template/CAE/synthetic CPU tests and exact pixel metric tests passed.
- Initial AnomalyCLIP shell downloads fail with Windows socket permission10013;
  browser access was subsequently denied by a saved permission policy. The user
  requested proceeding with the remaining experiments. AnomalyCLIP and D remain
  implemented but unevaluated; no workaround download is attempted.

## Pre-experiment amendments

- Before synthetic-head formal inference, use logistic decision logits rather
  than float32 sigmoid probabilities to avoid saturation/tied rankings. The
  fixed head, labels, synthetic images and fitting scope are unchanged. Separate
  adapter/source hashes preserve already-completed template implementation.
- DirectionD development scales use32 separate eligible normals as specified
  above; the prescribed20 normals remain reserved for demo threshold calibration.
- Interactive DINO demo thresholds are separately recomputed using its per-image
  PCA-reset policy on the same20 normal calibration images; formal batch scores
  and thresholds remain unchanged.

## Additional mechanism follow-up after clean-result inspection

This follow-up was added after the clean template results were available, before
running the new perturbations. It addresses the originally requested question
of whether alignment and SSIM reduce pose/illumination false alarms. It is not
claimed to have been part of the initial frozen grid, and it does not choose a
new primary method or threshold.

- Four fixed template variants: original RGB, SSIM, ECC+RGB, ECC+SSIM.
- All six required categories, 8 shots, seeds 0/1/2, every normal test image.
- Three fixed conditions: clean control, brightness factor 0.7, and translation
  (+3% image width, -3% image height) with reflected padding. The sign/magnitude
  is fixed here, with no search over perturbation settings.
- Reuse each method's unchanged clean20-normal95th-percentile threshold.
  Report FPR and paired changes from clean, with equal-category macros per seed.
- This normal-only diagnostic cannot establish false-negative performance,
  localization robustness, or a general benefit for other perturbation strengths.
- 216 configuration records include72 clean controls and144 perturbed records;
  they are separate from882 clean runs and228 DINO robustness configurations.
- CPU only, at most2 threads, no additional fitting or saved anomaly maps.
  Preserve all fixed outcomes. Code/output/provenance remain independently named.

The additional12-class threshold-transfer analysis likewise inspects existing
fixed scores post hoc. Its diagnostic test-ROC operating points never replace
the prescribed normal-calibration deployment threshold.

## Isolated-measurement preflight amendment

Before any expanded timing or fresh-process memory measurement, independent
source review identified mismatched OpenCV thread budgets and an interruption
resume risk in the DINO timer. The final timing procedures use four OpenCV,
PyTorch/BLAS and FAISS threads. Interrupted timing partials are retained but all
warmup/build/query rounds restart in a single new attempt; sessions are never
combined into a final timing result. Query GPU peaks summarize measured rounds,
with warmup rows retained separately. Model fitting, scores and formal accuracy
results are unchanged. The frozen fresh-process profiler already used four
threads and remains unchanged; the controller provides its quiet-run gate.

The synthetic-head timing retains export of DINO blocks5/11 while consuming
block11 to match its frozen checkpoint identity. This actual implementation
cost is disclosed, not optimized after observing test results. Counter fields
with historical `_mb` names still divide bytes by2**20 and are reported as MiB.

See `efficiency_preflight_amendment.json`,
`benchmark_baselines_premeasurement_amendment.json`, and the independent11-check
`efficiency_preflight_review.json` under `outputs/extensions_20261125/`.

## Post-hoc geometric-padding mechanism diagnostic

After completing all228 image-score configurations, rotation-plus-fit-to-canvas
scaling showed large false-alarm increases. Before computing this follow-up,
fix the scope to primary rotation_s1, full/balanced methods, six categories,
seeds0/1/2 (36existing configurations). Report both fully-valid and majority-valid
patch-support rules (72derived score variants); do not select a best rule.

Support fractions follow the exact short-edge448 and top-left14-multiple crop.
Excluded patch scores become zero; top1% still uses the original full-grid count.
Clean20-normal thresholds remain unchanged. First verify that saved raw-map
aggregation reproduces official scores and all-valid support preserves clean
scores. Report imageAUROC/AP/FPR/FNR and support fractions only, with all raw
identities and attempts retained. No GPU inference, model fitting, primary-score
replacement or new localization claim is involved. This is a post-hoc diagnostic
of the composite synthetic perturbation, not a general deployable improvement
or an isolated causal test of real camera pose.
