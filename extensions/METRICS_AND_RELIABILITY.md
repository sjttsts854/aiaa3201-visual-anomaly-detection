# Supplementary metrics and reliability

Formal supplementary runs use native-resolution pixel AUROC, pixel average
precision (AP), and AUPRO. Image AP treats an anomalous image as positive; pixel
AP treats an anomalous pixel as positive. AP is the non-interpolated average of
precision weighted by recall increments. Pixel metrics pool all test pixels,
including the all-zero masks of normal test images. Scores retain one shared
scale across images: no per-image normalization is performed.

AP depends on positive prevalence: the anomalous-image fraction for image AP,
and the anomalous-pixel fraction for pixel AP. Values describe the declared
benchmark composition; they do not directly predict precision at a different
industrial defect prevalence.

For AUPRO, each 8-connected ground-truth defect region has equal weight,
irrespective of its size. The horizontal axis is the false-positive rate across
all negative test pixels. The area is integrated up to FPR 0.30, with linear
interpolation if a tied-score segment crosses 0.30, and divided by 0.30. This
implementation evaluates every distinct positive score with exact strict and
inclusive negative counts. Negative-only thresholds lie on horizontal ROC/PRO
segments, so they can be omitted without changing area. AP uses endpoint
precision for each complete tied-score group. There is no histogram binning or
threshold subsampling. Input precision is preserved through float64 conversion.

The two-pass implementation stores positive scores and weights, then sorts one
image's negative pixels at a time. It therefore avoids a multi-gigabyte global
sort of all native pixels. Tests compare its AUROC and AP against scikit-learn
and its AUPRO against a full threshold enumeration, including tied scores,
unequal region sizes, extreme rankings, and normal images. Every original
full-bank and balanced-bank run additionally checks recomputed native AUROC
against the preserved original, with absolute tolerance 2e-12.

Definition reference: [Anomalib's MVTec-derived AUPRO reference](https://github.com/open-edge-platform/anomalib/blob/main/tests/unit/metrics/aupro/aupro_reference.py).
The project implementation is independent; finite threshold sampling used by
some other implementations can produce small numerical differences.

## Evaluation interfaces

```python
from extensions.ext_evaluate import evaluate_run

metrics = evaluate_run(
    run_dir, manifest['categories'][category], manifest['data_root'], category,
    pixel=True, rendering='dino',
)
```

Inputs are `predictions.json` (all `good/name`, `bad/name`, and
`calibration/name` entries with `score` and `seconds`) and test-only
`raw_maps/{good,bad}/{stem}.npy`. The `dino` renderer is the preserved official
`dists2map`: native resizing and sigma-4 smoothing. The `dense_smoothed`
renderer only resizes an already-smoothed dense map, for methods whose declared
post-processing requires it. Each output has an input/configuration/code
signature; an existing metric is reused only when that signature matches.

`evaluate_pixels_native_streaming(pairs)` accepts a repeatable callable yielding
`(prediction, mask)`. A third element, `valid_support`, excludes known invalid
geometric borders. In that case components are defined on `mask & valid_support`,
and both positive and negative counts exclude invalid pixels. Such geometric
results must state this evaluation support explicitly.

`evaluate_pixels` additionally supports an explicitly labeled max-side-256
diagnostic raster. Its outputs are **not** the formal native metrics. A real
candle diagnostic showed that reducing the evaluation raster changed the number
of connected components from 714 to 308; this is why the formal extension uses
the native evaluator. The diagnostic files remain for transparency.

## Reliability and direction F

The primary binary decision keeps the prescribed threshold: the 95th percentile
of the first 20 sorted held-out normal-training scores, with NG iff the score
strictly exceeds it. These calibration images do not enter the memory bank.
The same original 20 held-out scores also supply the optional review policy
and conformal sensitivity analysis; no extra calibration images are introduced.

The optional review policy uses a fixed confidence heuristic:

`abs(score - threshold) / IQR(normal_calibration_scores)`.

The primary review band is 0.25; bands 0, 0.5, and 1.0 are predeclared sensitivity
analyses. Images inside the band receive `UNCERTAIN`; the binary OK/NG result
remains separately available. This margin is not a probability. Wider review
bands defer more images and can reduce accepted error, but do not correct
confidently missed defects. The risk-coverage curve accepts complete equal-
confidence groups, avoiding label-dependent tie breaking. AURC uses the exact
right-step integral over all tie groups. Plots alone use a shared display grid.

Empirical accepted risk is the fraction of incorrect binary decisions among
accepted images; accepted accuracy is one minus that risk when coverage is
nonzero. Both depend on the benchmark class prevalence and on the class mixture
remaining after rejection. A lower accepted risk therefore need not improve
defect-conditional FNR, nor imply the same accuracy under deployment prevalence.
The separately reported accepted-class FPR/FNR expose this distinction.

Reported operating points are separated into:

- calibration-only thresholds and their observed test FPR/FNR;
- test-ROC FNR at FPR at most 1%, 5%, and 10%, which uses test labels strictly for
  evaluation and is never used to choose a deployed threshold;
- accepted risk, coverage, accepted-class FPR/FNR, and deferred class fractions
  for fixed review bands.

In particular, “FNR at 5% FPR” means the lowest empirical FNR among observed
test-ROC thresholds with **FPR at most 5%**, not necessarily exactly 5%. Finite
normal-image counts and score ties limit attainable operating points; the
achieved FPR is recorded explicitly, without interpolating an operational
threshold. Finding this point uses test labels and is an evaluation-only
ranking diagnostic, not a deployable threshold learned without labels. The
actual OK/NG threshold continues to use only the prescribed 20 normal scores.

The existing test results had already been inspected before these supplementary
analyses. This is disclosed in each protocol. No test label selects the margin,
threshold rule, confidence function, or alpha, and all 360 original configurations
are retained. Twenty normal calibration samples do not make a nominal 5% target
an empirical 5% false-alarm guarantee.

**Finite-sample interpretation.** For 20 ascending scores, NumPy's default
`linear` percentile uses zero-based index `(20-1)*0.95 = 18.05`, giving
\(\tau=0.95X_{(19)}+0.05X_{(20)}\); see the
[NumPy2.0 quantile specification](https://numpy.org/doc/2.0/reference/generated/numpy.quantile.html).
In an IID Uniform[0,1] toy with an independent normal test score,
\(E[X_{(k)}]=k/21\), so the marginal false-alarm probability is
\(1-E[\tau]=1-19.05/21=13/140=9.285714\%\).
Using the maximum instead gives \(1/21=4.761905\%\). These expectations average
over random calibration sets; they do not bound every realized set's FPR.

For a general IID continuous score CDF \(F\), interpolation in score space is
not linear in CDF space, so9.285714% is not a distribution-free value. Only the
marginal bounds \(1/21\le E[1-F(\tau)]\le2/21\) follow from
\(X_{(19)}\le\tau\le X_{(20)}\). The project's first20 sorted training normals
are not established to be exchangeable with normal test scores, so these are
not project guarantees or an attribution of its observed FPR excess. No policy
is changed. The exact derivation and a fixed-seed20,000-set Uniform sanity
check are saved in `reliability/calibration_order_statistics.json`, reproducible
with `python -m extensions.calibration_order_statistics`; the toy reads no
project data and is not a VisA experiment.

The optional `conformal_supplement.py` separately evaluates the fixed rank
p-value `(1 + count(calibration_score >= score)) / 21`. At alpha 0.05 this means
NG only above the maximum calibration score; at alpha 0.01 no NG is attainable.
It preserves the teacher rule as primary. Exchangeability is unverified for the
sorted calibration split and possible normal train/test shift, so the marginal
conformal theorem is not asserted as a guarantee for these data. It also would
not be a guarantee conditional on the particular realized calibration set.
Holding the 20 normals out of fitting prevents calibration/reference overlap;
it does not establish the normal calibration/test score exchangeability required
by the optional conformal theory.

Theory reference: [Bates et al., Testing for Outliers with Conformal p-values,
Annals of Statistics 51(1):149-178, 2023, Eq. (3)](https://arxiv.org/abs/2104.08279).
Our anomaly-score sign is the reverse of the paper's inlier-score convention.

## Reproduction

For a fresh source-only checkout, first prepare the data and finish the original
experiment suite. That suite supplies the original predictions, manifests,
metrics, and retained maps required below. From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pytest extensions/tests/test_extra_metrics.py extensions/tests/test_ext_evaluate.py extensions/tests/test_conformal_supplement.py -q
.\.venv\Scripts\python.exe -m extensions.reliability
.\.venv\Scripts\python.exe -m extensions.conformal_supplement
.\.venv\Scripts\python.exe -m extensions.ext_evaluate --legacy
.\.venv\Scripts\python.exe -m extensions.evaluate_retained_template
```

Legacy reliability outputs are under
`outputs/extensions_20261125/reliability/`. The separate optional rank analysis
is under its `conformal/` subdirectory. Native supplementary metrics for full
and balanced legacy banks are under
`outputs/extensions_20261125/optional_legacy/`, never in original result folders.

The **fresh retained-map route** covers the RGB8-shot grid (six categories,
three seeds: 18 runs). It checks that every run and test map exists before any
evaluation or output write. It reads the original arrays through the frozen
shared evaluator, records their SHA256 values in
`optional_legacy/template/.../retained_maps.json`, and checks native pixel AUROC
against each original run. It writes the same canonical per-run `metrics.json`
locations and an18-run `optional_legacy/template/summary.json`. The SHA256 records
identify the freshly retained input bytes; they do not claim historical
restoration parity. This command needs no `outputs/pruned_template_maps.json`,
never generates one, and refuses to replace existing historical recovery results
or unrelated supplementary metrics. CPU evaluation uses two threads. Guard and
small-fixture integration tests can be run with:

```powershell
.\.venv\Scripts\python.exe -m pytest extensions/tests/test_evaluate_retained_template.py -q
```

The **historical recovery route** is separate. On the original development
machine most RGB dense maps had been pruned, and the saved
`outputs/pruned_template_maps.json` preserves their original checksums. Only
with that authentic pruning manifest and the original experiment records, use:

```powershell
.\.venv\Scripts\python.exe -m extensions.recover_template_metrics
```

That frozen command recomputes the unchanged template, checks all calibration
and test scores for exact equality, verifies every generated test map against
its retained original or saved original SHA256, and removes its bounded
temporary maps after successful native evaluation. Its historical proof is
`optional_legacy/template/.../recovery.json`. The published development results
used this route: 2,880 original map hashes and3,240 scores were verified. The
fresh route must not fabricate a pruning manifest or a `recovery.json` to mimic
that evidence. Both routes preserve original inference times and write no
original result files; neither is additional model training. They are
alternatives, not commands to run successively into the same output directory.
Other-shot RGB AP/AUPRO entries remain absent unless separately evaluated over a
complete declared grid.

The formal DINO queue can be evaluated in three disjoint CPU processes after or
alongside inference. Start each of the following in a separate terminal, with
`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `OPENBLAS_NUM_THREADS` set to `1`:

```powershell
.\.venv\Scripts\python.exe -m extensions.evaluate_completed --watch --threads 1 --shard-index 0 --shard-count 3
.\.venv\Scripts\python.exe -m extensions.evaluate_completed --watch --threads 1 --shard-index 1 --shard-count 3
.\.venv\Scripts\python.exe -m extensions.evaluate_completed --watch --threads 1 --shard-index 2 --shard-count 3
```

The three shard state/summary files live under
`outputs/extensions_20261125/evaluation/dino_all_shard{0,1,2}of3/`. A run becomes
eligible only after `complete.json` exists. Each worker waits if less than 8 GiB
RAM is available. A stale `pixel_evaluation_pending` field in an inference marker
is not evidence that evaluation remains pending: inspect the signature-bearing
`metrics.json` instead. Do not run overlapping shard partitions concurrently.
Cached inference times and evaluator wall times are diagnostic; controlled
latency benchmarks must run separately after these CPU workers stop.

For the **historical development records**, after all three shards and the
legacy/recovery commands complete, `python -m extensions.audit_native_evaluation`
verifies 360 new DINO,
144 original full/balanced, and 18 original RGB8-shot native records, records
their metric-file SHA256 values, and checks unchanged evaluator code, native
raster, all test images, AUPRO limit, original AUROC parity, and deterministic
RGB recovery. The audit is written to `evaluation/dino_native_audit.json`.
Its scope excludes the separate new baseline and robustness queues. This frozen
historical audit explicitly requires the authentic RGB `recovery.json` proofs;
it is not a fresh retained-map audit and is not a required fresh-checkout
command. For fresh retained-map reproduction, successful completion is recorded
by its18-run `summary.json`, common per-run evaluation signatures, and
`retained_maps.json` source/code/metric checksums. Do not synthesize historical
recovery files to satisfy the historical audit.

`python -m extensions.summarize_twelve_reliability` subsequently summarizes the
unchanged binary/review policies over all288 full/balanced configurations
(12 classes, four shot counts, three seeds). It saves
`reliability/twelve_class_summary.json` and `twelve_class_findings.md`, with
source metric SHA256 records. The separate `analysis/threshold_transfer/`
analysis supplies the8-shot calibration-quantile and empirical-ROC diagnostics;
the twelve-class reliability summary cross-references those results.
