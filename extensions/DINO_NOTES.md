# Frozen-feature DINO extensions

The new implementation preserves the original scripts and output directories.
Its configuration matrix is fixed in `EXECUTION_PLAN.md`; all added inference
records use `outputs/extensions_20261125/runs`.

The expanded setup and delivery guide is `README_EXPANDED.md`. The original
`README.md` describes the preserved core study; its earlier scope and timing
results should be read as historical records.

## Method definitions

| Tag | Mechanism | Formal added scope |
| --- | --- | --- |
| `dino_multilayer` | Concatenate independently normalized blocks 6 and 12 with equal cosine weights; 768 dimensions | Core six, 1/8 shots, seeds 0/1/2 |
| `dino_foreground` | Remove reference patches outside the official PCA foreground heuristic; keep official query mask | Core six, 1/8 shots, seeds 0/1/2 |
| `dino_multilayer_balanced25` | Two-layer features with 25% grouped foreground-budget coverage selection | Core six, 1/8 shots, seeds 0/1/2 |
| `balanced_r10`, `balanced_r50` | Change retained vector fraction to 10% or 50% | Core six, 8 shots, seeds 0/1/2 |
| `balanced_fg25`, `balanced_fg50`, `balanced_fg100` | Fix bank fraction at 25%; change target foreground allocation | Core six, 8 shots, seeds 0/1/2 |
| `coverage_global25` | Remove reference/rotation strata from 25% coverage selection | Core six, 1 shot, seeds 0/1/2 |
| `anomalydino`, `balanced_memory` | Original full bank and original 25% foreground-budget method | Additional six, 1/2/4/8 shots, seeds 0/1/2 |

Blocks are indexed as `(5, 11)` in code. Each layer is normalized separately,
concatenated with square-root weighting, and normalized again. Nearest-neighbor
squared L2 distance divided by two therefore corresponds to the average cosine
distance of the two layers. The final layer supplies the PCA masks for every
method. The image score retains the official mean-top-1-percent aggregation.
No per-image score normalization is introduced.

Foreground allocation targets can be limited by candidate availability; the
actual fraction is recorded in each `bank.json`. A completely empty foreground
bank raises an error rather than silently substituting a different algorithm.

The two-layer 25% bank has half the vector payload of the original single-layer
full bank, not one quarter: each vector has twice as many dimensions. Compare
`retained_bank_mib`, not just patch counts.

## Cache, randomness and resume

`DinoFeatureEngine` extracts frozen float32 features at resolution 448. Cache
keys include source-image content, rotation, layers, geometry, upstream source,
checkpoint and runtime versions. Synthetic images can be supplied as RGB uint8
arrays through `extract_array`; this returns last-layer features and patch-grid
shape. `use_cache=False` disables both cache reads and writes.

`CACHE_VERSION` is the explicit version of custom extraction semantics. Bump it
whenever decoding, preprocessing or custom feature extraction changes. Scoring
code alone is intentionally not included in the feature cache key, so changing
a scoring rule need not re-extract identical features. Formal run configurations
separately hash `dino_engine.py`, and incompatible outputs cannot be resumed.

The detector owns its NumPy PCA random stream and restores the external NumPy
state. Formal inference advances that stream in the original sorted order:
bad test images, held-out calibration images, good test images. A resumed
partial run replays the saved prefix and checks exact scores and raw maps.
Do not independently reseed every image. Benchmarks explicitly reset the stream
before identical calibration-query sequences.

The first 20 sorted normal training images remain calibration-only. References
come from the saved manifest and are checked for overlap. Completed-run resume
checks configuration, backbone identity, reference content hashes, prediction
keys and raw-map presence. The `complete.json` marker means inference completed;
native pixel metrics are stored independently in `metrics.json` by the evaluator.

## Verification and execution

The measured environment has one version-reporting discrepancy: importing NumPy
reports **2.0.1**, while installed distribution metadata reports **2.0.0**. Both
observations are saved in
`outputs/extensions_20261125/runtime_import_versions.json`. No package was changed
during the experiments. The expanded reproduction lock pins the imported version,
`numpy==2.0.1`; the original core lock and frozen experiment/profile plans retain
their historical values. In particular, a profile plan's `packages.numpy` value
of `2.0.0` records distribution metadata, not the imported module version. This
documentation correction does not establish fresh-environment reproducibility;
the expanded lock has not been independently reinstalled and checked.

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m extensions.dino_validation
.\.venv\Scripts\python.exe -m extensions.dino_validation --gpu
.\.venv\Scripts\python.exe -m extensions.run_dino --stage all --dry-run
.\.venv\Scripts\python.exe -u -m extensions.run_dino --stage all --skip-pixel
```

The anchor validation uses 32 full/compressed configurations and 96 predictions,
including all core categories and 1/8 shots. Its saved result checks bitwise raw
maps and scores against the old implementation; all 16 compressed selection
hashes also match. This is a parity audit, not an assertion that all original
test inputs were rerun. The original full 1/2/4/8-shot protocol remains reusable.

`ext_evaluate.evaluate_run` computes native image and pixel metrics from raw
maps, includes all normal test images, and uses AUPRO FPR limit 0.30. Cached
per-query times in the formal records are diagnostic and must not be used as
end-to-end latency claims.

## Isolated efficiency measurements

Only run these after competing CPU and GPU experiments stop:

```powershell
.\.venv\Scripts\python.exe -m extensions.benchmark_expanded
.\.venv\Scripts\python.exe -m extensions.profile_memory --run
```

The latency benchmark compares seven methods on six categories at 8 shots,
seed 0, with the same 20 held-out normal calibration queries. It discards one
warmup round and measures three interleaved rounds. Feature caches are disabled;
single-layer methods extract only the final block. It includes image loading,
preprocessing, fresh frozen features, PCA, CPU FAISS and score aggregation.
Native rendering and metric calculation are outside the latency measurement.
Its CPU RSS is diagnostic because comparison banks coexist in the process.

An interrupted latency attempt is archived before restarting all bank builds,
warmup rounds and measured rounds. Saved rows from different sessions are never
combined. GPU query-peak summaries exclude warmup rounds; warmup and construction
records remain available separately. A process guard rejects other Project2
Python workloads before initialization and each category while excluding the
current launcher's ancestors. Actual OpenCV, PyTorch and FAISS thread counts
must each equal four. This premeasurement correction and its CPU-only checks are
recorded in `outputs/extensions_20261125/efficiency_preflight_amendment.json`.

The separate memory profile starts a fresh worker for each of the 42 method /
category cells, with one backbone and one bank. It records imports, CUDA
context, model load, bank build and query phases. CPU process RSS is sampled
every 10 ms; Windows `peak_wset`, when available, supplies the process-lifetime
high-water mark. Windows phase endpoints remain cumulative, while phase RSS
peaks are sampled and may miss shorter transients. The lifetime peak can be
dominated by model loading; inspect query-end RSS and build-phase sampled peaks
alongside it. A single memory run per cell supports descriptive comparisons.

CUDA allocated and reserved peaks cover the PyTorch allocator, not all driver
or context memory. Vector payload, process RAM and CUDA memory are separate
quantities. Fresh processes do not imply flushed operating-system file caches.
Memory-profile phase durations are diagnostic; use the interleaved benchmark
for latency comparisons. Running `profile_memory` without `--run` saves the
fixed protocol without importing torch or starting GPU work.

Read the accompanying `memory_profiles/INTERPRETATION.md` under the expanded
output directory for counter definitions and the runtime-version discrepancy.
