# Reading the isolated memory profiles

The fixed protocol covers seven DINO methods, six required categories, eight
reference images and seed 0. Each of the 42 workers starts a separate Python
process, loads one backbone, builds one bank, and evaluates the same 20 held-out
normal calibration images. Feature caching is disabled. Run this protocol only
after competing experiment and diagnostic processes have exited.

| Recorded quantity | Meaning | Interpretation limit |
| --- | --- | --- |
| `retained_bank_mib` | Float32 payload of retained reference vectors | Excludes Python, search-index bookkeeping, temporary arrays and model memory |
| `cpu_windows_peak_working_set_mib` | Windows process-lifetime working-set high-water mark | Cannot be reset per phase; model loading can dominate it |
| `cpu_sampled_rss_peak_mib` | Largest observed process RSS at 10-ms sampling intervals | Can miss shorter transients |
| Phase `sampled_rss_peak_mib` | Peak RSS observed within imports, context, load, build or query phase | Includes allocations retained from earlier phases |
| Phase `rss_after_mib` | Working set at the phase endpoint | Useful for inspecting resident memory after model load, bank build or queries |
| `cuda_allocated_peak_mib` | Peak allocated PyTorch tensor memory across measured phases | Excludes driver/context allocations outside the PyTorch allocator |
| `cuda_reserved_peak_mib` | Peak memory reserved by the PyTorch allocator | Includes allocator caching; not identical to active tensor payload |

The primary CPU peak uses Windows `peak_wset` when available, otherwise sampled
RSS. Per-phase Windows peak endpoints remain cumulative since process creation.
Fresh processes do not flush operating-system file caches or GPU driver state.
One profiling run per method/category supports descriptive memory comparisons;
phase durations are diagnostic. Use the separate repeated, interleaved benchmark
for latency claims. Its simultaneous comparison banks make its own CPU RSS
unsuitable for isolated per-method memory comparisons.

## Runtime version provenance

`protocol.json` records package versions through Python distribution metadata.
For NumPy this reports **2.0.0**, while the imported module reports **2.0.1**.
The complete side-by-side audit is saved in
`../runtime_import_versions.json` (relative to this directory). The measured
environment was not modified during the experiment sequence.

The frozen plan and its source/environment guards retain the original metadata
value. `requirements-expanded-lock.txt` in the project root pins the observed
imported runtime, `numpy==2.0.1`; the original core lock is preserved. This is a
provenance correction, not evidence of a package upgrade or a successful fresh
installation of the expanded lock. No model, scoring, caching or measurement
code was changed to make the two version strings agree.
