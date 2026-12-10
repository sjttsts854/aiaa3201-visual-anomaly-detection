# Expanded CVPR manuscript

`main.tex` and `main.pdf` are the separate expanded report. The original `report/`
and its PDF are preserved. The final build must pass the 6–8 body-page limit,
excluding references; repository supplementary material is not an extra submitted
appendix. Visual review and PDF/source hashes are recorded in `qa/final_build.json`.

All 882 clean configurations and 228 robustness configurations have complete
native evaluation. The 228 include 36 clean controls. The separate 72 post-hoc
score-support variants are diagnostics, not replacements for those formal runs.
AnomalyCLIP and direction D remain explicitly blocked by unavailable official
assets. No substitute results are reported. The report identifies Jiatong SHEN (50027187) and Kingfung LUO (50012352). The public
repository link in the abstract is https://github.com/sjttsts854/aiaa3201-visual-anomaly-detection.

To reproduce the final report from the project root:

Use `requirements-expanded-lock.txt` for the expanded runtime. The imported
NumPy version is 2.0.1, while the historical core package-metadata record says
2.0.0. That original record is preserved; the corrected expanded lock does not
change the running environment or silently revise historical evidence.

```powershell
.\.venv\Scripts\python.exe extensions\analyze_expanded.py --require-complete
.\.venv\Scripts\python.exe extensions\build_report_assets.py --require-complete
$env:TECTONIC_CACHE_DIR = "$PWD\.cache\tectonic"
& .\.cache\tools\tectonic.exe --only-cached --keep-logs report_expanded\main.tex
```

The formal gate does not require blocked CLIP assets, but rejects missing planned
numeric tables, incomplete grids, stale source identities, or inconsistent resource
aggregates. A successful typeset alone does not establish scientific completion.
Recheck body-page count and every rendered page whenever source or tables change.
The layout includes the full ten-row primary robustness table.

`assets/asset_manifest.json` records source hashes and every missing result.
Figures use saved predictions and native masks. `failures_compact.png` re-renders
the same six audited cross-category false negatives as the full repository figure;
it does not rerun or alter models, scores or maps. The six cases are selected
post hoc and are labeled as such. Normal errors and full/balanced comparisons
remain in `outputs/extensions_20261125/qualitative/`.

Extra generated assets (`twelve_optional_table.tex`, `baseline_timing_table.tex`)
are repository materials, not an assumed permission for extra report pages.
The main tables distinguish CAE's 128-normal regime from matched few-shot fitting,
retained vector payload from process RAM/GPU allocation, and calibration-threshold
errors from diagnostic ROC operating points.

The main efficiency table's CUDA column is the **query-phase allocated peak**;
it is not the construction peak or a whole-pipeline maximum. Separate fresh-process
memory profiles distinguish Windows peak working set (resident shared and private
pages), sampled phase RSS, and CUDA allocated/reserved memory. Vector-retention
percentage does not directly determine construction memory savings.

The portable demo offers 114 calibrated configurations. Ten method cases in a
fresh unpacked archive matched their reference scores and maps exactly with
network access and feature caching disabled. CAE inference restores its recorded
deterministic cuDNN policy for each prediction, then restores the prior runtime
flags. This deployment fix changes neither the trained checkpoint nor formal
experimental results; the initial portability mismatch is retained in the audit
history. The expanded archive is `submission/expanded/anomaly_demo.zip`; the
original demo archive remains preserved.

The CPU column is the maximum **Windows process-lifetime working-set peak** over
six category workers for that method, with one backbone and one bank per fresh
process. The generated `memory_profile_table.tex` and repository supplement also
report category means and all-phase CUDA allocated/reserved maxima. The builder
verifies all 42 unique workers, plan/source hashes, and recomputed aggregates;
an incomplete profile cannot populate a formal row.

The builder also writes PDF/PNG figures and a source-hash manifest under
`outputs/extensions_20261125/analysis/resource_tradeoffs/`. The latency–accuracy
plot labels accuracy variability over three reference seeds separately from
latency variability over three measured rounds at seed 0. Resource plots separate
bank-vector payload, lifetime process peaks, allocator peaks, and 10 ms sampled
phase RSS; they do not imply that a 75% payload reduction saves 75% peak RAM.

The bibliography contains the ten required papers, VisA, ECC, SSIM, rank calibration, and three
implementation/data provenance sources. The report borrows the original project's
CVPR style files. Compilation uses the existing local TeX cache without downloads.
