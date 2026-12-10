> Historical pre-publication review notes (2026-11-25). The user authorized public GitHub publication on 2026-12-10. Current repository: https://github.com/sjttsts854/aiaa3201-visual-anomaly-detection. See the root README for current status.

# Local expanded project review candidate

This archive has not been publicly published. The main document has eight body
pages plus references; repository supplements are not an assumed report appendix.
Read README_EXPANDED.md, extensions/REQUIREMENTS_CHECKLIST.md, and the delivery audit
before submission. Public repository URL and student identities still require the
group's action. Official AnomalyCLIP and dependent fusion results are unavailable.

All recorded attempts and negatives are preserved. The 228 robustness records
include 36 clean controls, not 228 independent perturbation configurations.
The source and tabular records are included, together with trained CAE/synthetic
checkpoints. Full VisA data, frozen feature caches and raw raster maps are excluded
from this transfer archive; they remain in the original project workspace and can
be regenerated using the recorded commands/configurations. Model/data downloads
must follow their original licenses. The separately packaged demo includes the
required runtime DINO weights and a small fixed example set.

ARCHIVE_SHA256.json verifies each included file. Preserved source-version hashes,
per-run reference filenames, environment versions, metrics and prediction records
support reproducibility; observed absolute paths describe the original machine.
This is a hash-verified snapshot, not a claim of byte-identical ZIP reconstruction.

Historical records live under recorded_results/outputs in the combined review
archive. Do NOT overlay them onto a new run's outputs folder: their frozen absolute
paths intentionally prevent incompatible resumes. The code-only archive has no
active outputs. Follow README_CORE.md to prepare sources/weights/data and rerun
the original full suite, retaining its raw maps. Then follow README.md to prepare
the twelve-category data and run expanded validation/experiments. The anchor checks
need the regenerated original maps; recorded metric JSON alone cannot replace them.
The separate results supplement preserves original relative paths for inspection,
not for unpacking on top of a fresh reproduction workspace.
