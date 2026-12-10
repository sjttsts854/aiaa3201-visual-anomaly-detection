"""Build local, auditable review archives; never publish or include full datasets."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

from extensions.delivery_audit import ROOT, BASE, audit, sha

TEXT = {'.json', '.csv', '.md', '.txt', '.tex', '.yaml', '.yml', '.log'}
REPORT = {'.tex', '.bib', '.sty', '.bst', '.cls', '.pdf', '.png', '.jpg', '.md', '.json'}
SKIP_PARTS = {'__pycache__', '.git', '.pytest_cache', 'cache', 'raw_maps',
              'recovered_template_scratch', 'qa', 'assets_backup'}


def candidates():
    """Explicitly bounded scientific assets, not a recursive workspace snapshot."""
    result = {}
    def add(path, archive_name=None):
        path = Path(path)
        if path.is_file():
            name = archive_name or path.relative_to(ROOT).as_posix()
            if name in result and result[name] != path:
                raise RuntimeError(f'Conflicting archive path: {name}')
            result[name] = path

    for pattern in ('*.py', 'requirements*.txt', 'README*.md', 'NOTICE.md'):
        for path in ROOT.glob(pattern):
            add(path)
    add(ROOT / '.gitignore')
    for path in (ROOT / 'extensions').rglob('*'):
        if any(p in SKIP_PARTS for p in path.relative_to(ROOT / 'extensions').parts):
            continue
        # Teacher-supplied instructions are not redistributed in the code bundle.
        if path.suffix in {'.py', '.md', '.json'}:
            add(path)
    for folder in ('report', 'report_expanded'):
        for path in (ROOT / folder).rglob('*'):
            if any(p in SKIP_PARTS for p in path.relative_to(ROOT / folder).parts):
                continue
            if path.suffix in REPORT:
                add(path)
    add(ROOT / 'report_expanded/qa/final_build.json')
    # Original primary experiment records and their public provenance.
    for path in (ROOT / 'outputs').glob('*'):
        if path.suffix in TEXT:
            add(path)
    for method in ('template', 'anomalydino', 'random_memory', 'coverage_memory', 'balanced_memory'):
        for path in (ROOT / 'outputs' / method).glob('*/*/*/*'):
            if path.suffix in TEXT:
                add(path)
    # All attempts, states, metrics and predictions are included, including
    # declared diagnostics. Large feature caches and raster maps remain local.
    for path in BASE.rglob('*'):
        relative = path.relative_to(BASE)
        if any(p in SKIP_PARTS for p in relative.parts) or not path.is_file():
            continue
        # A fresh-unpack check contains another complete demo payload. Preserve
        # its actual validation evidence, not duplicate nested model/config copies.
        if ('anomaly_demo_expanded' in relative.parts[:-1] and
                any(part.startswith('unpacked_') for part in relative.parts[:-1])):
            if path.parent.name == 'validation_actual_outputs' and path.suffix == '.json':
                add(path)
            continue
        if path.suffix in TEXT or (
            path.suffix in {'.png', '.pdf'} and relative.parts[0] in
            {'analysis', 'qualitative', 'reliability', 'optional_legacy'}
        ) or (path.parent.name == 'checkpoint' and path.suffix in {'.pt', '.npz'}):
            add(path)
    return result


def write_zip(target, files, generated=None):
    generated = generated or {}
    temporary = target.with_suffix('.zip.partial')
    hashes = {}
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
            hashes[name] = sha(path)
        for name, content in generated.items():
            data = content.encode('utf-8')
            archive.writestr(name, data)
            hashes[name] = hashlib.sha256(data).hexdigest()
        archive.writestr('ARCHIVE_SHA256.json', json.dumps(hashes, indent=2))
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise RuntimeError(f'Corrupt ZIP: {target.name}')
        for name, expected in hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise RuntimeError(f'Payload changed while archiving: {name}')
    temporary.replace(target)
    return {'file': str(target), 'bytes': target.stat().st_size, 'sha256': sha(target),
            'payload_count': len(hashes), 'all_payload_hashes_verified': True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inventory-only', action='store_true')
    args = parser.parse_args()
    if args.inventory_only:
        files = candidates()
        print(json.dumps({'files': len(files), 'uncompressed_mib': sum(p.stat().st_size for p in files.values()) / 2**20}))
        return
    result = audit()
    if not result['locally_ready']:
        raise SystemExit('Review packaging refused: complete the local delivery audit first.')
    files = candidates()
    destination = ROOT / 'submission/expanded'
    destination.mkdir(parents=True, exist_ok=True)
    release_note = '''# Local expanded project review candidate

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
'''
    code_files = {n: p for n, p in files.items() if not n.startswith('outputs/') and n != 'README.md'}
    code_files['README_CORE.md'] = ROOT / 'README.md'
    expanded_readme = (ROOT / 'README_EXPANDED.md').read_text(encoding='utf-8').replace(
        'described in `README.md`', 'described in `README_CORE.md`')
    generated = {'README.md': expanded_readme, 'RELEASE_REVIEW.md': release_note}
    full_files = {**code_files, **{'recorded_results/' + n: p for n, p in files.items() if n.startswith('outputs/')}}
    full = write_zip(destination / 'project2_expanded_review.zip', full_files, generated)
    code = write_zip(destination / 'project2_expanded_code.zip', code_files, generated)
    report_files = {n: p for n, p in files.items() if n.startswith(('report/', 'report_expanded/'))}
    report = write_zip(destination / 'report_expanded_source.zip', report_files,
                      {'RELEASE_REVIEW.md': release_note})
    supplement_files = {n: p for n, p in files.items() if n.startswith('outputs/')}
    supplement = write_zip(destination / 'results_supplement.zip', supplement_files,
                          {'README_SUPPLEMENT.md': release_note})
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
                'publication': 'local review only, no external release',
                'archives': [full, code, report, supplement]}
    (destination / 'review_package_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
