"""Build a portable, code-only pipeline archive using an explicit allowlist.

No models, images, measured results, environments, private paths or course-report
assets are read into the archive. Upstream code is fetched by setup_sources.py
at its recorded commits after the recipient extracts the package.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import zipfile

from setup_sources import SOURCES, DINO_TREE, DINO_ARCHIVE


ROOT = Path(__file__).resolve().parent
PREFIX = 'project2_pipeline/'
CODE = (
    'protocol.py', 'template.py', 'metrics.py', 'memory_selection.py',
    'setup_sources.py', 'bootstrap_model.py', 'download_data.py', 'prepare_data.py',
    'run_experiment.py', 'run_suite.py', 'summarize.py', 'audit_results.py',
    'final_analysis.py', 'final_figures.py', 'benchmark_efficiency.py',
    'compare.py', 'demo.py', 'restore_template_maps.py',
)
DOCUMENTS = (
    'NOTICE.md', '.gitignore', 'requirements.txt', 'requirements-lock.txt',
    'requirements-repro-lock.txt',
)


def sources_metadata():
    return {
        'purpose': 'Pinned upstream sources for the code-only pipeline package',
        'upstream': {
            name: {'repository': repository, 'commit': commit}
            for name, (repository, commit, _destination) in SOURCES.items()
        },
        'dinov2_python_tree_sha256': DINO_TREE,
        'dinov2_source_archive_sha256': DINO_ARCHIVE,
        'backbone': 'dinov2_vits14',
        'backbone_frozen': True,
        'data': {
            'name': 'VisA',
            'source': 'https://github.com/amazon-science/spot-diff',
            'license': 'CC BY 4.0',
            'included': False,
        },
        'pretrained_weights_included': False,
        'measured_results_included': False,
        'upstream_code_included': False,
        'source_setup': 'python setup_sources.py',
    }


def write_member(archive, relative, content):
    # Fixed timestamps keep repeated packages identical for identical inputs.
    info = zipfile.ZipInfo(PREFIX + relative, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    archive.writestr(info, content, compresslevel=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory-only', action='store_true',
                        help='Print the allowlist and missing files; do not build a ZIP')
    args = parser.parse_args()
    sources = {name: ROOT / name for name in CODE + DOCUMENTS}
    sources['README.md'] = ROOT / 'sharing/README.md'
    missing = [name for name, path in sources.items() if not path.is_file()]
    inventory = {
        'source_file_count': len(sources),
        'source_files': sorted(sources),
        'generated_files': ['SOURCE_VERSIONS.json', 'SHA256SUMS.json'],
        'missing_required': missing,
    }
    print(json.dumps(inventory, indent=2))
    if args.inventory_only:
        return 1 if missing else 0
    if missing:
        raise FileNotFoundError('Cannot build incomplete pipeline package: ' + ', '.join(missing))

    payload = {name: path.read_bytes() for name, path in sources.items()}
    for name in CODE:
        ast.parse(payload[name].decode('utf-8-sig'), filename=name)
    payload['SOURCE_VERSIONS.json'] = (
        json.dumps(sources_metadata(), indent=2, ensure_ascii=False) + '\n'
    ).encode('utf-8')
    hashes = {name: hashlib.sha256(content).hexdigest()
              for name, content in sorted(payload.items())}
    payload['SHA256SUMS.json'] = (json.dumps(hashes, indent=2) + '\n').encode('utf-8')
    output = ROOT / 'submission/project2_pipeline_code.zip'
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_suffix('.zip.tmp')
    with zipfile.ZipFile(staging, 'w') as archive:
        for name, content in sorted(payload.items()):
            write_member(archive, name, content)
    with zipfile.ZipFile(staging) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Pipeline archive CRC check failed')
        if set(archive.namelist()) != {PREFIX + name for name in payload}:
            raise RuntimeError('Pipeline archive differs from its explicit allowlist')
        for name, expected in hashes.items():
            if hashlib.sha256(archive.read(PREFIX + name)).hexdigest() != expected:
                raise RuntimeError('Pipeline archive hash mismatch: ' + name)
    staging.replace(output)
    print(json.dumps({
        'path': str(output),
        'files': len(payload),
        'bytes': output.stat().st_size,
        'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'scope': 'Code, setup instructions, dependency locks, attribution and source versions only',
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
