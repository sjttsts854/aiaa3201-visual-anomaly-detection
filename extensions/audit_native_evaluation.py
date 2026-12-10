"""Verify completed native grids and bind their metric files to SHA256 records."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
from protocol import ROOT, CATEGORIES, SHOTS, SEEDS, write_json
from extensions.prepare_extended_data import MANIFEST_PATH

BASE = ROOT / 'outputs/extensions_20261125'
KEYS = ('image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap', 'aupro_030')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    from extensions.run_dino import jobs
    manifest = json.loads(MANIFEST_PATH.read_text())
    planned = jobs('all', manifest)
    core_hashes = {name: sha(ROOT / 'extensions' / name) for name in
                   ('ext_evaluate.py', 'extra_metrics.py', 'reliability.py')}
    identities = set()
    for shard in range(3):
        summary = json.loads((BASE / f'evaluation/dino_all_shard{shard}of3/summary.json').read_text())
        if summary['status'] != 'complete' or summary['run_count'] != 120 or summary['failures'] or summary['pending']:
            raise AssertionError(f'DINO native shard{shard} is incomplete')
        for row in summary['runs']:
            identity = tuple(row[k] for k in ('method', 'category', 'shot', 'seed'))
            if identity in identities:
                raise AssertionError('Overlapping native worker results')
            identities.add(identity)
    if identities != {tuple(row[k] for k in ('method', 'category', 'shot', 'seed')) for row in planned}:
        raise AssertionError('Native completed identities differ from formal DINO matrix')
    records = []

    def check(path, family, category, shot, seed, method):
        metric = json.loads(path.read_text())
        if any(not np.isfinite(metric[k]) or not -1e-12 <= metric[k] <= 1 + 1e-12 for k in KEYS):
            raise AssertionError(f'Invalid metric range: {path}')
        signature = metric['evaluation_signature']
        if signature['metric_implementation_sha256'] != core_hashes or not signature['pixel']:
            raise AssertionError(f'Metric code changed or pixel evaluation missing: {path}')
        protocol = metric['evaluation_protocol']
        if protocol['raster'] != 'native supplied raster; unchanged' or protocol['histogram_approximation']:
            raise AssertionError(f'Formal pixel raster is not exact native: {path}')
        if protocol['aupro_fpr_limit'] != .3 or protocol['score_normalization'] != 'none':
            raise AssertionError(f'Formal AUPRO/normalization protocol changed: {path}')
        expected_count = sum(len(x) for x in manifest['categories'][category]['test'].values())
        if metric['test_count'] != expected_count or protocol['image_count'] != expected_count:
            raise AssertionError(f'Native evaluation omitted images: {path}')
        if protocol['excluded_pixel_count'] != 0:
            raise AssertionError(f'Clean formal run unexpectedly excludes pixels: {path}')
        records.append({'family': family, 'method': method, 'category': category, 'shot': shot, 'seed': seed,
            'metrics_path': str(path.relative_to(ROOT)), 'metrics_sha256': sha(path)})

    for row in planned:
        method, category, shot, seed = (row[k] for k in ('method', 'category', 'shot', 'seed'))
        check(BASE / f'runs/{method}/{category}/shot_{shot}/seed_{seed}/metrics.json', 'new_dino', category, shot, seed, method)
    legacy = json.loads((BASE / 'optional_legacy/summary.json').read_text())
    if not legacy['complete'] or legacy['run_count'] != 144 or legacy['failed']:
        raise AssertionError('Legacy full/balanced native supplement is incomplete')
    for method in ('anomalydino', 'balanced_memory'):
        for category in CATEGORIES:
            for shot in SHOTS:
                for seed in SEEDS:
                    path = BASE / f'optional_legacy/{method}/{category}/shot_{shot}/seed_{seed}/metrics.json'
                    check(path, 'legacy_full_balanced', category, shot, seed, method)
                    actual = json.loads(path.read_text())['pixel_auroc']
                    original = json.loads((ROOT / f'outputs/{method}/{category}/shot_{shot}/seed_{seed}/metrics.json').read_text())['pixel_auroc']
                    np.testing.assert_allclose(actual, original, atol=2e-12, rtol=0)
    rgb = json.loads((BASE / 'optional_legacy/template/summary.json').read_text())
    if not rgb['complete'] or rgb['run_count'] != 18 or rgb['failures']:
        raise AssertionError('Scoped RGB8-shot native supplement is incomplete')
    recovered = 0
    for category in CATEGORIES:
        for seed in SEEDS:
            directory = BASE / f'optional_legacy/template/{category}/shot_8/seed_{seed}'
            check(directory / 'metrics.json', 'legacy_rgb8', category, 8, seed, 'template')
            recovery = json.loads((directory / 'recovery.json').read_text())
            if recovery['status'] != 'complete' or recovery['metrics_sha256'] != sha(directory / 'metrics.json'):
                raise AssertionError('RGB deterministic recovery proof incomplete')
            if not recovery['all_test_maps_hash_verified'] or not recovery['all_test_and_calibration_scores_exact']:
                raise AssertionError('RGB original parity not proven')
            recovered += sum('raw_npy_sha256' in row for row in recovery['images'])
    if list((BASE / 'recovered_template_scratch').rglob('*.npy')):
        raise AssertionError('Successful RGB recovery left temporary map arrays')
    result = {'status': 'passed', 'native_runs': len(records),
        'family_counts': dict(Counter(r['family'] for r in records)),
        'dino_stage_counts': dict(Counter(row['stage'] for row in planned)),
        'recovered_rgb_original_map_hashes_verified': recovered,
        'metric_implementation_sha256': core_hashes, 'extended_manifest_sha256': sha(MANIFEST_PATH),
        'scope': '360 new DINO +144 original full/balanced +18 original RGB8shot; excludes separately evaluated new baselines/robustness',
        'audited_at': datetime.now(timezone.utc).isoformat(), 'records': records}
    write_json(BASE / 'evaluation/dino_native_audit.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))
    return result


if __name__ == '__main__':
    audit()
