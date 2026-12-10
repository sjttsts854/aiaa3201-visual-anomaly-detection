"""Read-only recovery and native AP/AUPRO evaluation of original RGB8-shot runs.

Original raw maps were mostly pruned. Recompute the unchanged deterministic
TemplateDifference baseline, prove score/hash parity, evaluate through the frozen
shared harness, then delete only the bounded temporary per-run maps.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import numpy as np
from protocol import ROOT, DATA, CATEGORIES, SEEDS, load_manifest, write_json
from template import TemplateDifference
from extensions.ext_evaluate import evaluate_run

BASE = ROOT / 'outputs/extensions_20261125'
OUT = BASE / 'optional_legacy'
SCRATCH = BASE / 'recovered_template_scratch'
KEYS = ('image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap', 'aupro_030', 'demo_fpr', 'demo_fnr')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cleanup_maps(paths):
    # Every deletion is an exact file created by this recovery, under its own
    # dedicated scratch root. No recursive deletion or original output mutation.
    for path in paths:
        if not path.resolve().is_relative_to(SCRATCH.resolve()):
            raise ValueError('Recovery cleanup target outside dedicated scratch root')
        if path.suffix != '.npy':
            raise ValueError('Unexpected recovery temporary extension')
        path.unlink(missing_ok=True)


def recover_run(category, seed, manifest, hashes):
    shot = 8
    source = ROOT / f'outputs/template/{category}/shot_{shot}/seed_{seed}'
    output = OUT / f'template/{category}/shot_{shot}/seed_{seed}'
    scratch = SCRATCH / f'{category}/shot_{shot}/seed_{seed}'
    record = manifest['categories'][category]
    config = json.loads((source / 'config.json').read_text())
    predictions = json.loads((source / 'predictions.json').read_text())
    if config['references'] != record['references'][f'{shot}:{seed}']:
        raise ValueError('Recovered references differ from original manifest')
    implementation = {str(path.relative_to(ROOT)): file_hash(path) for path in (
        Path(__file__), ROOT / 'template.py', ROOT / 'metrics.py', ROOT / 'protocol.py',
        ROOT / 'extensions/ext_evaluate.py', ROOT / 'extensions/extra_metrics.py', ROOT / 'extensions/reliability.py',
        ROOT / 'third_party/AnomalyDINO/src/utils.py')}
    signature = {'category': category, 'shot': shot, 'seed': seed,
        'original_predictions_sha256': file_hash(source / 'predictions.json'),
        'original_config_sha256': file_hash(source / 'config.json'),
        'manifest_category_sha256': digest(record), 'implementation_sha256': implementation,
        'pruned_manifest_sha256': file_hash(ROOT / 'outputs/pruned_template_maps.json')}
    recovery_path = output / 'recovery.json'
    if recovery_path.exists() and (output / 'metrics.json').exists():
        recovery = json.loads(recovery_path.read_text())
        if recovery['signature'] != signature:
            raise RuntimeError('Existing deterministic-recovery signature differs')
        if recovery['status'] == 'complete':
            metric = json.loads((output / 'metrics.json').read_text())
            if file_hash(output / 'metrics.json') != recovery['metrics_sha256']:
                raise RuntimeError('Recovered metric checksum changed')
            return metric, recovery
    detector = TemplateDifference([DATA / category / 'train/good' / name for name in config['references']], config['resolution'])
    rows, generated = [], []
    begin = time.perf_counter()
    for label in ('calibration', 'good', 'bad'):
        names = record['calibration'] if label == 'calibration' else record['test'][label]
        for name in names:
            image = DATA / category / ('train/good' if label == 'calibration' else f'test/{label}') / name
            score, raw = detector.predict(image)
            expected_score = float(predictions[f'{label}/{name}']['score'])
            if score != expected_score:
                raise AssertionError(f'Original score not exactly reproduced: {category}/{seed}/{label}/{name}; delta={score-expected_score}')
            entry = {'image': f'{label}/{name}', 'score_exact': True}
            if label != 'calibration':
                temporary = scratch / label / (Path(name).stem + '.npy')
                temporary.parent.mkdir(parents=True, exist_ok=True)
                # np.save's deterministic header+array bytes allow old hash proof.
                np.save(temporary, raw, allow_pickle=False)
                os.utime(temporary, ns=(1_000_000_000, 1_000_000_000))
                generated.append(temporary)
                actual_hash = file_hash(temporary)
                original = source / f'anomaly_maps/seed={seed}/{category}/test/{label}/{Path(name).stem}.npy'
                old = hashes.get(original.relative_to(ROOT).as_posix())
                if old is not None:
                    if actual_hash != old['sha256'] or temporary.stat().st_size != old['bytes']:
                        raise AssertionError(f'Pruned original map checksum mismatch: {original}')
                    proof = 'pruned original SHA256 and byte count'
                elif original.exists():
                    if actual_hash != file_hash(original):
                        raise AssertionError(f'Retained original map checksum mismatch: {original}')
                    proof = 'retained original SHA256'
                else:
                    raise RuntimeError(f'Neither retained map nor original hash exists: {original}')
                entry.update({'raw_npy_sha256': actual_hash, 'bytes': temporary.stat().st_size, 'proof': proof})
            rows.append(entry)
    recovery = {'status': 'maps_verified', 'signature': signature,
        'scope': '8-shot only; all six required categories and seeds0/1/2',
        'original_outputs_modified': False, 'new_fit': False,
        'all_test_maps_hash_verified': True, 'all_test_and_calibration_scores_exact': True,
        'temporary_map_bytes': sum(p.stat().st_size for p in generated),
        'recovery_seconds': time.perf_counter() - begin, 'images': rows,
        'inference_timing': 'Preserved original measured seconds; recovery time is not a new latency benchmark'}
    write_json(recovery_path, recovery)
    def resolver(label, name):
        return scratch / label / (Path(name).stem + '.npy')
    metric = evaluate_run(output, record, DATA, category, source_run_dir=source, map_resolver=resolver)
    original_metric = json.loads((source / 'metrics.json').read_text())
    np.testing.assert_allclose(metric['pixel_auroc'], original_metric['pixel_auroc'], rtol=0, atol=2e-12)
    cleanup_maps(generated)
    recovery.update({'status': 'complete', 'temporary_maps_removed_after_evaluation': True,
        'metrics_sha256': file_hash(output / 'metrics.json'),
        'completed_at': datetime.now(timezone.utc).isoformat()})
    write_json(recovery_path, recovery)
    return metric, recovery


def main():
    directory = OUT / 'template'
    protocol = {'method': 'template', 'categories': list(CATEGORIES), 'shots': [8], 'seeds': list(SEEDS),
        'expected_runs': 18, 'purpose': 'Fair native AP/AUPRO comparison against original RGB baseline',
        'recovery': 'Unchanged deterministic TemplateDifference; exact score checks plus every original map SHA256 verified',
        'scratch': str(SCRATCH), 'storage': 'Only one configuration of temporary raw maps retained at a time; removed on successful evaluation',
        'limits': '1/2/4-shot native AP/AUPRO not added by this scoped supplement'}
    plan = directory / 'protocol.json'
    if plan.exists() and json.loads(plan.read_text()) != protocol:
        raise RuntimeError('RGB recovery scope changed')
    write_json(plan, protocol)
    manifest = load_manifest()
    hashes = json.loads((ROOT / 'outputs/pruned_template_maps.json').read_text())['files']
    rows, failures = [], []
    start = time.perf_counter()
    for category in CATEGORIES:
        for seed in SEEDS:
            identity = {'method': 'template', 'category': category, 'shot': 8, 'seed': seed}
            try:
                metric, recovery = recover_run(category, seed, manifest, hashes)
                row = {**identity, **{key: metric[key] for key in KEYS},
                    'test_map_hashes_verified': sum('raw_npy_sha256' in x for x in recovery['images'])}
                rows.append(row)
                print(json.dumps({'completed': len(rows), 'total': 18, **row}), flush=True)
            except Exception as error:
                failure = {**identity, 'error': f'{type(error).__name__}: {error}'}
                failures.append(failure)
                write_json(directory / f'{category}/shot_8/seed_{seed}/recovery_error.json', failure)
                print(json.dumps({'failure': failure}), flush=True)
            write_json(directory / 'state.json', {'status': 'running', 'complete': len(rows), 'failed': len(failures), 'total': 18,
                'elapsed_seconds': time.perf_counter() - start})
    summary = {}
    for key in KEYS:
        values = []
        for seed in SEEDS:
            subset = [row[key] for row in rows if row['seed'] == seed]
            values.append(float(np.mean(subset)) if len(subset) == len(CATEGORIES) else None)
        summary[key] = {'seed_macro_values': values,
            'mean': None if None in values else float(np.mean(values)),
            'std': None if None in values else float(np.std(values, ddof=0))}
    result = {'complete': len(rows) == 18, 'run_count': len(rows), 'expected_runs': 18,
        'runs': rows, 'failures': failures, 'summary': summary, 'elapsed_seconds': time.perf_counter() - start}
    write_json(directory / 'summary.json', result)
    write_json(directory / 'state.json', {'status': 'complete' if result['complete'] else 'incomplete',
        'complete': len(rows), 'failed': len(failures), 'total': 18, 'elapsed_seconds': result['elapsed_seconds']})
    if not result['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    import cv2
    import torch
    from threadpoolctl import threadpool_limits
    cv2.setNumThreads(2); torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
