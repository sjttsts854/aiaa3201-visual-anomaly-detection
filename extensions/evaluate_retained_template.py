"""Fresh-run native RGB8-shot evaluation using retained original maps only.

This route requires the completed original suite and all 18 runs' test maps.
It does not regenerate maps, need/create a pruning manifest, or replace the
historical deterministic-recovery results. The frozen shared evaluator is used
unchanged. Run from the project root: python -m extensions.evaluate_retained_template
"""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import numpy as np
from protocol import ROOT, CATEGORIES, SEEDS, manifest_digest, write_json
from extensions.ext_evaluate import evaluate_run

WORKFLOW = 'fresh_retained_template_maps_v1'
KEYS = ('image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap', 'aupro_030', 'demo_fpr', 'demo_fnr')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _implementation():
    # Runtime code location is independent of a fixture/data project_root.
    code = Path(__file__).resolve().parents[1]
    files = ('extensions/evaluate_retained_template.py', 'extensions/ext_evaluate.py',
             'extensions/extra_metrics.py', 'extensions/reliability.py',
             'protocol.py', 'third_party/AnomalyDINO/src/utils.py')
    return {name: sha(code / name) for name in files}


def _guard_output(output, plan):
    """Refuse historical recovery and any output not owned by this workflow."""
    if not output.exists():
        return
    if next(output.rglob('recovery*.json'), None) is not None:
        raise RuntimeError('Historical template recovery results exist; refusing to replace them')
    protocol_path = output / 'protocol.json'
    if protocol_path.exists():
        if read(protocol_path) != plan:
            raise RuntimeError('Existing template supplement uses another protocol; refusing to overwrite it')
    elif next((p for p in output.rglob('*') if p.is_file()), None) is not None:
        raise RuntimeError('Unowned template supplement files exist; refusing to overwrite them')
    for metric_path in output.glob('*/shot_8/seed_*/metrics.json'):
        provenance = metric_path.with_name('retained_maps.json')
        if not provenance.is_file() or read(provenance).get('workflow') != WORKFLOW:
            raise RuntimeError('Existing template metrics lack retained-map provenance; refusing to overwrite them')


def preflight(project_root=ROOT, data_root=None, manifest=None):
    """Check the complete 18-run grid before creating any output file."""
    root = Path(project_root).resolve()
    data = Path(data_root).resolve() if data_root is not None else root / 'data/VisA_pytorch/1cls'
    manifest = read(root / 'outputs/reference_manifest.json') if manifest is None else manifest
    output = root / 'outputs/extensions_20261125/optional_legacy/template'
    plan = {'workflow': WORKFLOW, 'method': 'template', 'categories': list(CATEGORIES),
        'shots': [8], 'seeds': list(SEEDS), 'expected_runs': 18, 'cpu_threads': 2,
        'manifest_sha256': manifest_digest(manifest), 'data_root': str(data),
        'rendering': 'dino: shared official native resize and sigma4 smoothing',
        'source': 'Original retained test maps and predictions, read-only; no inference or map regeneration',
        'provenance': 'Record retained source-map SHA256 values; no claim of historical restoration parity',
        'pruning_manifest': 'Not required, read or created',
        'limits': 'Only the six-category8-shot3-seed grid; other-shot RGB AP/AUPRO not added'}
    _guard_output(output, plan)
    jobs = []
    for category in CATEGORIES:
        record = manifest['categories'][category]
        if len(record['calibration']) != 20:
            raise ValueError('Exactly twenty calibration images are required')
        for seed in SEEDS:
            source = root / f'outputs/template/{category}/shot_8/seed_{seed}'
            destination = output / f'{category}/shot_8/seed_{seed}'
            for name in ('config.json', 'predictions.json', 'metrics.json'):
                if not (source / name).is_file():
                    raise FileNotFoundError(f'Complete the original suite first: {source / name}')
            config = read(source / 'config.json')
            if tuple(config[k] for k in ('method', 'category', 'shot', 'seed')) != ('template', category, 8, seed):
                raise ValueError(f'Original template configuration identity mismatch: {source}')
            if config['references'] != record['references'][f'8:{seed}'] or set(config['references']) & set(record['calibration']):
                raise ValueError(f'Reference/calibration membership mismatch: {source}')
            if config['category_manifest_sha256'] != manifest_digest(record):
                raise ValueError(f'Original template manifest changed: {source}')
            predictions = read(source / 'predictions.json')
            expected = {f'{label}/{name}' for label in ('good', 'bad') for name in record['test'][label]}
            expected |= {f'calibration/{name}' for name in record['calibration']}
            if set(predictions) != expected:
                raise ValueError(f'Original prediction membership differs from manifest: {source}')
            original_auc = float(read(source / 'metrics.json')['pixel_auroc'])
            if not np.isfinite(original_auc) or not 0 <= original_auc <= 1:
                raise ValueError(f'Original native pixel AUROC is invalid: {source}')
            maps = []
            for label in ('good', 'bad'):
                for name in record['test'][label]:
                    if Path(name).name != name:
                        raise ValueError('Manifest test names must be basenames')
                    path = source / f'anomaly_maps/seed={seed}/{category}/test/{label}/{Path(name).stem}.npy'
                    if not path.is_file():
                        raise FileNotFoundError(f'Fresh retained-map evaluation requires every original map: {path}')
                    image = data / category / 'test' / label / name
                    mask = data / category / 'ground_truth/bad' / (Path(name).stem + '.png')
                    if not image.is_file() or (label == 'bad' and not mask.is_file()):
                        raise FileNotFoundError(f'Prepared image/mask missing for {category}/{label}/{name}')
                    maps.append((label, name, path))
            jobs.append({'root': root, 'data': data, 'category': category, 'seed': seed,
                'source': source, 'destination': destination, 'record': record, 'maps': maps})
    if len(jobs) != 18:
        raise AssertionError('The fresh retained-map grid must contain exactly eighteen runs')
    return output, plan, jobs


def evaluate_one(job):
    source, output = job['source'], job['destination']
    if next(output.glob('recovery*.json'), None) is not None:
        raise RuntimeError('Historical template recovery results exist; refusing to replace them')
    maps = [{'image': f'{label}/{name}', 'source_path': str(path.relative_to(job['root'])),
             'sha256': sha(path), 'bytes': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns}
            for label, name, path in job['maps']]
    signature = {'workflow': WORKFLOW, 'category': job['category'], 'shot': 8, 'seed': job['seed'],
        'source_config_sha256': sha(source / 'config.json'),
        'source_predictions_sha256': sha(source / 'predictions.json'),
        'source_metrics_sha256': sha(source / 'metrics.json'),
        'record_sha256': manifest_digest(job['record']), 'data_root': str(job['data']),
        'map_records_sha256': manifest_digest(maps), 'implementation_sha256': _implementation()}
    provenance_path = output / 'retained_maps.json'
    metrics_path = output / 'metrics.json'
    if provenance_path.exists():
        prior = read(provenance_path)
        if prior.get('workflow') != WORKFLOW or prior.get('signature') != signature:
            raise RuntimeError('Existing retained-map provenance differs; refusing to overwrite it')
        if prior['status'] == 'complete':
            if not metrics_path.exists() or sha(metrics_path) != prior['metrics_sha256']:
                raise RuntimeError('Completed retained-map metric checksum changed')
            return read(metrics_path), prior
    elif metrics_path.exists():
        raise RuntimeError('Existing metric lacks retained-map provenance; refusing to overwrite it')
    provenance = {'workflow': WORKFLOW, 'status': 'inputs_verified', 'signature': signature, 'maps': maps,
        'retained_map_count': len(maps), 'original_outputs_modified': False, 'new_inference': False,
        'map_regeneration': False, 'pruned_manifest_used_or_created': False,
        'hash_semantics': 'SHA256 records the retained source bytes; this is not a historical restoration proof',
        'score_source': 'Unchanged original predictions.json; scores are not recomputed by this workflow'}
    write_json(provenance_path, provenance)
    lookup = {(label, name): path for label, name, path in job['maps']}
    metric = evaluate_run(output, job['record'], job['data'], job['category'], pixel=True, rendering='dino',
                          source_run_dir=source, map_resolver=lambda label, name: lookup[label, name])
    np.testing.assert_allclose(metric['pixel_auroc'], read(source / 'metrics.json')['pixel_auroc'], atol=2e-12, rtol=0)
    provenance.update({'status': 'complete', 'native_auroc_matches_original_atol': 2e-12,
        'metrics_sha256': sha(metrics_path), 'completed_at': datetime.now(timezone.utc).isoformat()})
    write_json(provenance_path, provenance)
    return metric, provenance


def run(project_root=ROOT, data_root=None, manifest=None):
    output, plan, jobs = preflight(project_root, data_root, manifest)
    # All eighteen configurations were checked before the first write/evaluation.
    write_json(output / 'protocol.json', plan)
    rows, failures = [], []
    started = time.perf_counter()
    for job in jobs:
        identity = {'method': 'template', 'category': job['category'], 'shot': 8, 'seed': job['seed']}
        try:
            metric, provenance = evaluate_one(job)
            row = {**identity, **{k: metric[k] for k in KEYS}, 'retained_map_count': provenance['retained_map_count']}
            rows.append(row)
            print(json.dumps({'completed': len(rows), 'total': 18, **row}), flush=True)
        except Exception as error:
            failure = {**identity, 'error': f'{type(error).__name__}: {error}'}
            failures.append(failure)
            write_json(job['destination'] / 'retained_evaluation_error.json', failure)
            print(json.dumps({'failed': failure}), flush=True)
        write_json(output / 'state.json', {'status': 'running', 'complete': len(rows), 'failed': len(failures), 'total': 18})
    summary = {}
    for key in KEYS:
        values = []
        for seed in SEEDS:
            group = [r[key] for r in rows if r['seed'] == seed]
            values.append(float(np.mean(group)) if len(group) == len(CATEGORIES) else None)
        summary[key] = {'seed_macro_values': values,
            'mean': None if None in values else float(np.mean(values)),
            'std': None if None in values else float(np.std(values, ddof=0))}
    result = {'workflow': WORKFLOW, 'complete': len(rows) == 18, 'run_count': len(rows), 'expected_runs': 18,
        'runs': rows, 'failures': failures, 'summary': summary, 'elapsed_seconds': time.perf_counter() - started}
    write_json(output / 'summary.json', result)
    write_json(output / 'state.json', {'status': 'complete' if result['complete'] else 'incomplete',
        'complete': len(rows), 'failed': len(failures), 'total': 18, 'elapsed_seconds': result['elapsed_seconds']})
    return result


if __name__ == '__main__':
    import cv2
    import torch
    from threadpoolctl import threadpool_limits
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        result = run()
    if not result['complete']:
        raise SystemExit(1)
