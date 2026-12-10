"""CPU-only, resumable native-pixel evaluation of the frozen DINO extension queue.

No feature extraction or model inference occurs here. Inference-complete markers
only select ready inputs; metrics.json and its input signature certify evaluation.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import psutil

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')

from extensions.ext_evaluate import ROOT, evaluate_run
from extensions.prepare_extended_data import MANIFEST_PATH
from protocol import write_json

OUTPUT = ROOT / 'outputs/extensions_20261125'
KEYS = ('image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap', 'aupro_030', 'demo_fpr', 'demo_fnr')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def evaluate_completed(stage='all', watch=False, max_idle_minutes=30, threads=2, shard_index=0, shard_count=1):
    # Importing the queue definition does not instantiate a model or use CUDA.
    from extensions.run_dino import jobs
    manifest = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
    all_jobs = jobs(stage, manifest)
    if not 0 <= shard_index < shard_count or threads not in (1, 2):
        raise ValueError('Invalid worker partition or CPU thread limit')
    matrix = all_jobs[shard_index::shard_count]
    suffix = '' if shard_count == 1 else f'_shard{shard_index}of{shard_count}'
    directory = OUTPUT / 'evaluation' / f'dino_{stage}{suffix}'
    directory.mkdir(parents=True, exist_ok=True)
    plan = {'scope': matrix, 'expected_runs': len(matrix), 'cpu_threads': threads,
            'global_expected_runs': len(all_jobs), 'shard_index': shard_index, 'shard_count': shard_count,
            'manifest_sha256': hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
            'metrics': 'exact native pixel AUROC/AP/AUPRO at FPR 0.30; image AUROC/AP; calibration-only reliability',
            'inference_timing': 'read-only diagnostic cached times; not a controlled efficiency benchmark'}
    # tuples in the queue become JSON lists; compare the canonical structure.
    plan = json.loads(json.dumps(plan))
    path = directory / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != plan:
        raise RuntimeError('Evaluation queue or manifest changed; review before changing the frozen plan')
    write_json(path, plan)
    completed, failures = {}, {}
    start = time.perf_counter()
    last_progress = start
    while True:
        for job in matrix:
            key = (job['method'], job['category'], job['shot'], job['seed'])
            if key in completed or key in failures:
                continue
            run = OUTPUT / 'runs' / key[0] / key[1] / f'shot_{key[2]}' / f'seed_{key[3]}'
            if not (run / 'complete.json').is_file():
                continue
            # Avoid paging when concurrent native evaluators temporarily peak.
            # Waiting never mutates a run and is limited to short polling steps.
            while psutil.virtual_memory().available < 8 * 2**30:
                write_json(directory / 'state.json', {
                    'status': 'waiting_for_memory', 'complete': len(completed), 'failed': len(failures),
                    'total': len(matrix), 'updated_at': utc_now(),
                    'available_gib': psutil.virtual_memory().available / 2**30})
                time.sleep(15)
            config = json.loads((run / 'config.json').read_text())
            try:
                if config['family'] != 'dino' or any(config[k] != job[k] for k in ('method', 'category', 'shot', 'seed')):
                    raise ValueError('Ready output configuration differs from planned job')
                if Path(config['data_root']).resolve() != Path(manifest['data_root']).resolve():
                    raise ValueError('Output data root differs from frozen manifest')
                metric = evaluate_run(run, manifest['categories'][key[1]], manifest['data_root'], key[1])
                completed[key] = {**job, **{k: metric[k] for k in KEYS},
                                  'pixel_evaluation_seconds': metric['pixel_evaluation_seconds'],
                                  'metrics_path': str(run / 'metrics.json')}
                last_progress = time.perf_counter()
                print(json.dumps({'completed': len(completed), 'total': len(matrix), **completed[key]}), flush=True)
            except Exception as error:
                failure = {**job, 'error': f'{type(error).__name__}: {error}', 'at': utc_now()}
                failures[key] = failure
                write_json(run / 'pixel_evaluation_error.json', failure)
                print(json.dumps({'failed': failure}), flush=True)
            write_json(directory / 'state.json', {
                'status': 'running', 'complete': len(completed), 'failed': len(failures),
                'total': len(matrix), 'current': job, 'updated_at': utc_now(),
                'elapsed_seconds': time.perf_counter() - start})
        if len(completed) + len(failures) == len(matrix) or not watch:
            break
        idle = time.perf_counter() - last_progress
        if idle > max_idle_minutes * 60:
            break
        write_json(directory / 'state.json', {
            'status': 'waiting_for_inference', 'complete': len(completed), 'failed': len(failures),
            'total': len(matrix), 'updated_at': utc_now(), 'idle_seconds': idle,
            'elapsed_seconds': time.perf_counter() - start})
        time.sleep(15)
    pending = [job for job in matrix if (job['method'], job['category'], job['shot'], job['seed']) not in completed
               and (job['method'], job['category'], job['shot'], job['seed']) not in failures]
    result = {'status': 'complete' if len(completed) == len(matrix) else 'incomplete',
              'run_count': len(completed), 'expected_runs': len(matrix), 'runs': list(completed.values()),
              'failures': list(failures.values()), 'pending': pending,
              'elapsed_seconds': time.perf_counter() - start, 'completed_at': utc_now()}
    write_json(directory / 'summary.json', result)
    write_json(directory / 'state.json', {k: v for k, v in result.items() if k not in ('runs', 'failures', 'pending')})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', default='all', choices=('all', 'directions', 'budgets', 'foreground', 'global', 'twelve'))
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--max-idle-minutes', type=float, default=30)
    parser.add_argument('--threads', type=int, default=2, choices=(1, 2))
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    args = parser.parse_args()
    import cv2
    import torch
    from threadpoolctl import threadpool_limits
    cv2.setNumThreads(args.threads)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        result = evaluate_completed(args.stage, args.watch, args.max_idle_minutes, args.threads, args.shard_index, args.shard_count)
    print(json.dumps({k: v for k, v in result.items() if k not in ('runs', 'failures', 'pending')}, indent=2))
    if result['status'] != 'complete':
        raise SystemExit(1)
