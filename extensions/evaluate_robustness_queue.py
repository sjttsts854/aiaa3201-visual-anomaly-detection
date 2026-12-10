"""Coordinate two CPU-only native evaluators behind the serialized GPU queue."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from protocol import CATEGORIES
from extensions.run_robustness import BASE, CONDITIONS, METHODS, condition_record, run_folder


def write(path, record):
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(record, indent=2), encoding='utf-8')
    os.replace(temporary, path)


def ready(base, category):
    progress_path = base / 'progress_inference.json'
    if not progress_path.is_file():
        return False
    progress = json.loads(progress_path.read_text(encoding='utf-8'))
    if progress.get('category') == category:
        return False  # Prevent any inference-only metrics write from overlapping evaluation.
    for condition in CONDITIONS:
        for seed in condition_record(condition)['formal_seeds']:
            for method in METHODS:
                marker = run_folder(base, condition, method, category, seed) / 'inference_complete.json'
                if not marker.is_file() or not json.loads(marker.read_text()).get('complete'):
                    return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, choices=[1, 2], default=2)
    parser.add_argument('--threads', type=int, choices=[1, 2], default=2)
    parser.add_argument('--minimum-available-gib', type=float, default=8)
    args = parser.parse_args()
    base = BASE / 'runs_robustness'
    base.mkdir(parents=True, exist_ok=True)
    waiting = list(CATEGORIES)
    active = {}
    finished = {}
    state = {'pid': os.getpid(), 'workers': args.workers, 'threads_per_worker': args.threads,
             'minimum_available_gib': args.minimum_available_gib, 'complete': False}
    wrapper = ('from extensions import run_robustness as r; from src.utils import limit_cpu_threads; '
               f'limit_cpu_threads({args.threads}); r.main()')
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    while waiting or active:
        for category, (process, handle, started) in list(active.items()):
            status = process.poll()
            if status is None:
                continue
            handle.close()
            finished[category] = {'pid': process.pid, 'exit_code': status,
                                  'elapsed_seconds': time.perf_counter() - started}
            print(json.dumps({'category': category, **finished[category]}), flush=True)
            del active[category]
        available_gib = psutil.virtual_memory().available / 2**30
        for category in list(waiting):
            if len(active) >= args.workers or available_gib < args.minimum_available_gib:
                break
            if not ready(base, category):
                continue
            path = BASE / f'robustness_native_{category}.log'
            handle = path.open('a', encoding='utf-8')
            handle.write(f'\nCPU evaluation attempt launched at UNIX {time.time():.6f}\n')
            handle.flush()
            command = [sys.executable, '-u', '-c', wrapper, '--evaluate-only', '--categories', category,
                       '--pixel-mode', 'native-all', '--metric-device', 'cpu']
            process = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                       creationflags=flags)
            active[category] = (process, handle, time.perf_counter())
            waiting.remove(category)
            print(json.dumps({'started': category, 'pid': process.pid, 'log': str(path)}), flush=True)
            available_gib = psutil.virtual_memory().available / 2**30
        state.update({'waiting': waiting, 'active': {category: item[0].pid for category, item in active.items()},
                      'finished': finished, 'available_gib': available_gib})
        write(base / 'native_queue.json', state)
        if waiting or active:
            time.sleep(10)
    if any(record['exit_code'] for record in finished.values()):
        state['error'] = 'At least one category evaluator failed; inspect category logs and rerun explicitly.'
        write(base / 'native_queue.json', state)
        raise SystemExit(1)
    command = [sys.executable, '-u', 'extensions/run_robustness.py', '--summarize-only']
    with (BASE / 'robustness_final_summary.log').open('w', encoding='utf-8') as handle:
        completed = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, creationflags=flags)
    summary = json.loads((base / 'summary.json').read_text())
    state.update({'summary_exit_code': completed.returncode, 'complete': completed.returncode == 0 and summary['complete'],
                  'missing_or_incomplete_count': summary['missing_or_incomplete_count']})
    write(base / 'native_queue.json', state)
    print(json.dumps(state), flush=True)
    if not state['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
