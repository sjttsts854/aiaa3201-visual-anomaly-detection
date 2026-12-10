"""CPU-only exact-scope/provenance audit for all 228 robustness configurations."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from protocol import CATEGORIES
from extensions.run_robustness import (
    BASE, MANIFEST, CONDITIONS, METHODS, condition_record, run_folder,
    inference_is_current, metric_provenance, source_hashes, _file_digest, _digest,
    DinoFeatureEngine,
)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    base = BASE / 'runs_robustness'
    manifest = read(MANIFEST)
    expected_metric = metric_provenance()
    # Identity inspection hashes weights/source and imports runtime versions;
    # it does not instantiate a model or allocate CUDA memory.
    engine = DinoFeatureEngine(device='cuda', layers=(11,), cache_dir=BASE / 'cache/dino_single_last')
    expected_engine = json.loads(json.dumps(engine.identity))
    errors = []
    expected = set()
    counts = {'inference_complete': 0, 'native_complete': 0, 'raw_maps_verified': 0,
              'image_and_calibration_scores': 0, 'clean_control_checks': 0, 'exact_clean_native_reuse': 0}
    for condition in CONDITIONS:
        for method in METHODS:
            for category in CATEGORIES:
                record = manifest['categories'][category]
                for seed in condition_record(condition)['formal_seeds']:
                    folder = run_folder(base, condition, method, category, seed)
                    expected.add(folder.relative_to(base).as_posix())
                    try:
                        config = read(folder / 'config.json')
                        assert not config['diagnostic']
                        assert config['condition'] == condition_record(condition)
                        assert (config['method'], config['category'], config['seed'], config['shot']) == (method, category, seed, 8)
                        assert config['manifest_sha256'] == _file_digest(MANIFEST)
                        assert config['references'] == record['references'][f'8:{seed}']
                        assert config['calibration'] == record['calibration']
                        assert set(config['references']).isdisjoint(config['calibration'])
                        assert config['evaluation_images'] == record['test']
                        assert config['threshold'] == read(ROOT / config['threshold_source'])['demo_threshold']
                        sources = config['inference_provenance']['sources']
                        assert sources == source_hashes(sources)
                        assert config['inference_provenance']['engine_identity'] == expected_engine
                        assert inference_is_current(folder, config)
                        counts['inference_complete'] += 1
                        predictions = read(folder / 'predictions.json')
                        expected_names = {f'{label}/{name}' for label, names in record['test'].items() for name in names}
                        expected_names |= {f'calibration/{name}' for name in record['calibration']}
                        assert set(predictions) == expected_names
                        assert all(np.isfinite(value['score']) for value in predictions.values())
                        counts['image_and_calibration_scores'] += len(predictions)
                        counts['raw_maps_verified'] += sum(map(len, record['test'].values()))
                        if condition == 'clean':
                            check = read(folder / 'legacy_score_check.json')
                            assert check['allclose_atol_1e-5'] and check['maximum_absolute_difference'] <= 1e-5
                            assert not check['diagnostic_subset_changes_rng_order']
                            counts['clean_control_checks'] += 1
                        metric = read(folder / 'metrics.json')
                        assert metric['complete'] and metric['pixel_mode'] == 'native-all'
                        assert metric['native_optional_metrics_complete']
                        assert metric['metric_provenance'] == expected_metric
                        assert metric['inference_config_sha256'] == _digest(config)
                        assert metric['predictions_sha256'] == _file_digest(folder / 'predictions.json')
                        assert metric['normal_test_count'] == len(record['test']['good'])
                        assert metric['defect_test_count'] == len(record['test']['bad'])
                        for key in ['pixel_auroc', 'pixel_ap', 'aupro_030']:
                            assert np.isfinite(metric['native_pixel_metrics'][key])
                        counts['native_complete'] += 1
                        counts['exact_clean_native_reuse'] += int('reuse_provenance' in metric['native_pixel_metrics'])
                    except (OSError, ValueError, KeyError, AssertionError) as exception:
                        errors.append({'folder': folder.relative_to(base).as_posix(), 'error': type(exception).__name__,
                                       'detail': str(exception)})
    observed = {p.parent.relative_to(base).as_posix() for p in base.glob('*/*/*/shot_8/seed_*/config.json')}
    if observed != expected:
        errors.append({'missing_configurations': sorted(expected - observed), 'unexpected_configurations': sorted(observed - expected)})
    exit_path = BASE / 'robustness_process_exit.json'
    exit_record = read(exit_path) if exit_path.is_file() else {'exit_code': None}
    native_exit_path = BASE / 'robustness_native_process_exit.json'
    native_exit = read(native_exit_path) if native_exit_path.is_file() else {'exit_code': None}
    summary = read(base / 'summary.json') if (base / 'summary.json').is_file() else {}
    complete = (counts['inference_complete'] == counts['native_complete'] == 228 and not errors
                and summary.get('complete') and exit_record.get('exit_code') == 0 and native_exit.get('exit_code') == 0)
    result = {'complete': bool(complete), 'expected_configurations': 228, **counts,
              'exact_configuration_set': observed == expected, 'errors': errors,
              'inference_process_exit': exit_record,
              'native_queue_process_exit': native_exit,
              'summary_sha256': _file_digest(base / 'summary.json') if summary else None,
              'protocol_sha256': _file_digest(BASE / 'robustness_experiment_plan.json'),
              'audit_code_sha256': _file_digest(__file__),
              'scope': 'Exact expected set; all inference/map hashes; references/calibration/test membership; unchanged thresholds; native metric provenance; observed inference exit'}
    (BASE / 'robustness_completion_audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    if not complete:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
