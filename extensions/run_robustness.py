"""Run the preregistered corrupt-query study with clean references/calibration.

One corrupted query is encoded once and consumed by all active seed/method
detectors before release. Corrupted features never enter the disk cache. Raw
patch maps, scores, and exact configuration records remain independently stored.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from protocol import CATEGORIES
from extensions.dino_engine import DinoFeatureEngine, DinoDetector
from extensions.extra_metrics import evaluate_images, evaluate_pixels, evaluate_pixels_native_streaming
from extensions.robustness import PARAMETERS, stable_seed, transform, transform_mask, protocol_description

BASE = ROOT / 'outputs/extensions_20261125'
MANIFEST = BASE / 'manifest.json'
METHODS = ('anomalydino', 'balanced_memory')
CONDITIONS = ['clean'] + [f'{kind}_s1' for kind in PARAMETERS] + [f'{kind}_s2' for kind in PARAMETERS]


def write_json(path, value):
    """Per-process temporary paths allow CPU evaluation to overlap inference."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def condition_record(condition):
    if condition == 'clean':
        return {'id': 'clean', 'kind': 'clean', 'severity': 0, 'parameter': None, 'formal_seeds': [0, 1, 2], 'scope': 'formal three-seed control'}
    kind, severity = condition.rsplit('_s', 1)
    severity = int(severity)
    if kind not in PARAMETERS or severity not in PARAMETERS[kind]:
        raise ValueError(f'Unregistered corruption: {condition}')
    return {'id': condition, 'kind': kind, 'severity': severity, 'parameter': PARAMETERS[kind][severity],
            'formal_seeds': [0, 1, 2] if severity == 1 else [0],
            'scope': 'formal three-seed corruption' if severity == 1 else 'prespecified seed-0 severity sensitivity'}


def experiment_protocol():
    return {
        'version': 2, 'status': 'predeclared_before_corrupted_test_inference',
        'categories': list(CATEGORIES), 'methods': list(METHODS), 'shots': [8],
        'conditions': [condition_record(c) for c in CONDITIONS], 'expected_configurations': 228,
        'references': 'clean official 8-shot selections, identical to legacy results',
        'thresholds': 'unchanged 95th-percentile thresholds from original clean calibration; no corruption adaptation',
        'query_order': 'sorted bad images, clean calibration images, sorted good images, matching official order',
        'calibration_query_purpose': 'advance per-detector PCA random state consistently; never refit thresholds',
        'feature_cache': 'clean reference/calibration features may use disk cache; corrupted query features are single-use RAM records shared across active detectors',
        'timing': 'cached/shared throughput diagnostic only; no end-to-end latency comparison claimed',
        'default_pixel_metrics': 'exact native AUROC, AP and AUPRO with valid-support exclusion; two-pass streaming evaluator',
        'formal_completion_required_pixel_mode': 'native-all',
        'evaluation_staging': 'GPU inference may finish with --skip-pixel; CPU --evaluate-only native-all completes metrics',
        'corruptions': protocol_description(),
        'interpretation': 'synthetic robustness with frozen clean banks and calibration, not real production domain transfer',
    }


def run_folder(base, condition, method, category, seed):
    return Path(base) / condition / method / category / 'shot_8' / f'seed_{seed}'


def map_file(folder, label, name):
    return Path(folder) / 'maps' / label / (Path(name).stem + '.npy')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def _file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes(relative_names):
    return {name: _file_digest(ROOT / name) for name in relative_names}


def inference_provenance(engine):
    return {
        'sources': source_hashes(['extensions/run_robustness.py', 'extensions/robustness.py',
                                 'extensions/dino_engine.py', 'memory_selection.py',
                                 'third_party/AnomalyDINO/src/post_eval.py']),
        'engine_identity': json.loads(json.dumps(engine.identity)),
        'raw_map_storage': 'float32; exact cast required before writing; restore float64 for official native rendering',
    }


def metric_provenance():
    return {
        'sources': source_hashes(['extensions/run_robustness.py', 'extensions/extra_metrics.py',
                                 'extensions/robustness.py', 'metrics.py',
                                 'third_party/AnomalyDINO/src/utils.py']),
        'map_rendering': 'restore raw grid to float64, then official dists2map bilinear native resize and sigma-4 Gaussian smoothing',
        'valid_support': 'reconstructed independently from recorded corruption geometry; invalid pixels excluded',
        'score_normalization': 'none',
    }


def save_inference_marker(folder, config):
    maps = {f'{label}/{name}': _file_digest(map_file(folder, label, name))
            for label, names in config['evaluation_images'].items() for name in names}
    marker = {'complete': True, 'config_sha256': _digest(config),
              'predictions_sha256': _file_digest(folder / 'predictions.json'),
              'map_count': len(maps), 'raw_map_sha256': maps}
    write_json(folder / 'inference_complete.json', marker)
    return marker


def inference_is_current(folder, config):
    path = folder / 'inference_complete.json'
    if not path.is_file() or not (folder / 'predictions.json').is_file():
        return False
    marker = json.loads(path.read_text(encoding='utf-8'))
    expected = {f'{label}/{name}' for label, names in config['evaluation_images'].items() for name in names}
    if not marker.get('complete') or marker.get('config_sha256') != _digest(config):
        return False
    if marker.get('predictions_sha256') != _file_digest(folder / 'predictions.json'):
        return False
    if set(marker.get('raw_map_sha256', {})) != expected:
        return False
    for label, names in config['evaluation_images'].items():
        for name in names:
            target = map_file(folder, label, name)
            if not target.is_file() or _file_digest(target) != marker['raw_map_sha256'][f'{label}/{name}']:
                return False
    return True


def _save_array(path, values):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    values = np.asarray(values)
    stored = values.astype(np.float32)
    if not np.array_equal(values, stored.astype(values.dtype)):
        raise ValueError('Raw score cast would lose precision; update storage protocol explicitly')
    with temporary.open('wb') as target:
        np.save(target, stored, allow_pickle=False)
    os.replace(temporary, path)


def _read_image(path):
    array = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if array is None:
        raise ValueError(f'Cannot decode query: {path}')
    return cv2.cvtColor(array, cv2.COLOR_BGR2RGB)


def native_pairs(folder, config, data_root, record):
    """Regenerate exact geometric labels/support; predictions remain unscaled."""
    from src.utils import dists2map
    category = config['category']
    condition = config['condition']
    for label in ['good', 'bad']:
        for name in config['evaluation_images'][label]:
            with Image.open(data_root / category / 'test' / label / name) as im:
                width, height = im.size
            mask = np.zeros((height, width), dtype=np.uint8)
            if label == 'bad':
                with Image.open(data_root / category / 'ground_truth/bad' / (Path(name).stem + '.png')) as im:
                    mask = (np.asarray(im) > 0).astype(np.uint8)
            mask, valid = transform_mask(mask, condition['kind'], condition['severity'])
            raw = np.load(map_file(folder, label, name), allow_pickle=False).astype(np.float64)
            prediction = dists2map(raw, (height, width))
            if not np.isfinite(prediction).all():
                raise ValueError('Nonfinite native heatmap')
            yield prediction, mask, valid


def reusable_clean_native_metrics(folder, config, data_root, record, predictions):
    """Reuse independently recomputed legacy metrics only after exact evidence checks."""
    if config['condition']['id'] != 'clean' or config['diagnostic']:
        return None
    category, method, seed = config['category'], config['method'], config['seed']
    original = ROOT / f'outputs/{method}/{category}/shot_8/seed_{seed}'
    source_metric = BASE / f'optional_legacy/{method}/{category}/shot_8/seed_{seed}/metrics.json'
    if not source_metric.is_file():
        return None
    prior = json.loads(source_metric.read_text(encoding='utf-8'))
    signature = prior.get('evaluation_signature', {})
    if (signature.get('rendering') != 'dino' or not signature.get('pixel')
            or prior.get('evaluation_protocol', {}).get('excluded_pixel_count', 0) != 0
            or prior.get('evaluation_protocol', {}).get('raster') != 'native supplied raster; unchanged'):
        return None
    for name in ['ext_evaluate.py', 'extra_metrics.py', 'reliability.py']:
        if signature.get('metric_implementation_sha256', {}).get(name) != _file_digest(ROOT / 'extensions' / name):
            return None
    if signature.get('predictions_sha256') != _file_digest(original / 'predictions.json'):
        return None
    original_config = json.loads((original / 'config.json').read_text())
    if signature.get('config_sha256') != _digest(original_config) or signature.get('record_sha256') != _digest(record):
        return None
    original_manifest = json.loads((ROOT / 'outputs/reference_manifest.json').read_text())
    original_scores = json.loads((original / 'predictions.json').read_text())
    if (record != original_manifest['categories'][category] or config['evaluation_images'] != record['test']
            or config['references'] != original_config['references'] or config['calibration'] != record['calibration']
            or config['threshold'] != prior['demo_threshold'] or set(predictions) != set(original_scores)):
        return None
    if any(item['score'] != original_scores[name]['score'] for name, item in predictions.items()):
        return None
    original_data = ROOT / 'data/VisA_pytorch/1cls'
    for split, names in [('train/good', config['calibration'] + config['references'])]:
        for name in names:
            if not (data_root / category / split / name).samefile(original_data / category / split / name):
                return None
    checked = 0
    original_map_metadata = []
    for label in ['good', 'bad']:
        names = record['test'][label]
        for name in names:
            if not (data_root / category / 'test' / label / name).samefile(original_data / category / 'test' / label / name):
                return None
            old_path = original / f'anomaly_maps/seed={seed}/{category}/test/{label}/{Path(name).stem}.npy'
            if not old_path.is_file():
                return None
            stat = old_path.stat()
            original_map_metadata.append({'file': f'{label}/{name}', 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
            old = np.load(old_path, allow_pickle=False)
            new = np.load(map_file(folder, label, name), allow_pickle=False)
            if old.dtype != np.float64 or not np.array_equal(old, new.astype(np.float64)):
                return None
            if label == 'bad':
                name_mask = Path(name).stem + '.png'
                with Image.open(original_data / category / 'ground_truth/bad' / name_mask) as a, Image.open(data_root / category / 'ground_truth/bad' / name_mask) as b:
                    if not np.array_equal(np.asarray(a) > 0, np.asarray(b) > 0):
                        return None
            checked += 1
    if signature.get('map_metadata_sha256') != _digest(original_map_metadata):
        return None
    result = {key: prior[key] for key in ['pixel_auroc', 'pixel_ap', 'aupro_030', 'evaluation_protocol']}
    result['reuse_provenance'] = {
        'source_metrics': str(source_metric.relative_to(ROOT)), 'source_metrics_sha256': _file_digest(source_metric),
        'source_evaluation_signature': signature, 'exact_raw_maps_compared': checked,
        'all_image_and_calibration_scores_exact': True, 'all_test_masks_exact': True,
        'references_and_calibration_membership_identical': True,
        'rendering': 'identical raw float64 values enter unchanged official dists2map; all native pixels valid',
    }
    return result


def evaluate_run(folder, config, data_root, record, pixel_mode, metric_device):
    from metrics import exact_pixel_auroc
    pred = json.loads((folder / 'predictions.json').read_text(encoding='utf-8'))
    labels, scores = [], []
    for label in ['good', 'bad']:
        for name in config['evaluation_images'][label]:
            labels.append(int(label == 'bad')); scores.append(pred[f'{label}/{name}']['score'])
    result = evaluate_images(labels, scores)
    threshold = config['threshold']
    result.update({
        'category': config['category'], 'method': config['method'], 'shot': 8, 'seed': config['seed'],
        'condition': config['condition']['id'], 'threshold': threshold,
        'false_positives': sum(y == 0 and s > threshold for y, s in zip(labels, scores)),
        'false_negatives': sum(y == 1 and s <= threshold for y, s in zip(labels, scores)),
        'normal_test_count': labels.count(0), 'defect_test_count': labels.count(1),
        'threshold_policy': 'legacy clean-calibration threshold reused without refitting',
        'pixel_mode': pixel_mode,
        'metric_provenance': metric_provenance(),
        'inference_config_sha256': _digest(config),
        'predictions_sha256': _file_digest(folder / 'predictions.json'),
    })
    pairs = lambda: native_pairs(folder, config, data_root, record)
    if pixel_mode == 'native-all':
        pixel = reusable_clean_native_metrics(folder, config, data_root, record, pred)
        if pixel is None:
            pixel = evaluate_pixels_native_streaming(pairs)
        result['native_pixel_metrics'] = pixel
        result['pixel_auroc_native'] = pixel['pixel_auroc']
    elif pixel_mode in ['native-auroc-grid256', 'grid256-only']:
        if pixel_mode == 'native-auroc-grid256':
            def valid_pairs():
                for prediction, mask, valid in pairs():
                    yield prediction[valid].reshape(1, -1), mask[valid].reshape(1, -1)
            result['pixel_auroc_native'] = exact_pixel_auroc(valid_pairs, device=metric_device)
            result['native_auroc_protocol'] = 'exact rank counting over all valid native pixels, including normal images; no score normalization'
        result['optional_grid256_metrics'] = evaluate_pixels(pairs, max_side=256)
    else:
        result['pixel_evaluation'] = 'diagnostic only; not evaluated'
    result['complete'] = pixel_mode == 'native-all' and not config['diagnostic']
    result['mandatory_native_auroc_complete'] = pixel_mode in ['native-all', 'native-auroc-grid256']
    result['native_optional_metrics_complete'] = pixel_mode == 'native-all'
    result['diagnostic'] = config['diagnostic']
    write_json(folder / 'metrics.json', result)
    return result


def summarize(base):
    records = []
    missing = []
    expected_metric_identity = metric_provenance()
    for condition in CONDITIONS:
        definition = condition_record(condition)
        for method in METHODS:
            per_seed = []
            for seed in definition['formal_seeds']:
                category_rows = []
                for category in CATEGORIES:
                    path = run_folder(base, condition, method, category, seed) / 'metrics.json'
                    if not path.is_file():
                        missing.append(str(path.relative_to(base))); continue
                    row = json.loads(path.read_text(encoding='utf-8'))
                    if (not row.get('complete') or not row.get('native_optional_metrics_complete')
                            or row.get('metric_provenance') != expected_metric_identity):
                        missing.append(str(path.relative_to(base))); continue
                    category_rows.append(row)
                if len(category_rows) == len(CATEGORIES):
                    values = {'seed': seed, 'category_count': len(category_rows)}
                    for metric in ['image_auroc', 'image_ap', 'pixel_auroc_native']:
                        if all(metric in r for r in category_rows):
                            values[metric] = float(np.mean([r[metric] for r in category_rows]))
                    for metric in ['pixel_auroc', 'pixel_ap', 'aupro_030']:
                        if all('native_pixel_metrics' in r for r in category_rows):
                            values[metric + '_native'] = float(np.mean([r['native_pixel_metrics'][metric] for r in category_rows]))
                        if all('optional_grid256_metrics' in r for r in category_rows):
                            values[metric + '_grid256'] = float(np.mean([r['optional_grid256_metrics'][metric] for r in category_rows]))
                    values['fpr'] = float(np.mean([r['false_positives'] / r['normal_test_count'] for r in category_rows]))
                    values['fnr'] = float(np.mean([r['false_negatives'] / r['defect_test_count'] for r in category_rows]))
                    per_seed.append(values)
            if len(per_seed) == len(definition['formal_seeds']):
                summary = {'condition': condition, 'method': method, 'scope': definition['scope'],
                           'seed_count': len(per_seed), 'per_seed_category_macros': per_seed}
                for metric in per_seed[0]:
                    if metric not in ['seed', 'category_count']:
                        values = [s[metric] for s in per_seed]
                        summary[metric] = {'mean': float(np.mean(values)), 'std_ddof0': float(np.std(values)) if len(values) > 1 else None}
                records.append(summary)
    result = {'complete': not missing, 'expected_configurations': 228, 'missing_or_incomplete_count': len(missing),
              'missing_or_incomplete': missing, 'summary': records,
              'aggregation': 'equal six-category mean per seed; population SD over three seeds; seed-0 sensitivity has no SD'}
    write_json(Path(base) / 'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--categories', nargs='+', choices=CATEGORIES, default=list(CATEGORIES))
    parser.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument('--seeds', nargs='+', type=int, choices=[0, 1, 2], default=[0, 1, 2])
    parser.add_argument('--pixel-mode', choices=['native-auroc-grid256', 'native-all', 'grid256-only', 'skip'], default='native-all')
    parser.add_argument('--skip-pixel', action='store_true', help='Inference and image scores only; native metrics remain incomplete')
    parser.add_argument('--metric-device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--limit-per-label', type=int, default=0, help='Smoke only: isolated diagnostic output and incomplete flags')
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--summarize-only', action='store_true')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--cache-dir', type=Path, default=BASE / 'cache/dino_single_last')
    args = parser.parse_args()
    if args.skip_pixel:
        args.pixel_mode = 'skip'
    if args.limit_per_label < 0:
        raise ValueError('limit-per-label cannot be negative')
    base = BASE / ('runs_robustness_smoke' if args.limit_per_label else 'runs_robustness')
    base.mkdir(parents=True, exist_ok=True)
    progress_path = base / (('progress_evaluation_' + '_'.join(args.categories) + '.json')
                            if args.evaluate_only else 'progress_inference.json')
    if args.summarize_only:
        print(json.dumps(summarize(base), indent=2)); return
    protocol = experiment_protocol()
    plan_path = BASE / 'robustness_experiment_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text(encoding='utf-8')) != protocol:
        raise RuntimeError('Refusing to replace a different preregistered robustness plan')
    write_json(plan_path, protocol)
    manifest_bytes = MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    data_root = Path(manifest['data_root'])
    engine = DinoFeatureEngine(device=args.device, cache_dir=args.cache_dir, layers=(11,), cpu_threads=4)
    inference_identity = inference_provenance(engine)
    current_metric_identity = metric_provenance()
    for category in args.categories:
        category_record = manifest['categories'][category]
        configs = {}
        pending = {}
        needs_inference = {}
        for condition in args.conditions:
            definition = condition_record(condition)
            for seed in definition['formal_seeds']:
                if seed not in args.seeds:
                    continue
                for method in METHODS:
                    folder = run_folder(base, condition, method, category, seed)
                    source_metrics = ROOT / f'outputs/{method}/{category}/shot_8/seed_{seed}/metrics.json'
                    source_predictions = source_metrics.with_name('predictions.json')
                    legacy_metrics = json.loads(source_metrics.read_text())
                    tests = {label: (names[:args.limit_per_label] if args.limit_per_label else names)
                             for label, names in category_record['test'].items()}
                    config = {
                        'version': 2, 'method': method, 'category': category, 'shot': 8, 'seed': seed,
                        'condition': definition, 'references': category_record['references'][f'8:{seed}'],
                        'threshold': legacy_metrics['demo_threshold'], 'threshold_source': str(source_metrics.relative_to(ROOT)),
                        'legacy_predictions_sha256': hashlib.sha256(source_predictions.read_bytes()).hexdigest(),
                        'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
                        'evaluation_images': tests, 'diagnostic': bool(args.limit_per_label),
                        'resolution': 448, 'layers': [11],
                        'score_policy': 'official query mask and top-one-percent aggregation; RNG state independent per method/seed',
                        'calibration': category_record['calibration'],
                        'timing_policy': 'shared/cached throughput only; not end-to-end inference latency',
                        'corrupt_feature_disk_cache': False,
                        'inference_provenance': inference_identity,
                    }
                    folder.mkdir(parents=True, exist_ok=True)
                    config_path = folder / 'config.json'
                    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')) != config:
                        raise RuntimeError(f'Refusing incompatible robustness run: {folder}')
                    write_json(config_path, config)
                    configs[(condition, method, seed)] = config
                    metric_path = folder / 'metrics.json'
                    verified_inference = inference_is_current(folder, config)
                    old_metric = json.loads(metric_path.read_text()) if metric_path.is_file() else {}
                    if (verified_inference and old_metric.get('complete')
                            and old_metric.get('metric_provenance') == current_metric_identity
                            and old_metric.get('inference_config_sha256') == _digest(config)
                            and old_metric.get('predictions_sha256') == _file_digest(folder / 'predictions.json')):
                        continue
                    pending[(condition, method, seed)] = folder
                    needs_inference[(condition, method, seed)] = not verified_inference
        detector_keys = sorted({(m, s) for (c, m, s), needed in needs_inference.items() if needed})
        detectors = {}
        if not args.evaluate_only:
            for method, seed in detector_keys:
                refs = [data_root / category / 'train/good' / name for name in category_record['references'][f'8:{seed}']]
                detectors[(method, seed)] = DinoDetector(engine, refs, method=method, seed=seed,
                                                        ratio=1.0 if method == 'anomalydino' else .25)
        for condition in args.conditions:
            keys = [(method, seed) for c, method, seed in pending if c == condition]
            if not keys:
                continue
            definition = condition_record(condition)
            predict_keys = [key for key in keys if needs_inference[(condition, *key)]]
            if predict_keys and not args.evaluate_only:
                predictions = {key: {} for key in predict_keys}
                for key in predict_keys:
                    detectors[key].reset_query_rng()
                test_names = configs[(condition, *keys[0])]['evaluation_images']
                ordered = [('bad', test_names['bad']), ('calibration', category_record['calibration']), ('good', test_names['good'])]
                extraction_seconds = 0.0
                start = time.perf_counter()
                completed_queries = 0
                for label, names in ordered:
                    for name in names:
                        path = data_root / category / ('train/good' if label == 'calibration' else f'test/{label}') / name
                        if condition == 'clean' or label == 'calibration':
                            features = engine.extract(path, use_cache=True)
                        else:
                            rgb = _read_image(path)
                            query, _, _ = transform(rgb, None, definition['kind'], definition['severity'],
                                                    stable_seed(category, name, definition['kind'], definition['severity']))
                            features = engine.extract(query, use_cache=False)
                        extraction_seconds += 0.0 if features.cache_hit else features.extraction_seconds
                        for key in predict_keys:
                            method, seed = key
                            raw, score = detectors[key].predict_record(features)
                            predictions[key][f'{label}/{name}'] = {'score': score}
                            if label != 'calibration':
                                _save_array(map_file(pending[(condition, method, seed)], label, name), raw)
                        del features
                        completed_queries += 1
                        if completed_queries % 20 == 0:
                            write_json(progress_path, {'status': 'predicting', 'category': category,
                                      'condition': condition, 'completed_shared_queries': completed_queries,
                                      'active_configurations': len(predict_keys), 'elapsed_seconds': time.perf_counter() - start})
                    for key in predict_keys:
                        write_json(pending[(condition, *key)] / 'predictions_partial.json', predictions[key])
                elapsed = time.perf_counter() - start
                for method, seed in predict_keys:
                    folder = pending[(condition, method, seed)]
                    write_json(folder / 'predictions.json', predictions[(method, seed)])
                    resources = {k: v for k, v in detectors[(method, seed)].resources.items() if k != 'selection_indices'}
                    resources.update({'shared_condition_wall_seconds': elapsed, 'shared_fresh_extraction_seconds': extraction_seconds,
                                      'shared_active_detectors': len(predict_keys), 'end_to_end_latency_claimed': False,
                                      'diagnostic_only_timing': True, 'corrupt_feature_disk_cache': False})
                    write_json(folder / 'resources.json', resources)
                    if condition == 'clean':
                        legacy = json.loads((ROOT / f'outputs/{method}/{category}/shot_8/seed_{seed}/predictions.json').read_text())
                        differences = [abs(item['score'] - legacy[name]['score']) for name, item in predictions[(method, seed)].items()]
                        write_json(folder / 'legacy_score_check.json', {'maximum_absolute_difference': max(differences),
                                   'allclose_atol_1e-5': bool(max(differences) <= 1e-5),
                                   'diagnostic_subset_changes_rng_order': bool(args.limit_per_label)})
                        if not args.limit_per_label and max(differences) > 1e-5:
                            raise RuntimeError(f'Clean control differs from legacy scoring: {folder}')
                    save_inference_marker(folder, configs[(condition, method, seed)])
                print(f'Predicted {category}/{condition}: {len(predict_keys)} configurations, shared elapsed {elapsed:.1f}s', flush=True)
            for method, seed in keys:
                folder = pending[(condition, method, seed)]
                if not inference_is_current(folder, configs[(condition, method, seed)]):
                    raise RuntimeError(f'No complete hash-verified inference to evaluate: {folder}')
                write_json(progress_path, {'status': 'evaluating', 'category': category,
                          'condition': condition, 'method': method, 'seed': seed, 'pixel_mode': args.pixel_mode})
                result = evaluate_run(folder, configs[(condition, method, seed)], data_root, category_record, args.pixel_mode, args.metric_device)
                print(json.dumps({'category': category, 'condition': condition, 'method': method, 'seed': seed,
                                  'image_auroc': result['image_auroc'], 'pixel_auroc_native': result.get('pixel_auroc_native'),
                                  'complete': result['complete']}), flush=True)
        del detectors
        gc.collect()
    result = summarize(base)
    write_json(progress_path, {'status': 'complete' if result['complete'] else 'selected_scope_finished',
                                       'missing_or_incomplete_count': result['missing_or_incomplete_count']})
    print(json.dumps({'complete': result['complete'], 'missing_or_incomplete_count': result['missing_or_incomplete_count']}))


if __name__ == '__main__':
    main()
