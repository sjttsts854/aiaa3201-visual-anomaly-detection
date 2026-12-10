"""Post-hoc image-score support ablation; never changes formal model outputs."""
from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision.transforms.functional import resize
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from protocol import CATEGORIES
from extensions.run_robustness import BASE, MANIFEST, METHODS, run_folder, map_file, _file_digest, write_json
from extensions.robustness import transform_mask
from extensions.extra_metrics import evaluate_images
from src.post_eval import mean_top1p
from src.utils import limit_cpu_threads

OUT = BASE / 'robustness_padding_diagnostic'
RULES = ('official', 'fully_valid', 'majority_valid')


def plan():
    return {
        'scope': 'Post-hoc score-only mechanism diagnostic designed after observing rotation FPR; not a preregistered method improvement',
        'condition': 'rotation_s1', 'categories': list(CATEGORIES), 'methods': list(METHODS),
        'shots': [8], 'seeds': [0, 1, 2], 'source_configurations': 36, 'derived_variant_configurations': 72,
        'rules': {'fully_valid': 'retain a patch only if all 196 projected support pixels are valid',
                  'majority_valid': 'retain a patch if at least 98 of 196 projected support pixels are valid'},
        'geometry': 'nearest-neighbor support resize with torchvision size=448, unchanged aspect ratio, top-left crop to multiple of 14, then 14x14 patch fractions',
        'scoring': 'zero excluded raw patch scores; retain original full-grid top-1-percent k; no renormalization or new feature inference',
        'thresholds': 'unchanged original 20-normal clean calibration thresholds; no recalibration or parameter selection',
        'checks': 'reaggregate every rotation raw map to its official score; verify all-valid support preserves all corresponding clean test scores',
        'reporting': 'image AUROC/AP/FPR/FNR and support fractions; both rules retained; no localization metric or production-benefit claim',
        'causal_limits': 'Direct score support changes only. Valid-patch features still include global ViT context from reflected padding. Removing boundary patches also changes available evidence; this does not isolate pure pose or establish production benefit.',
    }


def support_fractions(shape, grid, condition):
    _, valid = transform_mask(np.zeros(shape, np.uint8), 'clean' if condition == 'clean' else 'rotation',
                              0 if condition == 'clean' else 1)
    projected = np.asarray(resize(Image.fromarray(valid.astype(np.uint8) * 255), 448,
                                  interpolation=InterpolationMode.NEAREST)) > 0
    height, width = projected.shape
    assert (height // 14, width // 14) == tuple(grid), 'Support projection differs from actual feature geometry'
    projected = projected[:grid[0] * 14, :grid[1] * 14]
    fractions = projected.reshape(grid[0], 14, grid[1], 14).mean(axis=(1, 3))
    return fractions


def score_variant(raw, fractions, rule):
    keep = np.ones(raw.shape, bool) if rule == 'official' else fractions == 1 if rule == 'fully_valid' else fractions >= .5
    return float(mean_top1p(np.where(keep, raw, 0).ravel())), float(keep.mean())


def main():
    limit_cpu_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    declaration = plan()
    plan_path = OUT / 'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != declaration:
        raise RuntimeError('Refusing to replace a different diagnostic plan')
    write_json(plan_path, declaration)  # Fixed before the first variant score is computed.
    manifest = json.loads(MANIFEST.read_text())
    data = Path(manifest['data_root'])
    cache = {}
    per_run, per_image, source_inputs = [], [], []
    clean_checks = rotation_checks = 0
    maximum_original_difference = 0.
    for category in CATEGORIES:
        for method in METHODS:
            for seed in [0, 1, 2]:
                for condition in ['clean', 'rotation_s1']:
                    folder = run_folder(BASE / 'runs_robustness', condition, method, category, seed)
                    config = json.loads((folder / 'config.json').read_text())
                    predictions = json.loads((folder / 'predictions.json').read_text())
                    marker = json.loads((folder / 'inference_complete.json').read_text())
                    source_inputs.append({'folder': str(folder.relative_to(ROOT)),
                                          **{name + '_sha256': _file_digest(folder / name) for name in ['config.json', 'predictions.json', 'inference_complete.json']}})
                    labels, scores, retained = [], {rule: [] for rule in RULES}, {rule: [] for rule in RULES}
                    for label in ['good', 'bad']:
                        for name in config['evaluation_images'][label]:
                            path = map_file(folder, label, name)
                            payload = path.read_bytes()
                            assert hashlib.sha256(payload).hexdigest() == marker['raw_map_sha256'][f'{label}/{name}']
                            raw = np.load(io.BytesIO(payload), allow_pickle=False).astype(np.float64)
                            with Image.open(data / category / 'test' / label / name) as image:
                                width, height = image.size
                            cache_key = ((height, width), raw.shape, condition)
                            if cache_key not in cache:
                                cache[cache_key] = support_fractions((height, width), raw.shape, condition)
                            fractions = cache[cache_key]
                            original = float(mean_top1p(raw.ravel()))
                            difference = abs(original - predictions[f'{label}/{name}']['score'])
                            maximum_original_difference = max(maximum_original_difference, difference)
                            assert difference <= 1e-12
                            if condition == 'clean':
                                assert (fractions == 1).all()
                                assert all(score_variant(raw, fractions, rule)[0] == original for rule in RULES)
                                clean_checks += 1
                                continue
                            rotation_checks += 1
                            labels.append(int(label == 'bad'))
                            item = {'category': category, 'method': method, 'seed': seed, 'label': label, 'name': name,
                                    'native_shape': [height, width], 'patch_grid': list(raw.shape),
                                    'mean_patch_valid_fraction': float(fractions.mean()), 'threshold': config['threshold']}
                            for rule in RULES:
                                score, fraction = score_variant(raw, fractions, rule)
                                scores[rule].append(score); retained[rule].append(fraction)
                                item[rule] = {'score': score, 'retained_patch_fraction': fraction}
                            per_image.append(item)
                    if condition == 'clean':
                        continue
                    for rule in RULES:
                        values = scores[rule]
                        row = {'category': category, 'method': method, 'seed': seed, 'rule': rule,
                               **evaluate_images(labels, values),
                               'fpr': float(np.mean([score > config['threshold'] for score, label in zip(values, labels) if label == 0])),
                               'fnr': float(np.mean([score <= config['threshold'] for score, label in zip(values, labels) if label == 1])),
                               'retained_patch_fraction': float(np.mean(retained[rule]))}
                        per_run.append(row)
    summary = []
    for method in METHODS:
        for rule in RULES:
            seeds = []
            for seed in [0, 1, 2]:
                rows = [row for row in per_run if (row['method'], row['rule'], row['seed']) == (method, rule, seed)]
                assert len(rows) == 6
                seeds.append({'seed': seed, **{metric: float(np.mean([row[metric] for row in rows]))
                                              for metric in ['image_auroc', 'image_ap', 'fpr', 'fnr', 'retained_patch_fraction']}})
            summary.append({'method': method, 'rule': rule, 'per_seed_category_macros': seeds,
                            **{metric: {'mean': float(np.mean([row[metric] for row in seeds])),
                                        'std_ddof0': float(np.std([row[metric] for row in seeds]))}
                               for metric in ['image_auroc', 'image_ap', 'fpr', 'fnr', 'retained_patch_fraction']}})
    result = {'complete': True, 'formal_results_unchanged': True, 'posthoc': True,
              'plan': declaration, 'plan_sha256': _file_digest(plan_path),
              'sources': {str(path.relative_to(ROOT)): _file_digest(path) for path in [Path(__file__), ROOT / 'extensions/robustness.py', ROOT / 'extensions/extra_metrics.py', ROOT / 'third_party/AnomalyDINO/src/backbones.py', ROOT / 'third_party/AnomalyDINO/src/post_eval.py']},
              'manifest_sha256': _file_digest(MANIFEST), 'source_inputs': source_inputs,
              'clean_score_checks': clean_checks, 'rotation_score_checks': rotation_checks,
              'maximum_original_score_difference': maximum_original_difference,
              'source_configurations': 36, 'derived_variant_configurations': 72,
              'per_run': per_run, 'summary': summary}
    write_json(OUT / 'per_image.json', per_image)
    write_json(OUT / 'analysis.json', result)
    print(json.dumps({'complete': True, 'clean_score_checks': clean_checks, 'rotation_score_checks': rotation_checks,
                      'maximum_original_score_difference': maximum_original_difference, 'summary': summary}, indent=2))


if __name__ == '__main__':
    main()
