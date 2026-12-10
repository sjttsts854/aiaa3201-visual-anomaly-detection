"""CPU-only plots of the frozen robustness experiment; never runs a model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from extensions.qualitative import _native_map, _add_zoom
from extensions.robustness import transform, stable_seed

BASE = ROOT / 'outputs/extensions_20261125'
RUNS = BASE / 'runs_robustness'
OUT = BASE / 'qualitative/robustness'
PRIMARY = ['clean', 'brightness_s1', 'noise_s1', 'blur_s1', 'rotation_s1']
SENSITIVITY = ['brightness_s2', 'noise_s2', 'blur_s2', 'rotation_s2']
METHODS = ['anomalydino', 'balanced_memory']
TITLES = {'anomalydino': 'Full bank', 'balanced_memory': 'Balanced 25%'}
LABELS = {'clean': 'Clean', 'brightness_s1': 'Brightness 0.7', 'noise_s1': 'Noise 0.03',
          'blur_s1': 'Blur sigma 1', 'rotation_s1': 'Rotation -10 deg + scale',
          'brightness_s2': 'Brightness 1.3', 'noise_s2': 'Noise 0.06',
          'blur_s2': 'Blur sigma 2', 'rotation_s2': 'Rotation +10 deg + scale'}


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, record):
    Path(path).write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def summary_plots():
    """Show population SD of seed-level category macros, never pooled images."""
    plt = _plt()
    path = RUNS / 'summary.json'
    summary = _json(path)
    if not summary['complete']:
        raise RuntimeError('Summary figures require all 228 native-evaluated configurations')
    rows = {(row['condition'], row['method']): row for row in summary['summary']}
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = [('image_auroc', 'Image AUROC (%)'), ('fpr', 'False-positive rate (%)'),
               ('fnr', 'False-negative rate (%)')]
    colors = ['#375f91', '#d18d37']
    figure, axes = plt.subplots(3, 2, figsize=(13, 10), layout='constrained')
    paired_rows = []
    for row_index, (metric, title) in enumerate(metrics):
        for method_index, method in enumerate(METHODS):
            primary = [rows[(condition, method)] for condition in PRIMARY]
            if any(row['seed_count'] != 3 for row in primary):
                raise RuntimeError('Primary plots require exactly three seeds')
            offset = (method_index - .5) * .36
            means = [row[metric]['mean'] * 100 for row in primary]
            deviations = [row[metric]['std_ddof0'] * 100 for row in primary]
            axes[row_index, 0].bar(np.arange(5) + offset, means, .36, yerr=deviations,
                                  color=colors[method_index], capsize=3, label=TITLES[method])
            clean = {row['seed']: row[metric] for row in primary[0]['per_seed_category_macros']}
            differences = [[100 * (value[metric] - clean[value['seed']])
                            for value in row['per_seed_category_macros']] for row in primary[1:]]
            axes[row_index, 1].bar(np.arange(4) + offset, np.mean(differences, axis=1), .36,
                                  yerr=np.std(differences, axis=1), color=colors[method_index], capsize=3)
            for condition, values in zip(PRIMARY[1:], differences):
                paired_rows.append({'condition': condition, 'method': method, 'metric': metric,
                                    'seed_paired_changes_percentage_points': values,
                                    'mean_change_percentage_points': float(np.mean(values)),
                                    'std_ddof0_percentage_points': float(np.std(values))})
        axes[row_index, 0].set_ylabel(title)
        axes[row_index, 1].set_ylabel('Change from clean (percentage points)')
        axes[row_index, 1].axhline(0, color='black', linewidth=.7)
        for column, conditions in enumerate([PRIMARY, PRIMARY[1:]]):
            axes[row_index, column].set_xticks(range(len(conditions)), [LABELS[c] for c in conditions],
                                               rotation=20, ha='right', fontsize=8)
            axes[row_index, column].grid(axis='y', alpha=.2)
    axes[0, 0].legend(frameon=False)
    axes[0, 0].set_title('Six-category macro means; three seeds')
    axes[0, 1].set_title('Paired seed differences from clean')
    figure.suptitle('Frozen clean calibration under prespecified corruptions\nError bars: population SD over seeds, not confidence intervals')
    figure.savefig(OUT / 'primary_operating_points.png', dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(3, 2, figsize=(13, 11), layout='constrained', sharex='row')
    conditions = PRIMARY + SENSITIVITY
    for column, method in enumerate(METHODS):
        for index, (metric, title) in enumerate(metrics):
            values = []
            for condition in conditions:
                seeds = rows[(condition, method)]['per_seed_category_macros']
                values.append(100 * next(row[metric] for row in seeds if row['seed'] == 0))
            axes[index, column].barh(range(len(conditions)), values,
                                     color=['#7f8b99'] + ['#375f91'] * 4 + ['#d18d37'] * 4)
            axes[index, column].set_yticks(range(len(conditions)), [LABELS[c] for c in conditions], fontsize=8)
            axes[index, column].invert_yaxis()
            axes[index, column].set_xlabel(title)
            axes[index, column].grid(axis='x', alpha=.2)
        axes[0, column].set_title(TITLES[method])
    figure.suptitle('Prespecified seed-0 sensitivity only: no three-seed claim\nBrightness and rotation levels are opposite directions, not ordered strengths')
    figure.savefig(OUT / 'seed0_sensitivity.png', dpi=180)
    plt.close(figure)
    _write(OUT / 'plot_provenance.json', {
        'source_summary': str(path.relative_to(ROOT)), 'source_summary_sha256': _sha(path),
        'plot_code_sha256': _sha(__file__), 'paired_changes': paired_rows,
        'thresholds': 'Unchanged category/method/seed clean normal-calibration thresholds',
        'aggregation': 'Equal six-category macro per seed; primary mean and population SD across seeds 0/1/2; sensitivity uses seed 0 only',
        'causal_limits': 'Synthetic corruptions, observational method comparisons; no tuning or selection with these test outcomes',
    })
    table_metrics = ['image_auroc', 'image_ap', 'pixel_auroc_native', 'pixel_ap_native', 'aupro_030_native', 'fpr', 'fnr']
    fields = ['condition', 'method', 'scope', 'seed_count']
    fields += [f'{metric}_{stat}_percent' for metric in table_metrics for stat in ['mean', 'std_ddof0']]
    with (OUT / 'summary_table.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summary['summary']:
            table_row = {field: row[field] for field in ['condition', 'method', 'scope', 'seed_count']}
            for metric in table_metrics:
                for stat in ['mean', 'std_ddof0']:
                    value = row[metric][stat]
                    table_row[f'{metric}_{stat}_percent'] = '' if value is None else 100 * value
            writer.writerow(table_row)
    (OUT / 'index.md').write_text(
        '# Robustness supplement\n\n'
        'All 228 configurations use native pixel evaluation. The main comparison averages six categories within each seed, then reports three-seed mean and population standard deviation. The alternative levels are a separate seed-0 sensitivity study. Clean calibration thresholds remain fixed.\n\n'
        '[Complete result table (CSV)](summary_table.csv) · [Plot provenance and paired seed changes](plot_provenance.json)\n\n'
        '## Main conditions and paired changes\n\n![Main robustness results](primary_operating_points.png)\n\n'
        '## Seed-0 sensitivity\n\nBrightness and rotation levels are opposite directions, not ordered strengths. No uncertainty estimate is inferred from a single seed.\n\n![Sensitivity results](seed0_sensitivity.png)\n\n'
        '## Fixed qualitative case\n\nThe first sorted defective candle image is retained regardless of prediction quality. Gray display shading marks reflected pixels excluded from pixel evaluation; the model receives reflected RGB fill.\n\n![Fixed candle case](fixed_candle_corruptions.png)\n', encoding='utf-8')


def fixed_case_plot():
    """Always the first sorted candle defect, regardless of prediction quality."""
    plt = _plt()
    manifest = _json(BASE / 'manifest.json')
    category, label, seed = 'candle', 'bad', 0
    name = sorted(manifest['categories'][category]['test'][label])[0]
    data = Path(manifest['data_root']) / category
    decoded = cv2.imread(str(data / 'test' / label / name), cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError('Cannot decode the fixed candle image')
    original = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)  # exactly the inference decoder
    with Image.open(data / 'ground_truth/bad' / (Path(name).stem + '.png')) as source:
        original_mask = np.asarray(source) > 0
    figure, axes = plt.subplots(len(PRIMARY), 4, figsize=(12, 13), layout='constrained')
    records = []
    for row, condition in enumerate(PRIMARY):
        kind, severity = ('clean', 0) if condition == 'clean' else (condition.rsplit('_s', 1)[0], 1)
        rgb, mask, valid = transform(original, original_mask, kind, severity,
                                     stable_seed(category, name, kind, severity))
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_ylabel(LABELS[condition], fontsize=9)
        axes[row, 1].imshow(rgb)
        axes[row, 1].imshow(np.ma.masked_where(~mask.astype(bool), mask), cmap='Reds', alpha=.85, vmin=0, vmax=1)
        _add_zoom(axes[row, 1], rgb, mask)
        for column, method in enumerate(METHODS, start=2):
            folder = RUNS / condition / method / category / 'shot_8' / f'seed_{seed}'
            if not (folder / 'inference_complete.json').is_file():
                raise RuntimeError(f'Fixed-case inference is not complete: {folder}')
            config = _json(folder / 'config.json')
            raw_path = folder / 'maps' / label / (Path(name).stem + '.npy')
            raw = np.load(raw_path, allow_pickle=False).astype(np.float64)
            prediction = _native_map(raw, original_mask.shape)
            score = _json(folder / 'predictions.json')[f'{label}/{name}']['score']
            threshold = config['threshold']
            axes[row, column].imshow(rgb)
            axes[row, column].imshow(prediction, cmap='magma', alpha=.65, vmin=0, vmax=1.5 * threshold)
            _add_zoom(axes[row, column], rgb, mask, prediction, threshold)
            axes[row, column].set_xlabel(f'{"NG" if score > threshold else "OK"} | s={score:.3f}, t={threshold:.3f}', fontsize=9)
            records.append({'condition': condition, 'method': method, 'score': score, 'threshold': threshold,
                            'map_sha256': _sha(raw_path), 'config_sha256': _sha(folder / 'config.json'),
                            'valid_native_pixels': int(valid.sum()), 'excluded_native_pixels': int((~valid).sum()),
                            'positive_valid_native_pixels': int((mask.astype(bool) & valid).sum())})
        for column in range(4):
            axes[row, column].set_xticks([]); axes[row, column].set_yticks([])
            if not valid.all():
                shaded = np.zeros((*valid.shape, 4)); shaded[~valid] = [.45, .45, .45, .7]
                axes[row, column].imshow(shaded)
            if row == 0:
                axes[row, column].set_title(['Input', 'Synchronized defect mask', 'Full bank', 'Balanced 25%'][column])
            for spine in axes[row, column].spines.values():
                spine.set_visible(False)
    figure.suptitle(f'Fixed first sorted candle defect: {name}; 8-shot, seed 0\nGray shading marks reflected fill excluded from pixel metrics; colors use clean thresholds')
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / 'fixed_candle_corruptions.png', dpi=180)
    plt.close(figure)
    _write(OUT / 'fixed_case_provenance.json', {
        'category': category, 'label': label, 'name': name, 'shot': 8, 'seed': seed,
        'selection_rule': 'First sorted defective candle filename; the rule was fixed before inspecting this image\'s corrupted predictions, after the overall study had begun; never replaced for informativeness',
        'display': 'Official native rendering, no score normalization; fixed 0 to 1.5 times clean threshold per method across all conditions',
        'geometry': 'Rotation includes fit-to-canvas scale; mask nearest-neighbor; reflected RGB padding invalid for pixel metrics',
        'plot_code_sha256': _sha(__file__), 'records': records,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixed-case-only', action='store_true')
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    if not args.summary_only:
        fixed_case_plot()
    if not args.fixed_case_only:
        summary_plots()
