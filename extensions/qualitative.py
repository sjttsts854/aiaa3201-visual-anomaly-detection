"""Post-hoc defect-geometry diagnosis and cross-category visual evidence.

All selections and geometry stratifications are for analysis only. They never
choose references, parameters, checkpoints, or decision thresholds.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from protocol import CATEGORIES, DATA, SHOTS, SEEDS, load_manifest, write_json

OUT = ROOT / 'outputs/extensions_20261125/qualitative'
METHODS = ('template', 'anomalydino', 'random_memory', 'coverage_memory', 'balanced_memory')


def defect_geometry(mask: np.ndarray) -> dict:
    binary = np.asarray(mask) > 0
    if binary.ndim != 2:
        raise ValueError('Expected a 2D defect mask')
    h, w = binary.shape
    ys, xs = np.nonzero(binary)
    area = len(xs) / (h * w)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    border_distance = None if not len(xs) else float(min(xs.min(), ys.min(), w - 1 - xs.max(), h - 1 - ys.max()) / min(h, w))
    size = 'normal' if not len(xs) else ('tiny_le_0.5pct' if area <= .005 else 'small_0.5_to_2pct' if area <= .02 else 'large_gt_2pct')
    return {
        'defect_fraction': float(area), 'size_group': size, 'components_8_connected': int(count - 1),
        'largest_component_fraction': 0. if count == 1 else float(stats[1:, cv2.CC_STAT_AREA].max() / (h * w)),
        'min_image_border_distance_fraction': border_distance,
        'near_image_border_5pct': None if border_distance is None else bool(border_distance <= .05),
    }


def _native_map(raw: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    # Same interpolation and smoothing as the official saved-map evaluator.
    sys.path.insert(0, str(ROOT / 'third_party/AnomalyDINO'))
    from src.utils import dists2map
    return dists2map(raw, shape)


def _zoom_region(mask):
    """Crop around the largest annotated component, never a prediction peak."""
    count, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if count <= 1:
        return None
    x, y, width, height, _ = stats[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])]
    h, w = mask.shape
    side = max(int(max(width, height) * 2.2), int(min(h, w) * .12))
    side = min(side, min(h, w))
    if side > .45 * min(h, w):
        return None
    x0 = int(np.clip(x + width / 2 - side / 2, 0, w - side))
    y0 = int(np.clip(y + height / 2 - side / 2, 0, h - side))
    return x0, y0, x0 + side, y0 + side


def _add_zoom(ax, image, mask, prediction=None, threshold=None):
    import matplotlib.patches as patches
    box = _zoom_region(mask)
    if box is None:
        return
    x0, y0, x1, y1 = box
    ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color='cyan', linewidth=.65))
    corner_x = .59 if (x0 + x1) / 2 < image.shape[1] / 2 else .02
    inset = ax.inset_axes([corner_x, .58, .39, .39])
    inset.imshow(image[y0:y1, x0:x1])
    if prediction is None:
        selected = mask[y0:y1, x0:x1] > 0
        inset.imshow(np.ma.masked_where(~selected, selected), cmap='Reds', alpha=.85, vmin=0, vmax=1)
    else:
        inset.imshow(prediction[y0:y1, x0:x1], cmap='magma', alpha=.65, vmin=0, vmax=1.5 * threshold)
    inset.set_xticks([]); inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_edgecolor('cyan'); spine.set_linewidth(.8)


def render_comparison(image, mask, predictions: dict, target: Path, title='', dpi=160):
    """Render input/mask and arbitrary method maps with fixed threshold scales.

    predictions = {name: {'map': native_array, 'score': float, 'threshold': float}}
    The mask is visible only as ground truth; it does not set heatmap scales.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    image = np.asarray(image)
    mask = np.asarray(mask) > 0
    fig, axes = plt.subplots(1, 2 + len(predictions), figsize=(3 * (2 + len(predictions)), 3.5))
    axes[0].imshow(image); axes[0].set_title('Input')
    axes[1].imshow(image); axes[1].imshow(np.ma.masked_where(~mask, mask), cmap='Reds', alpha=.8, vmin=0, vmax=1)
    axes[1].set_title('Ground-truth defect')
    for ax, (name, result) in zip(axes[2:], predictions.items()):
        ax.imshow(image)
        ax.imshow(result['map'], cmap='magma', alpha=.65, vmin=0, vmax=max(1.5 * result['threshold'], 1e-6))
        decision = 'NG' if result['score'] > result['threshold'] else 'OK'
        ax.set_title(f'{name}: {decision}\ns={result["score"]:.3f}, t={result["threshold"]:.3f}')
    for ax in axes: ax.axis('off')
    fig.suptitle(title); fig.tight_layout()
    target = Path(target); target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=dpi, bbox_inches='tight'); plt.close(fig)
    return target


def analyze_legacy_failures(output: Path = OUT) -> dict:
    manifest = load_manifest()
    geometries = {}
    for category in CATEGORIES:
        for name in manifest['categories'][category]['test']['bad']:
            with Image.open(DATA / category / 'ground_truth/bad' / (Path(name).stem + '.png')) as im:
                geometries[f'{category}/bad/{name}'] = defect_geometry(np.asarray(im))
    rows = []
    for method in METHODS:
        for category in CATEGORIES:
            for shot in SHOTS:
                for seed in SEEDS:
                    folder = ROOT / f'outputs/{method}/{category}/shot_{shot}/seed_{seed}'
                    scores = json.loads((folder / 'predictions.json').read_text())
                    threshold = json.loads((folder / 'metrics.json').read_text())['demo_threshold']
                    groups = defaultdict(lambda: {'n': 0, 'false_negatives': 0})
                    for name in manifest['categories'][category]['test']['bad']:
                        geometry = geometries[f'{category}/bad/{name}']
                        error = scores[f'bad/{name}']['score'] <= threshold
                        labels = [geometry['size_group'], 'near_border' if geometry['near_image_border_5pct'] else 'interior']
                        for group in labels:
                            groups[group]['n'] += 1
                            groups[group]['false_negatives'] += int(error)
                    for group, values in groups.items():
                        rows.append({'method': method, 'category': category, 'shot': shot, 'seed': seed,
                                     'group': group, **values, 'fnr': values['false_negatives'] / values['n']})
    aggregated = []
    for method in METHODS:
        for shot in SHOTS:
            for group in sorted({r['group'] for r in rows}):
                selected = [r for r in rows if r['method'] == method and r['shot'] == shot and r['group'] == group]
                if not selected: continue
                seed_values = []
                for seed in SEEDS:
                    subset = [r['fnr'] for r in selected if r['seed'] == seed]
                    seed_values.append(float(np.mean(subset)))
                aggregated.append({'method': method, 'shot': shot, 'group': group,
                                   'category_macro_fnr_mean': float(np.mean(seed_values)),
                                   'category_macro_fnr_std_ddof0': float(np.std(seed_values)),
                                   'seed_macro_fnr': seed_values,
                                   'categories_with_group': len({r['category'] for r in selected}),
                                   'unique_defective_images': sum(r['n'] for r in selected if r['seed'] == 0)})
    result = {
        'status': 'complete', 'scope': 'post-hoc analysis of the original 360 configurations',
        'size_groups': {'tiny': 'area <= 0.5%', 'small': '0.5% < area <= 2%', 'large': 'area > 2%'},
        'border_group': 'any defect pixel within 5% of the shorter image edge; image border is not product boundary',
        'selection_disclosure': 'test masks and labels used only for post-hoc diagnosis, not fitting or model selection',
        'aggregation': 'within-category FNR per group, equal-category mean over available groups, then mean/std over seeds',
        'causal_limitations': 'Size and border groups are observational and confounded with category/defect type; no causal mechanism is established.',
        'geometry': geometries, 'per_configuration': rows, 'summary': aggregated,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'defect_geometry_analysis.json', result)
    return result


def legacy_cross_category_figure(output: Path = OUT) -> list[dict]:
    """One lowest-scoring defect per category, plus separate normal false alarms."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    manifest = load_manifest()
    methods = ('anomalydino', 'balanced_memory')
    selections = []
    for category in CATEGORIES:
        folder = ROOT / f'outputs/anomalydino/{category}/shot_1/seed_0'
        scores = json.loads((folder / 'predictions.json').read_text())
        threshold = json.loads((folder / 'metrics.json').read_text())['demo_threshold']
        for label, pick in [('bad', min), ('good', max)]:
            name = pick(manifest['categories'][category]['test'][label], key=lambda n: scores[f'{label}/{n}']['score'])
            score = scores[f'{label}/{name}']['score']
            actual_error = (label == 'bad' and score <= threshold) or (label == 'good' and score > threshold)
            selections.append({'category': category, 'label': label, 'name': name,
                               'selection': 'lowest-scoring defect' if label == 'bad' else 'highest-scoring normal',
                               'is_actual_error': bool(actual_error), 'score': score, 'threshold': threshold})
    output.mkdir(parents=True, exist_ok=True)
    for label in ['bad', 'good']:
        chosen = [s for s in selections if s['label'] == label]
        fig, axes = plt.subplots(len(chosen), 4, figsize=(10, len(chosen) * 2.15))
        for row, item in enumerate(chosen):
            category, name = item['category'], item['name']
            with Image.open(DATA / category / 'test' / label / name) as im:
                image = np.asarray(im.convert('RGB'))
            mask = np.zeros(image.shape[:2], np.uint8)
            if label == 'bad':
                with Image.open(DATA / category / 'ground_truth/bad' / (Path(name).stem + '.png')) as im:
                    mask = np.asarray(im) > 0
            axes[row, 0].imshow(image)
            axes[row, 0].set_ylabel(f'{category}\n{name}', fontsize=9)
            axes[row, 1].imshow(image)
            axes[row, 1].imshow(np.ma.masked_where(~mask.astype(bool), mask), cmap='Reds', alpha=.85, vmin=0, vmax=1)
            if label == 'bad':
                _add_zoom(axes[row, 1], image, mask)
            for col, method in enumerate(methods, start=2):
                folder = ROOT / f'outputs/{method}/{category}/shot_1/seed_0'
                raw = np.load(folder / f'anomaly_maps/seed=0/{category}/test/{label}/{Path(name).stem}.npy')
                threshold = json.loads((folder / 'metrics.json').read_text())['demo_threshold']
                score = json.loads((folder / 'predictions.json').read_text())[f'{label}/{name}']['score']
                prediction = _native_map(raw, image.shape[:2])
                axes[row, col].imshow(image)
                axes[row, col].imshow(prediction, cmap='magma', alpha=.65, vmin=0, vmax=1.5 * threshold)
                if label == 'bad':
                    _add_zoom(axes[row, col], image, mask, prediction, threshold)
                decision = 'NG' if score > threshold else 'OK'
                axes[row, col].set_xlabel(f'{decision} | s={score:.3f}, t={threshold:.3f}', fontsize=8)
            for col, title in enumerate(['Input', 'Defect mask', 'Full bank', 'Balanced 25%']):
                ax = axes[row, col]
                ax.set_xticks([]); ax.set_yticks([])
                if row == 0: ax.set_title(title)
                for spine in ax.spines.values(): spine.set_visible(False)
        fig.suptitle('Lowest-scoring defects across six categories' if label == 'bad' else 'Highest-scoring normal images across six categories', fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, .975))
        fig.savefig(output / ('cross_category_defects.png' if label == 'bad' else 'cross_category_normals.png'), dpi=170)
        plt.close(fig)
    write_json(output / 'cross_category_selections.json', {
        'protocol': '1-shot, seed 0; selection based on full-bank score; no claim of random representativeness',
        'color_scale': '0 to 1.5 times independently calibrated threshold per category/method, shared across its examples',
        'zoom_insets': 'largest ground-truth defect component; cyan boxes identify crops; same native predictions and color scales',
        'selections': selections})
    return selections


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--geometry-only', action='store_true')
    args = parser.parse_args()
    result = analyze_legacy_failures()
    print(json.dumps({'geometry_images': len(result['geometry']), 'stratified_rows': len(result['per_configuration'])}))
    if not args.geometry_only:
        selections = legacy_cross_category_figure()
        print(json.dumps({'visual_cases': len(selections), 'actual_full_bank_errors': sum(s['is_actual_error'] for s in selections)}))
