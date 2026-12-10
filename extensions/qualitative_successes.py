"""Supplementary correctly classified examples, selected only for post-hoc display.

For each category/label at 8-shot seed 0, select the median-score example among
the full bank's correctly classified test images. This is a success-conditioned
gallery, not a random sample and not evidence of an overall accuracy estimate.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from extensions.qualitative import DATA, OUT, CATEGORIES, _native_map, render_comparison
from protocol import load_manifest, write_json


def main():
    manifest = load_manifest()
    output = OUT / 'success_examples_8shot'
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for category in CATEGORIES:
        full = ROOT / f'outputs/anomalydino/{category}/shot_8/seed_0'
        scores = json.loads((full / 'predictions.json').read_text())
        threshold = json.loads((full / 'metrics.json').read_text())['demo_threshold']
        for label in ('bad', 'good'):
            candidates = sorted(
                [name for name in manifest['categories'][category]['test'][label]
                 if (scores[f'{label}/{name}']['score'] > threshold) == (label == 'bad')],
                key=lambda name: (scores[f'{label}/{name}']['score'], name))
            if not candidates:
                records.append({'category': category, 'label': label, 'status': 'no correctly classified candidate'})
                continue
            name = candidates[(len(candidates) - 1) // 2]
            with Image.open(DATA / category / 'test' / label / name) as source:
                rgb = np.asarray(source.convert('RGB'))
            mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
            if label == 'bad':
                with Image.open(DATA / category / 'ground_truth/bad' / (Path(name).stem + '.png')) as source:
                    mask = np.asarray(source) > 0
            predictions = {}
            for method, title in [('anomalydino', 'Full bank'), ('balanced_memory', 'Balanced 25%')]:
                folder = ROOT / f'outputs/{method}/{category}/shot_8/seed_0'
                raw = np.load(folder / f'anomaly_maps/seed=0/{category}/test/{label}/{Path(name).stem}.npy', allow_pickle=False)
                predictions[title] = {
                    'map': _native_map(raw, rgb.shape[:2]),
                    'score': json.loads((folder / 'predictions.json').read_text())[f'{label}/{name}']['score'],
                    'threshold': json.loads((folder / 'metrics.json').read_text())['demo_threshold'],
                }
            target = output / f'{category}_{label}.png'
            render_comparison(rgb, mask, predictions, target,
                              title=f'{category} / {label}/{name} | 8-shot, seed 0 | median-score full-bank success')
            records.append({'category': category, 'label': label, 'name': name,
                            'candidate_count': len(candidates), 'selected_index_zero_based': (len(candidates) - 1) // 2,
                            'full_bank_correct': True, 'figure': str(target.relative_to(ROOT)),
                            'methods': {title: {k: value for k, value in result.items() if k != 'map'}
                                        for title, result in predictions.items()}})
    write_json(output / 'selections.json', {
        'scope': 'post-hoc display only; no fitting, reference selection, threshold fitting or model selection',
        'selection': 'lower median by score, then filename, among correctly classified full-bank test images; each category/label independently',
        'shot': 8, 'seed': 0,
        'limitations': 'Success-conditioned, not randomly representative. Paired balanced predictions may be incorrect. Compare with the separate failure gallery.',
        'maps': 'official native interpolation and sigma-4 smoothing; no per-image normalization; display range 0 to 1.5 times clean-calibrated threshold',
        'records': records,
    })
    lines = ['# Cross-category success examples', '',
             '8-shot, seed 0. Each example is the lower median by score among the full bank\'s correctly classified images in that category and label. This success-conditioned gallery is not a random sample or an accuracy estimate. The paired balanced-bank decision is shown independently.', '',
             'Heatmaps use native interpolation and smoothing, with a fixed display range derived from each method\'s clean calibration threshold. No per-image score normalization is applied.', '',
             'See [selection records](selections.json) for filenames, candidate counts, scores, and thresholds. Compare with the separate failure figures in the parent directory.', '']
    for record in records:
        if 'figure' not in record:
            continue
        lines += [f'## {record["category"]}: {record["label"]}', '',
                  f'![{record["category"]} {record["label"]}]({Path(record["figure"]).name})', '']
    (output / 'index.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'gallery_cases': len(records), 'output': str(output)}))


if __name__ == '__main__':
    main()
