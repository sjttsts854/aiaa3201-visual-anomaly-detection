"""Read-only all12-class reliability summary for full and balanced banks."""
from pathlib import Path
import hashlib
import json
import numpy as np
from protocol import ROOT, CATEGORIES, SHOTS, SEEDS, write_json
from extensions.prepare_extended_data import MANIFEST_PATH

BASE = ROOT / 'outputs/extensions_20261125'
OUT = BASE / 'reliability'
METHODS = ('anomalydino', 'balanced_memory')
METRICS = ('image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap', 'aupro_030', 'demo_fpr', 'demo_fnr',
           'binary_risk', 'review_coverage', 'review_risk', 'review_fpr', 'review_fnr',
           'unconditional_missed_defect_fraction', 'deferred_defect_fraction')


def summarize(rows, expected_categories):
    result = {}
    for key in METRICS:
        values = []
        for seed in SEEDS:
            group = [r[key] for r in rows if r['seed'] == seed]
            if len(group) != expected_categories:
                raise AssertionError('Incomplete class-by-seed group')
            values.append(None if None in group else float(np.mean(group)))
        result[key] = {'seed_macro_values': values,
            'mean': None if None in values else float(np.mean(values)),
            'std': None if None in values else float(np.std(values, ddof=0))}
    return result


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    categories = list(manifest['categories'])
    if len(categories) != 12:
        raise AssertionError('Expected all twelve official VisA classes')
    rows = []
    for method in METHODS:
        for category in categories:
            for shot in SHOTS:
                for seed in SEEDS:
                    scope = 'optional_legacy' if category in CATEGORIES else 'runs'
                    path = BASE / f'{scope}/{method}/{category}/shot_{shot}/seed_{seed}/metrics.json'
                    metric = json.loads(path.read_text())
                    if not metric['evaluation_signature']['pixel']:
                        raise AssertionError('Formal native record required')
                    policies = metric['reliability']['fixed_margin_policies']
                    policy = next(p for p in policies if p['normalized_margin_band'] == .25)
                    rows.append({'method': method, 'category': category, 'shot': shot, 'seed': seed,
                        **{k: metric[k] for k in METRICS[:7]},
                        'binary_risk': metric['reliability']['operational']['risk'],
                        'review_coverage': policy['coverage'], 'review_risk': policy['risk'],
                        'review_fpr': policy['selective_fpr'], 'review_fnr': policy['selective_fnr'],
                        'unconditional_missed_defect_fraction': policy['unconditional_missed_defect_fraction'],
                        'deferred_defect_fraction': policy['deferred_defect_fraction'],
                        'source': str(path.relative_to(ROOT)),
                        'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    summary = [{'method': method, 'shot': shot,
        **summarize([r for r in rows if r['method'] == method and r['shot'] == shot], 12)}
        for method in METHODS for shot in SHOTS]
    classes8 = [{'method': method, 'category': category, 'shot': 8,
        **summarize([r for r in rows if r['method'] == method and r['category'] == category and r['shot'] == 8], 1)}
        for method in METHODS for category in categories]
    result = {'run_count': len(rows), 'expected_runs': 288, 'categories': categories,
        'scope': 'Full and balanced banks, all12 categories,1/2/4/8shot,seeds0/1/2',
        'policy': 'Unchanged primary teacher percentile95 binary threshold and predeclared normalized margin0.25 review band; only20 held-out normal calibration scores',
        'aggregation': 'Equal-category macro per seed, then mean/population SD over3seeds; undefined rates are never silently averaged',
        'posthoc_disclosure': 'This descriptive summary and named failure cases were selected after viewing these test results. No model, score, threshold, confidence function or review band was changed.',
        'related_analysis': 'outputs/extensions_20261125/analysis/threshold_transfer/results.json contains the separate8shot calibration-quantile and ROC operating-point diagnostics; this summary adds allfourshot settings and unchanged review-policy metrics.',
        'summary': summary, 'per_category_8shot': classes8, 'runs': rows}
    write_json(OUT / 'twelve_class_summary.json', result)
    lines = ['# Twelve-class operating-point and review-policy assessment', '',
        'All288 full/balanced configurations are complete. These results reuse the prescribed thresholds and the original fixed margin0.25 review policy. The descriptive case selection is post-hoc; no test result chooses a threshold or confidence function.', '',
        '| 8-shot method | Image AUROC | Test FPR | Test FNR | Review coverage | Accepted risk | Accepted-defect FNR |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for item in summary:
        if item['shot'] == 8:
            keys = ('image_auroc', 'demo_fpr', 'demo_fnr', 'review_coverage', 'review_risk', 'review_fnr')
            lines.append('| ' + item['method'] + ' | ' + ' | '.join(f'{100*item[k]["mean"]:.2f}%' for k in keys) + ' |')
    lines += ['', 'Per-category full-bank8-shot results (mean over all three seeds):', '',
        '| Category | Image AUROC | Test FPR | Test FNR | Review coverage | Accepted-defect FNR |',
        '|---|---:|---:|---:|---:|---:|']
    for item in classes8:
        if item['method'] == 'anomalydino':
            keys = ('image_auroc', 'demo_fpr', 'demo_fnr', 'review_coverage', 'review_fnr')
            lines.append('| ' + item['category'] + ' | ' + ' | '.join(f'{100*item[k]["mean"]:.2f}%' for k in keys) + ' |')
    pcb = next(item for item in classes8 if item['method'] == 'anomalydino' and item['category'] == 'pcb4')
    lines += ['', f'PCB4 illustrates good image ranking with a poor operational threshold: image AUROC is {100*pcb["image_auroc"]["mean"]:.2f}%, while the prescribed normal-calibrated threshold misses {100*pcb["demo_fnr"]["mean"]:.2f}% of defects. The fixed review policy retains {100*pcb["review_coverage"]["mean"]:.2f}% of images. Overall accepted risk changes from {100*pcb["binary_risk"]["mean"]:.2f}% to {100*pcb["review_risk"]["mean"]:.2f}%, but accepted-defect FNR is {100*pcb["review_fnr"]["mean"]:.2f}%. Confident missed defects remain; reduced overall accepted risk is not a guarantee of safe defect acceptance.', '',
        'Possible calibration-set mismatch is an explanation to investigate, not a demonstrated causal mechanism. Scores and margin confidence are not calibrated probabilities. Required-six and twelve-class summaries must remain separate: changing the category set changes the measured problem.', '',
        'For the separate8-shot calibration-quantile distributions, empirical ROC operating points, and PCB4 figure, see [threshold-transfer findings](../analysis/threshold_transfer/findings.md) and [its results](../analysis/threshold_transfer/results.json). This summary adds allfourshot settings and fixed-review metrics; it does not constitute additional inference or threshold selection.']
    (OUT / 'twelve_class_findings.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'run_count': len(rows), 'output': str(OUT / 'twelve_class_summary.json')}, indent=2))


if __name__ == '__main__':
    main()
