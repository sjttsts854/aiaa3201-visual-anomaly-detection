"""Supplementary, preset normal-score rank calibration; teacher rule stays primary.

Adapted sign convention of Bates et al., Testing for Outliers with Conformal
p-values, Ann. Statist. 51(1), 2023, eq.(3), https://arxiv.org/abs/2104.08279.
Here larger scores indicate anomalies. This implements the marginal rank
p-value, not that paper's stronger calibration-conditional methods.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from protocol import ROOT, CATEGORIES, SHOTS, SEEDS, load_manifest, write_json
from extensions.reliability import METHODS

ALPHAS = (.01, .05, .10)


def rank_pvalues(scores, calibration_scores):
    """Tie-conservative upper-tail ranks using normals only; not probabilities."""
    calibration = np.asarray(calibration_scores, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if calibration.ndim != 1 or len(calibration) != 20 or not np.isfinite(calibration).all():
        raise ValueError('Exactly twenty finite normal calibration scores required')
    if not np.isfinite(scores).all():
        raise ValueError('Scores must be finite')
    # >= preserves conservative ties. Searchsorted avoids a query x cal matrix.
    ge = len(calibration) - np.searchsorted(np.sort(calibration), scores, side='left')
    return (1 + ge) / (len(calibration) + 1)


def _stats(labels, predictions):
    positive = labels == 1
    negative = labels == 0
    fn = int(np.sum(positive & ~predictions))
    fp = int(np.sum(negative & predictions))
    return {'false_positives': fp, 'false_negatives': fn,
            'test_fpr': fp / int(negative.sum()), 'test_fnr': fn / int(positive.sum()),
            'error_fraction': (fp + fn) / len(labels)}


def compare_rules(labels, scores, calibration_scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if labels.shape != scores.shape or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError('Both binary test classes are required')
    pvalues = rank_pvalues(scores, calibration_scores)
    threshold = float(np.percentile(calibration_scores, 95))
    result = {'teacher_rule': {'threshold': threshold, **_stats(labels, scores > threshold)},
              'rank_calibration': [], 'calibration_count': 20, 'smallest_pvalue': 1 / 21,
              'pvalue_is_anomaly_probability': False}
    for alpha in ALPHAS:
        # Integer support bound; this is a marginal rate only under assumptions.
        support = np.arange(1, 22) / 21
        count = int(np.sum(support <= alpha))
        rank_threshold = None if count == 0 else float(np.sort(calibration_scores)[20 - count])
        result['rank_calibration'].append({'alpha': alpha, 'threshold': rank_threshold,
            'threshold_rule': 'always OK' if rank_threshold is None else 'NG iff score strictly exceeds threshold',
            'marginal_false_alarm_bound_if_exchangeable': count / 21,
            **_stats(labels, pvalues <= alpha)})
    return result


def analyze_legacy(output=None):
    output = Path(output) if output else ROOT / 'outputs/extensions_20261125/reliability/conformal'
    if any(output.resolve().is_relative_to((ROOT / 'outputs' / m).resolve()) for m in METHODS):
        raise ValueError('Refusing to write protected original outputs')
    output.mkdir(parents=True, exist_ok=True)
    protocol = {'scope': 'all360 legacy configurations; original scores and mandatory teacher threshold retained',
        'methods': list(METHODS), 'categories': list(CATEGORIES), 'shots': list(SHOTS), 'seeds': list(SEEDS),
        'primary_alpha': .05, 'fixed_sensitivity_alphas': list(ALPHAS),
        'pvalue': '(1 + count(calibration_score >= test_score)) / 21',
        'decision': 'NG iff pvalue <= alpha; no test labels used for decisions',
        'historical_disclosure': 'Legacy test results and the primary reliability analysis were inspected before this supplement was proposed. Alpha choices are fixed before running this supplement.',
        'assumptions_and_limitations': 'Marginal finite-sample claims require exchangeable calibration and normal test scores, with the scoring function independent of calibration. Sorted first20 calibration selection and train/test distribution shift make these assumptions unverified here. No empirical 5% FPR guarantee is claimed. Marginal validity is not validity conditional on this particular calibration set.',
        'source': 'Bates et al., Testing for Outliers with Conformal p-values, Ann. Statist. 51(1):149-178, 2023, Eq.(3), https://arxiv.org/abs/2104.08279',
        'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    plan = output / 'protocol.json'
    if plan.exists() and json.loads(plan.read_text()) != protocol:
        raise RuntimeError('Existing conformal protocol differs; inspect rather than silently replace')
    write_json(plan, protocol)
    manifest = load_manifest()
    rows = []
    for method in METHODS:
        for category in CATEGORIES:
            record = manifest['categories'][category]
            for shot in SHOTS:
                for seed in SEEDS:
                    source = ROOT / f'outputs/{method}/{category}/shot_{shot}/seed_{seed}/predictions.json'
                    saved = json.loads(source.read_text())
                    labels = [int(label == 'bad') for label in ('good', 'bad') for name in record['test'][label]]
                    scores = [saved[f'{label}/{name}']['score'] for label in ('good', 'bad') for name in record['test'][label]]
                    cal = [saved[f'calibration/{name}']['score'] for name in record['calibration']]
                    result = compare_rules(labels, scores, cal)
                    identity = {'method': method, 'category': category, 'shot': shot, 'seed': seed}
                    write_json(output / f'{method}/{category}/shot_{shot}/seed_{seed}.json', {
                        **identity, **result, 'source_predictions_sha256': hashlib.sha256(source.read_bytes()).hexdigest()})
                    row = {**identity}
                    for name in ('test_fpr', 'test_fnr', 'error_fraction'):
                        row['teacher_' + name] = result['teacher_rule'][name]
                        for rule in result['rank_calibration']:
                            row[f'alpha{int(round(rule["alpha"] * 100)):02d}_{name}'] = rule[name]
                    rows.append(row)
    summary = []
    for method in METHODS:
        for shot in SHOTS:
            item = {'method': method, 'shot': shot}
            for metric in [k for k in rows[0] if k not in ('method', 'category', 'shot', 'seed')]:
                values = [float(np.mean([r[metric] for r in rows if r['method'] == method and r['shot'] == shot and r['seed'] == seed])) for seed in SEEDS]
                item[metric] = {'seed_macro_values': values, 'mean': float(np.mean(values)), 'std': float(np.std(values, ddof=0))}
            summary.append(item)
    write_json(output / 'summary.json', {'protocol': protocol, 'run_count': len(rows), 'runs': rows,
        'aggregation': 'equal category macro per seed; mean and population SD across three seeds', 'summary': summary})
    with (output / 'runs.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    text = '# Preset rank-calibration sensitivity analysis\n\n'
    text += 'The mandatory teacher 95th-percentile threshold remains primary. This supplement uses p=(1+number of calibration scores at least as large as the query)/21. At alpha=0.05 the decision is NG only when the query score exceeds the maximum of the 20 calibration scores. At alpha=0.01 no query can be NG: the smallest attainable p-value is 1/21. These are p-values, not anomaly probabilities.\n\n'
    text += '| 8-shot method | Teacher FPR | Rank FPR, alpha .05 | Teacher FNR | Rank FNR, alpha .05 |\n|---|---:|---:|---:|---:|\n'
    for item in summary:
        if item['shot'] == 8:
            text += '| ' + item['method'] + ' | ' + ' | '.join(f'{100 * item[k]["mean"]:.2f}%' for k in ('teacher_test_fpr', 'alpha05_test_fpr', 'teacher_test_fnr', 'alpha05_test_fnr')) + ' |\n'
    text += '\nAll 360 configurations are retained. No test label sets a threshold or selects alpha. The higher alpha .05 threshold can lower false positives while increasing missed defects; it does not improve AUROC. Exchangeability is unverified because calibration uses the first sorted normal-training images; normal train/test shift can also occur. The marginal theorem therefore is not asserted as a guarantee for these data, and even under exchangeability it would not guarantee a particular realized calibration set has FPR below 5%.\n\nReference: Bates et al., Testing for Outliers with Conformal p-values, Ann. Statist. 51(1):149-178 (2023), Eq.(3), https://arxiv.org/abs/2104.08279.\n'
    (output / 'findings.md').write_text(text, encoding='utf-8')
    return {'run_count': len(rows), 'output': str(output)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path)
    print(json.dumps(analyze_legacy(parser.parse_args().output), indent=2))
