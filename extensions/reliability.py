"""Normal-calibrated selective prediction and post-hoc reliability assessment.

No test labels set a threshold, confidence function or rejection band. Empirical
ROC operating points are separately labeled evaluation-only quantities. Risk
curves assess a fixed confidence ranking; they are not tuned rejection policies.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from protocol import CATEGORIES, SHOTS, SEEDS, load_manifest, write_json
from extensions.extra_metrics import evaluate_images

METHODS = ('template', 'anomalydino', 'random_memory', 'coverage_memory', 'balanced_memory')
FIXED_MARGIN_BANDS = (0., .25, .5, 1.)
FIXED_COVERAGES = (.5, .6, .7, .8, .9, 1.)


def selective_decision(score, calibration_scores, margin_band=.25):
    """Runnable F policy: return OK, NG or UNCERTAIN without test labels.

    The primary band .25 is fixed a priori. Wider bands .5 and 1 are sensitivity
    analyses, not chosen from their test risk. A high confidence margin is a
    heuristic; it is not a calibrated probability or safety guarantee.
    """
    calibration = np.asarray(calibration_scores, dtype=float)
    if len(calibration) != 20 or not np.isfinite(calibration).all():
        raise ValueError('Exactly twenty finite normal calibration scores required')
    if not np.isfinite(score) or margin_band < 0:
        raise ValueError('Invalid score or margin band')
    threshold = float(np.percentile(calibration,95))
    scale = float(np.percentile(calibration,75)-np.percentile(calibration,25))
    scale = max(scale,np.finfo(float).eps*max(1.,abs(threshold)))
    confidence = float(abs(score-threshold)/scale)
    decision = 'UNCERTAIN' if confidence < margin_band else ('NG' if score>threshold else 'OK')
    return {'score':float(score),'threshold':threshold,'decision':decision,
            'binary_decision':'NG' if score>threshold else 'OK',
            'normalized_margin':confidence,'margin_band':margin_band,
            'score_is_probability':False,'confidence_is_probability':False}


def _decision_stats(labels, decisions, accepted):
    accepted = np.asarray(accepted, dtype=bool)
    positive, negative = labels == 1, labels == 0
    fn = int(np.sum(accepted & positive & ~decisions))
    fp = int(np.sum(accepted & negative & decisions))
    n = int(accepted.sum())
    pos = int(np.sum(accepted & positive))
    neg = int(np.sum(accepted & negative))
    return {'accepted_count': n, 'coverage': float(accepted.mean()),
            'risk': None if n == 0 else (fn + fp) / n,
            'false_negatives': fn, 'false_positives': fp,
            'accepted_defect_count': pos, 'accepted_normal_count': neg,
            'selective_fnr': None if pos == 0 else fn / pos,
            'selective_fpr': None if neg == 0 else fp / neg,
            'unconditional_missed_defect_fraction': fn / int(positive.sum()),
            'deferred_defect_fraction': float(np.sum(~accepted & positive) / positive.sum()),
            'deferred_normal_fraction': float(np.sum(~accepted & negative) / negative.sum())}


def analyze_scores(labels, scores, calibration_scores):
    labels = np.asarray(labels, dtype=np.uint8)
    scores = np.asarray(scores, dtype=np.float64)
    calibration = np.asarray(calibration_scores, dtype=np.float64)
    if len(calibration) != 20 or not np.isfinite(calibration).all():
        raise ValueError('Exactly twenty finite normal calibration scores required')
    metrics = evaluate_images(labels, scores)
    threshold = float(np.percentile(calibration, 95))
    scale = float(np.percentile(calibration, 75) - np.percentile(calibration, 25))
    scale = max(scale, np.finfo(float).eps * max(1., abs(threshold)))
    confidence = np.abs(scores - threshold) / scale
    decisions = scores > threshold
    result = {**metrics, 'calibration_count': 20, 'threshold': threshold,
              'threshold_rule': '95th percentile of held-out normal scores',
              'confidence': 'absolute distance to threshold / calibration IQR',
              'confidence_scale': scale,
              'score_is_probability': False,
              'operational': _decision_stats(labels, decisions, np.ones(len(labels), dtype=bool))}
    result['fixed_margin_policies'] = [
        {'normalized_margin_band': band,
         **_decision_stats(labels, decisions, confidence >= band)}
        for band in FIXED_MARGIN_BANDS]
    # Group equal confidence scores: no arbitrary label-order-dependent tie split.
    order = np.argsort(-confidence, kind='stable')
    last = np.r_[np.flatnonzero(np.diff(confidence[order])), len(order)-1]
    wrong = (decisions != labels)
    accepted = last + 1
    errors = np.cumsum(wrong[order], dtype=np.int64)[last]
    coverage = accepted / len(labels)
    risk = errors / accepted
    result['risk_coverage'] = {
        'coverage': coverage.tolist(), 'risk': risk.tolist(),
        'confidence_threshold': confidence[order][last].tolist(),
        'ties': 'accepted as complete equal-confidence groups',
        'area_definition': 'right-step risk integral; all confidence-tie endpoints',
        'aurc': float(np.sum(np.diff(np.r_[0., coverage]) * risk)),
        'scope': 'post-hoc assessment of fixed calibration-derived confidence; no label-tuned rejection'}
    fixed_coverages = []
    for requested in FIXED_COVERAGES:
        eligible = np.flatnonzero(coverage <= requested + 1e-12)
        if len(eligible):
            rank = int(eligible[-1])
            mask = confidence >= confidence[order][last[rank]]
        else:
            mask = np.zeros(len(labels), dtype=bool)
        fixed_coverages.append({'requested_maximum_coverage': requested,
                                **_decision_stats(labels, decisions, mask)})
    result['fixed_coverage_assessment'] = fixed_coverages
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    result['empirical_roc_operating_points'] = []
    result['normal_calibrated_operating_points'] = []
    for target in (.01, .05, .10):
        feasible = np.flatnonzero(fpr <= target + 1e-12)
        best = feasible[np.argmax(tpr[feasible])]
        result['empirical_roc_operating_points'].append({
            'target_fpr': target, 'achieved_fpr': float(fpr[best]),
            'fnr': float(1-tpr[best]),
            'evaluation_only_threshold': float(thresholds[best]) if np.isfinite(thresholds[best]) else None,
            'scope': 'test-label-derived ROC evaluation; not used as a deployed threshold'})
        operational_threshold = float(np.percentile(calibration, 100*(1-target)))
        result['normal_calibrated_operating_points'].append({
            'nominal_calibration_fpr': target, 'threshold': operational_threshold,
            **_decision_stats(labels, scores > operational_threshold,
                              np.ones(len(labels), dtype=bool)),
            'scope': 'normal-calibration-only threshold; nominal rate is not a test-FPR guarantee'})
    return result


def analyze_legacy(output=None):
    output = Path(output) if output else ROOT / 'outputs/extensions_20261125/reliability'
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    protocol = {'status': 'fixed before new analysis', 'methods': list(METHODS),
                'categories': list(CATEGORIES), 'shots': list(SHOTS), 'seeds': list(SEEDS),
                'fixed_margin_bands': list(FIXED_MARGIN_BANDS),
                'fixed_coverage_points': list(FIXED_COVERAGES),
                'confidence': 'absolute score distance from 95th normal-calibration percentile / normal-calibration IQR',
                'threshold_data': 'only existing twenty held-out normal-training scores per fitted model',
                'test_labels': 'only evaluate errors, risk curves, ROC operating points; never choose confidence or parameters',
                'historical_disclosure': 'legacy test accuracy and some failure examples were already inspected before this supplementary analysis',
                'calibration_limit': 'twenty normal samples; no formal target false-positive-rate guarantee',
                'scope': 'all360 existing configurations; original predictions and model parameters unchanged'}
    plan = output / 'protocol.json'
    if plan.exists() and json.loads(plan.read_text()) != protocol:
        raise RuntimeError('Refusing to change existing reliability protocol')
    write_json(plan, protocol)
    rows = []
    for method in METHODS:
        for category in CATEGORIES:
            record = manifest['categories'][category]
            for shot in SHOTS:
                for seed in SEEDS:
                    source = ROOT / f'outputs/{method}/{category}/shot_{shot}/seed_{seed}'
                    predictions = json.loads((source/'predictions.json').read_text())
                    labels, scores = [], []
                    for label in ('good','bad'):
                        for name in record['test'][label]:
                            labels.append(int(label == 'bad'))
                            scores.append(predictions[f'{label}/{name}']['score'])
                    cal = [predictions[f'calibration/{name}']['score'] for name in record['calibration']]
                    result = analyze_scores(labels, scores, cal)
                    original = json.loads((source/'metrics.json').read_text())
                    np.testing.assert_allclose(result['image_auroc'], original['image_auroc'], atol=1e-12)
                    np.testing.assert_allclose(result['threshold'], original['demo_threshold'], atol=1e-12)
                    assert result['operational']['false_positives'] == original['demo_false_positives']
                    assert result['operational']['false_negatives'] == original['demo_false_negatives']
                    identity = {'method': method,'category': category,'shot': shot,'seed': seed}
                    write_json(output/f'{method}/{category}/shot_{shot}/seed_{seed}.json', {**identity, **result})
                    row = {**identity, 'image_ap':result['image_ap'], 'image_auroc':result['image_auroc'],
                           'risk':result['operational']['risk'],
                           'test_fpr':result['operational']['selective_fpr'],
                           'test_fnr':result['operational']['selective_fnr'],
                           'aurc':result['risk_coverage']['aurc'],
                           'empirical_fnr_at_fpr05':result['empirical_roc_operating_points'][1]['fnr']}
                    for band in result['fixed_margin_policies']:
                        key=str(band['normalized_margin_band']).replace('.','p')
                        for metric in ('coverage','risk','selective_fnr','selective_fpr'):
                            row[f'band_{key}_{metric}'] = band[metric]
                    rows.append(row)
    numeric = [key for key in rows[0] if key not in ('method','category','shot','seed')]
    summary = []
    for method in METHODS:
        for shot in SHOTS:
            item = {'method':method,'shot':shot}
            for metric in numeric:
                values = []
                for seed in SEEDS:
                    subset=[r[metric] for r in rows if r['method']==method and r['shot']==shot and r['seed']==seed]
                    # Do not silently average undefined selective rates.
                    if any(v is None for v in subset): values.append(None)
                    else: values.append(float(np.mean(subset)))
                item[metric] = {'seed_macro_values':values,
                    'mean':None if None in values else float(np.mean(values)),
                    'std':None if None in values else float(np.std(values, ddof=0))}
            summary.append(item)
    write_json(output/'summary.json', {'protocol':protocol,'run_count':len(rows),
               'aggregation':'equal category macro per seed, mean/population SD over seeds',
               'summary':summary,'runs':rows})
    with (output/'runs.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return {'run_count':len(rows),'output':str(output),'summary':summary}


def plot_legacy(output):
    """Visualize fixed policies; chart choices do not alter any policy or model."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output)
    summary=json.loads((output/'summary.json').read_text())
    lookup={(x['method'],x['shot']):x for x in summary['summary']}
    styles={'anomalydino':('Full bank','#315b9a'),
            'balanced_memory':('Balanced 25%','#12826f')}
    fig,axes=plt.subplots(1,2,figsize=(8,3.2),sharey=True)
    grid=np.linspace(.1,1,91)
    for ax,shot in zip(axes,(1,8)):
        for method,(name,color) in styles.items():
            seed_curves=[]
            for seed in SEEDS:
                categories=[]
                for category in CATEGORIES:
                    value=json.loads((output/f'{method}/{category}/shot_{shot}/seed_{seed}.json').read_text())['risk_coverage']
                    x=np.asarray(value['coverage']);y=np.asarray(value['risk'])
                    indices=np.minimum(np.searchsorted(x,grid,side='left'),len(x)-1)
                    categories.append(y[indices])
                seed_curves.append(np.mean(categories,axis=0))
            mean=np.mean(seed_curves,axis=0);std=np.std(seed_curves,axis=0)
            ax.plot(grid,mean,label=name,color=color)
            ax.fill_between(grid,np.maximum(0,mean-std),mean+std,color=color,alpha=.15)
        ax.set(title=f'{shot}-shot',xlabel='Accepted fraction (coverage)',xlim=(.1,1),ylim=(0,.18))
        ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8)
    axes[0].set_ylabel('Error fraction among accepted images')
    fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(output/f'risk_coverage.{suffix}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,3.2))
    for method,(name,color) in styles.items():
        means=[lookup[method,k]['test_fpr']['mean'] for k in SHOTS]
        stds=[lookup[method,k]['test_fpr']['std'] for k in SHOTS]
        axes[0].errorbar(SHOTS,means,yerr=stds,label=name,color=color,marker='o',capsize=3)
        means=[lookup[method,k]['empirical_fnr_at_fpr05']['mean'] for k in SHOTS]
        stds=[lookup[method,k]['empirical_fnr_at_fpr05']['std'] for k in SHOTS]
        axes[1].errorbar(SHOTS,means,yerr=stds,label=name,color=color,marker='o',capsize=3)
    axes[0].axhline(.05,color='gray',ls='--',lw=1,label='Nominal calibration target')
    axes[0].set(title='Calibration-only threshold',ylabel='Observed test false-positive rate')
    axes[1].set(title='Evaluation-only ROC operating point',ylabel='FNR at test FPR <= 5%')
    for ax in axes:
        ax.title.set_fontsize(10)
        ax.set_xlabel('Normal references');ax.set_xticks(SHOTS);ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=7)
    fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(output/f'operating_points.{suffix}',dpi=180)
    plt.close(fig)
    full=lookup['anomalydino',8];balanced=lookup['balanced_memory',8]
    text='# Supplementary selective prediction and reliability\n\n'
    text+='All 360 legacy configurations were evaluated without changing predictions or thresholds. Image AP is exact. Results below are equal-category means, then averaged across three seeds.\n\n'
    text+='The confidence heuristic is absolute score distance from the 95th normal-calibration percentile divided by the calibration IQR. The primary UNCERTAIN band is 0.25. Bands 0.5 and 1.0 are predeclared sensitivity analyses. Labels assess policies only.\n\n'
    text+='| 8-shot metric | Full bank | Balanced 25% |\n|---|---:|---:|\n'
    for key,label in [('image_ap','Image AP'),('test_fpr','Operational test FPR'),('test_fnr','Operational test FNR'),('risk','Binary error risk'),('band_0p25_coverage','Primary band 0.25 coverage'),('band_0p25_risk','Primary band 0.25 accepted risk'),('band_1p0_coverage','Sensitivity band 1 coverage'),('band_1p0_risk','Sensitivity band 1 accepted risk'),('empirical_fnr_at_fpr05','Evaluation-only FNR at FPR <= 5%')]:
        text+=f'| {label} | {100*full[key]["mean"]:.2f}% | {100*balanced[key]["mean"]:.2f}% |\n'
    text+='\nThe nominal 5% calibration FPR does not imply 5% test FPR: only 20 normal calibration images are available. ROC-derived thresholds use test labels and are evaluation-only; they are not used by the demo. Rejection reduces accepted coverage and sends uncertain images for review; it does not repair confident missed defects. Template confidence is often unhelpful, and its negative results remain in the complete summary.\n\n'
    text+='Risk–coverage shading shows population SD of three seed-level category-macro curves. Plot curves are evaluated on a common coverage grid; AURC is computed from all confidence-tie endpoints.\n'
    (output/'findings.md').write_text(text,encoding='utf-8')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=analyze_legacy(args.output)
    plot_legacy(result['output'])
    print(json.dumps({k:v for k,v in result.items() if k!='summary'},indent=2))
