"""Export only measured results, with explicit protocol completeness."""
import csv
import json
import numpy as np
from protocol import ROOT, CATEGORIES, SHOTS, SEEDS, write_json

METHODS=('template','anomalydino','random_memory','coverage_memory','balanced_memory')


def main():
    rows = []
    for method in METHODS:
        for category in CATEGORIES:
            for shot in SHOTS:
                for seed in SEEDS:
                    folder = ROOT / f'outputs/{method}/{category}/shot_{shot}/seed_{seed}'
                    if not (folder / 'metrics.json').exists():
                        continue
                    metrics = json.loads((folder / 'metrics.json').read_text())
                    resource = json.loads((folder / 'resources.json').read_text())
                    rows.append({'method': method, 'category': category, 'shot': shot, 'seed': seed,
                                 'image_auroc': metrics['image_auroc'], 'pixel_auroc': metrics['pixel_auroc'],
                                 'inference_seconds': metrics['mean_inference_seconds'],
                                 'peak_gpu_allocated_mb': resource['peak_gpu_allocated_mb'],
                                 'test_count': metrics['test_count']})
    if not rows:
        raise SystemExit('No measured results yet; no summary fabricated.')
    with (ROOT / 'outputs/results.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for method in METHODS:
        for shot in SHOTS:
            selected = [r for r in rows if r['method'] == method and r['shot'] == shot]
            record = {'method': method, 'shot': shot, 'completed_runs': len(selected), 'required_runs': 18,
                      'complete': len(selected) == 18 and all(r['pixel_auroc'] is not None for r in selected)}
            complete_seeds=[seed for seed in SEEDS if len([r for r in selected if r['seed']==seed and r['pixel_auroc'] is not None])==6]
            record['complete_seeds']=complete_seeds
            for metric in ('image_auroc','pixel_auroc'):
                record[metric+'_seed_macro']={str(seed):float(np.mean([r[metric] for r in selected if r['seed']==seed])) for seed in complete_seeds}
            if record['complete']:
                for metric in ('image_auroc', 'pixel_auroc'):
                    seed_means = [np.mean([r[metric] for r in selected if r['seed'] == seed]) for seed in SEEDS]
                    record[metric + '_mean'] = float(np.mean(seed_means))
                    record[metric + '_std_ddof0'] = float(np.std(seed_means))
            summary.append(record)
    write_json(ROOT / 'outputs/summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
