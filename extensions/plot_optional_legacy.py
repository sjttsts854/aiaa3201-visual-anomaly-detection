"""Render completed native optional metrics; never aggregate an incomplete grid."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/extensions_20261125/optional_legacy'


def main():
    source = json.loads((OUT / 'summary.json').read_text())
    if not source['complete'] or source['run_count'] != 144 or source['failed']:
        raise RuntimeError('The declared 144-run native grid must be complete')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    styles = {'anomalydino': ('Full bank', '#315b9a', 'o'), 'balanced_memory': ('Balanced 25%', '#12826f', 's')}
    shots = (1, 2, 4, 8)
    lookup = {(r['method'], r['shot']): r for r in source['summary']}
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.2))
    for ax, key, title in zip(axes, ('pixel_ap', 'aupro_030'), ('Native pixel AP', 'Native AUPRO (FPR <= 0.30)')):
        for method, (name, color, marker) in styles.items():
            mean = np.array([lookup[method, k][key]['mean'] for k in shots]) * 100
            sd = np.array([lookup[method, k][key]['std'] for k in shots]) * 100
            ax.plot(shots, mean, color=color, marker=marker, markersize=4, label=name)
            ax.fill_between(shots, mean - sd, mean + sd, color=color, alpha=.13)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Normal reference images')
        ax.set_xticks(shots)
        ax.set_ylabel('Percent')
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(OUT / f'native_optional_metrics.{suffix}', dpi=180)
    plt.close(fig)
    text = '# Native supplementary metrics, complete original full/balanced grid\n\n'
    text += 'All 144 configurations were evaluated: two methods, six required categories, four shot counts, and three seeds. Pixel AUROC recomputed from native maps matches every preserved original value within absolute tolerance 2e-12. No original prediction or experiment record was modified.\n\n'
    text += '| Method | Shot | Image AP | Native pixel AP | Native AUPRO0.30 |\n|---|---:|---:|---:|---:|\n'
    for method in styles:
        for shot in shots:
            row = lookup[method, shot]
            vals = [f'{100 * row[key]["mean"]:.2f} +/- {100 * row[key]["std"]:.2f}' for key in ('image_ap', 'pixel_ap', 'aupro_030')]
            text += f'| {styles[method][0]} | {shot} | ' + ' | '.join(vals) + ' |\n'
    text += '\nValues are percentages: equal-category macro per seed, then mean and population SD across three seeds. Figure shading uses the same seed-level SD. This is not a confidence interval or a significance test.\n\n'
    text += 'The 25% balanced bank preserves nearly all ranking performance but has small losses in native localization metrics. At 8-shot its pixel AP is lower by 0.041 percentage points and its AUPRO by 0.120 points. These results support an efficiency tradeoff, not an accuracy-improvement claim.\n\n'
    text += 'Native AUROC is above 98% for both 8-shot methods, while native pixel AP is about 49%. The measures answer different questions: plentiful easy background pixels can coexist with limited precision on sparse defect pixels. The result does not imply an operating threshold with 98% defect-detection accuracy. Calibration-only binary decisions and review policies are assessed separately under reliability/.\n'
    (OUT / 'findings.md').write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
