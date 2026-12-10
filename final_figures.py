"""Publication figures from complete matched experiments and the timing benchmark."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from protocol import ROOT,SHOTS

METHODS=('anomalydino','random_memory','coverage_memory','balanced_memory')
NAMES=('Full bank','Random 25%','Coverage 25%','Balanced 25%')
COLORS=('#186a9c','#bc9e57','#7566ac','#168477')


def main():
    result=json.loads((ROOT/'outputs/final_analysis.json').read_text())
    if result['run_count']!=360:raise RuntimeError('All 360 matched runs are required')
    out=ROOT/'report/assets';out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
    rows={(r['method'],r['shot']):r for r in result['paired_differences']}
    fig,axes=plt.subplots(1,2,figsize=(8,3.2))
    x=np.arange(len(SHOTS))
    for method,name,color,offset in zip(METHODS[1:],NAMES[1:],COLORS[1:],(-.08,0,.08)):
        for ax,metric in zip(axes,('image_auroc','pixel_auroc')):
            means=[rows[method,k][metric]['mean'] for k in SHOTS]
            error=[rows[method,k][metric]['std'] for k in SHOTS]
            ax.errorbar(x+offset,means,yerr=error,marker='o',ms=4,capsize=3,linewidth=1.4,label=name,color=color)
    for ax,title in zip(axes,('Image detection','Pixel localization')):
        ax.axhline(0,color='#52626c',lw=1,ls='--')
        ax.set_xticks(x,SHOTS);ax.set_xlabel('Normal reference images')
        ax.set_ylabel('AUROC change vs full bank (pp)');ax.set_title(title);ax.grid(axis='y',alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,fontsize=9)
    fig.tight_layout(rect=(0,0,1,.89));fig.savefig(out/'full_paired_differences.pdf',bbox_inches='tight')
    fig.savefig(out/'full_paired_differences.png',dpi=180,bbox_inches='tight');plt.close(fig)
    path=ROOT/'outputs/efficiency_benchmark.json'
    if not path.exists():
        print('Accuracy figure generated; repeated timing is not complete yet.');return
    timing=json.loads(path.read_text())
    if not timing.get('complete'):raise RuntimeError('Timing experiment incomplete')
    lookup={(r['method'],r['shot']):r for r in timing['summary']}
    fig,axes=plt.subplots(1,2,figsize=(8,3.1),sharey=True)
    for ax,shot in zip(axes,(1,8)):
        values=[lookup[m,shot]['mean_ms'] for m in METHODS]
        errors=[lookup[m,shot]['std_ms'] for m in METHODS]
        bars=ax.bar(range(4),values,yerr=errors,capsize=3,color=COLORS,width=.65)
        ax.set_xticks(range(4),('Full','Random','Coverage','Balanced'),fontsize=8)
        ax.set_ylabel('Mean inference latency (ms/image)');ax.set_title(f'{shot}-shot')
        ax.set_ylim(0,max(lookup[m,k]['mean_ms']+lookup[m,k]['std_ms'] for m in METHODS for k in (1,8))*1.22)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        for bar,value in zip(bars,values):ax.annotate(f'{value:.1f}',(bar.get_x()+bar.get_width()/2,value),xytext=(0,5),textcoords='offset points',ha='center',fontsize=9)
    fig.tight_layout();fig.savefig(out/'repeated_timing.pdf',bbox_inches='tight')
    fig.savefig(out/'repeated_timing.png',dpi=180,bbox_inches='tight');plt.close(fig)
    lines=[r'\begin{tabular}{lrr}',r'\toprule Method & 1-shot (ms) & 8-shot (ms) \\',r'\midrule']
    for method,name in zip(METHODS,NAMES):
        cells=[f"{lookup[method,k]['mean_ms']:.2f} $\\pm$ {lookup[method,k]['std_ms']:.2f}" for k in (1,8)]
        lines.append(name.replace('%',r'\%')+' & '+' & '.join(cells)+r' \\')
    lines +=[r'\bottomrule',r'\end{tabular}'];(out/'repeated_timing_table.tex').write_text('\n'.join(lines))
    print('Complete accuracy and repeated-timing figures generated.')


if __name__=='__main__':main()
