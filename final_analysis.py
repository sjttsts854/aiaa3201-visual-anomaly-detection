"""Strict matched-seed summary and report tables; never impute missing runs."""
import argparse
import json
from pathlib import Path
import numpy as np
from protocol import ROOT,CATEGORIES,SHOTS,SEEDS,load_manifest,manifest_digest,write_json

METHODS=('template','anomalydino','random_memory','coverage_memory','balanced_memory')
NAMES={'template':'Template','anomalydino':'Full bank','random_memory':r'Random 25\%',
       'coverage_memory':r'Coverage 25\%','balanced_memory':r'Balanced 25\%'}


def stats(values,scale=1):
    values=np.asarray(values,dtype=float)*scale
    return {'values':values.tolist(),'mean':float(values.mean()),'std':float(values.std(ddof=0))}


def tex(value):return f"{value['mean']:.2f} $\\pm$ {value['std']:.2f}"


def collect(methods):
    manifest=load_manifest();runs={};missing=[]
    for method in methods:
        for shot in SHOTS:
            for seed in SEEDS:
                for category in CATEGORIES:
                    key=(method,shot,seed,category)
                    folder=ROOT/f'outputs/{method}/{category}/shot_{shot}/seed_{seed}'
                    if not (folder/'metrics.json').is_file():missing.append(key);continue
                    metric=json.loads((folder/'metrics.json').read_text())
                    if metric.get('pixel_auroc') is None:missing.append(key);continue
                    config=json.loads((folder/'config.json').read_text())
                    record=manifest['categories'][category]
                    if (config['method'],config['shot'],config['seed'],config['category'])!=key:
                        raise RuntimeError(f'Run identity mismatch: {folder}')
                    if config['references']!=record['references'][f'{shot}:{seed}'] or config['category_manifest_sha256']!=manifest_digest(record):
                        raise RuntimeError(f'Protocol mismatch: {folder}')
                    if method not in ('template','anomalydino') and config.get('memory_ratio')!=0.25:
                        raise RuntimeError(f'Unexpected compression budget: {folder}')
                    expected=sum(len(record['test'][label]) for label in ('good','bad'))
                    if metric['test_count']!=expected or not all(np.isfinite(metric[m]) for m in ('image_auroc','pixel_auroc')):
                        raise RuntimeError(f'Incomplete or nonfinite metrics: {folder}')
                    resource=json.loads((folder/'resources.json').read_text())
                    if method=='template':bank=None
                    elif 'retained_bank_mb' in resource:bank=resource['retained_bank_mb']
                    else:
                        control=ROOT/f'outputs/balanced_memory/{category}/shot_{shot}/seed_{seed}/compression.json'
                        compression=json.loads(control.read_text())
                        bank=compression['full_bank_mb' if method=='anomalydino' else 'retained_bank_mb']
                    runs[key]={'metrics':metric,'resources':resource,'bank_mib':bank}
    if missing:raise RuntimeError(f'{len(missing)} incomplete runs; refusing final summary. First missing: {missing[0]}')
    return runs


def analyze(methods):
    runs=collect(methods);result={'scope':'full matched six-category/four-shot/three-seed protocol',
                                'methods':list(methods),'std_ddof':0,'run_count':len(runs),'summary':[],'categories':[],'paired_differences':[]}
    for method in methods:
        for shot in SHOTS:
            subset=[runs[(method,shot,s,c)] for s in SEEDS for c in CATEGORIES]
            row={'method':method,'shot':shot}
            for metric in ('image_auroc','pixel_auroc'):
                means=[np.mean([runs[(method,shot,s,c)]['metrics'][metric] for c in CATEGORIES]) for s in SEEDS]
                row[metric]=stats(means,100)
            row['inference_ms_mean']=float(np.mean([r['metrics']['mean_inference_seconds'] for r in subset])*1000)
            row['bank_build_seconds_mean']=float(np.mean([r['resources']['memory_bank_seconds'] for r in subset]))
            row['peak_cuda_allocated_mib_max']=float(max(r['resources']['peak_gpu_allocated_mb'] for r in subset))
            row['bank_vector_mib_mean']=None if method=='template' else float(np.mean([r['bank_mib'] for r in subset]))
            result['summary'].append(row)
            for category in CATEGORIES:
                row={'method':method,'shot':shot,'category':category}
                for metric in ('image_auroc','pixel_auroc'):
                    row[metric]=stats([runs[(method,shot,s,category)]['metrics'][metric] for s in SEEDS],100)
                result['categories'].append(row)
    if 'anomalydino' in methods:
        for method in methods:
            if method in ('anomalydino','template'):continue
            for shot in SHOTS:
                row={'method':method,'shot':shot,'comparison':'compressed minus full bank; percentage points'}
                for metric in ('image_auroc','pixel_auroc'):
                    differences=[np.mean([runs[(method,shot,s,c)]['metrics'][metric]-runs[('anomalydino',shot,s,c)]['metrics'][metric] for c in CATEGORIES]) for s in SEEDS]
                    row[metric]=stats(differences,100)
                result['paired_differences'].append(row)
    return result


def tables(result):
    out=ROOT/'report/assets';out.mkdir(parents=True,exist_ok=True)
    lookup={(r['method'],r['shot']):r for r in result['summary']}
    lines=[r'\begin{tabular}{lrrrrrrrr}',r'\toprule & \multicolumn{4}{c}{Image AUROC (\%)} & \multicolumn{4}{c}{Pixel AUROC (\%)} \\',
           r'Method & 1-shot & 2-shot & 4-shot & 8-shot & 1-shot & 2-shot & 4-shot & 8-shot \\',r'\midrule']
    for method in METHODS:
        cells=[tex(lookup[method,shot][metric]) for metric in ('image_auroc','pixel_auroc') for shot in SHOTS]
        lines.append(NAMES[method]+' & '+' & '.join(cells)+r' \\')
    lines+=[r'\bottomrule',r'\end{tabular}'];(out/'full_macro_table.tex').write_text('\n'.join(lines))
    lookup_cat={(r['method'],r['shot'],r['category']):r for r in result['categories']}
    for metric in ('image_auroc','pixel_auroc'):
        lines=[r'\begin{tabular}{lrrrr}',r'\toprule Category & 1 & 2 & 4 & 8 \\',r'\midrule']
        for method in METHODS:
            lines.append(r'\multicolumn{5}{l}{\textbf{'+NAMES[method]+r'}} \\')
            for category in CATEGORIES:
                cells=[tex(lookup_cat[method,shot,category][metric]) for shot in SHOTS]
                lines.append(category.replace('_',r'\_')+' & '+' & '.join(cells)+r' \\')
            lines.append(r'\midrule')
        lines[-1]=r'\bottomrule';lines.append(r'\end{tabular}')
        (out/f'full_category_{metric}.tex').write_text('\n'.join(lines))
    lines=[r'\begin{tabular}{llrrrr}',r'\toprule Method & Shot & ms/image & Build (s) & CUDA (MiB) & Bank (MiB) \\',r'\midrule']
    for method in METHODS:
        for shot in SHOTS:
            r=lookup[method,shot];bank='--' if r['bank_vector_mib_mean'] is None else f"{r['bank_vector_mib_mean']:.2f}"
            lines.append(f"{NAMES[method]} & {shot} & {r['inference_ms_mean']:.2f} & {r['bank_build_seconds_mean']:.3f} & {r['peak_cuda_allocated_mib_max']:.2f} & {bank} "+r'\\')
    lines +=[r'\bottomrule',r'\end{tabular}'];(out/'full_resources.tex').write_text('\n'.join(lines))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS));args=parser.parse_args()
    result=analyze(tuple(args.methods))
    full=tuple(args.methods)==METHODS
    name='final_analysis' if full else 'analysis_'+'_'.join(args.methods)
    write_json(ROOT/f'outputs/{name}.json',result)
    if full:tables(result)
    print(f"Verified and summarized {result['run_count']} completed runs: {name}.json")
