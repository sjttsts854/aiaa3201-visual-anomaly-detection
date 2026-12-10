"""Completeness-aware aggregation of immutable core and expanded experiments."""
from pathlib import Path
import argparse, csv, json, sys
from collections import defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from protocol import CATEGORIES,SHOTS,SEEDS,write_json
from extensions.extra_metrics import evaluate_images

BASE=ROOT/'outputs/extensions_20261125'
NAMES={'template':'RGB template','anomalydino':'Full DINO','balanced_memory':'Balanced 25%',
 'random_memory':'Random 25%','coverage_memory':'Coverage 25%',
 'dino_multilayer':'Two layers','dino_foreground':'Foreground bank',
 'dino_multilayer_balanced25':'Two layers + 25%',
 'balanced_r10':'Balanced 10%','balanced_r50':'Balanced 50%',
 'balanced_fg25':'FG target 25%','balanced_fg50':'FG target 50%',
 'balanced_fg100':'FG target 100%','coverage_global25':'Global coverage',
 'template_ssim':'SSIM','template_ecc_rgb':'ECC + RGB','template_ecc_ssim':'ECC + SSIM',
 'normal_cae':'CAE (128 normals)','cutpaste_head':'Synthetic logit head'}
METRICS=('image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_030','demo_fpr','demo_fnr')

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def collect():
    manifest=read(BASE/'manifest.json'); found={}
    roots=[('core',ROOT/'outputs'),('expanded',BASE/'runs')]
    for scope,root in roots:
        for path in sorted(root.glob('*/*/shot_*/seed_*/config.json')):
            config=read(path);directory=path.parent
            method,category,shot,seed=config['method'],config['category'],config['shot'],config['seed']
            if category not in manifest['categories'] or not (directory/'predictions.json').is_file():continue
            predictions=read(directory/'predictions.json');record=manifest['categories'][category]
            labels=[];scores=[]
            expected={f'{l}/{n}' for l,ns in record['test'].items() for n in ns}|{f'calibration/{n}' for n in record['calibration']}
            if set(predictions)!=expected:continue
            for label in ('good','bad'):
                for name in record['test'][label]:
                    labels.append(int(label=='bad'));scores.append(predictions[f'{label}/{name}']['score'])
            computed=evaluate_images(labels,scores)
            metric=read(directory/'metrics.json') if (directory/'metrics.json').exists() else {}
            extra=BASE/'optional_legacy'/method/category/f'shot_{shot}'/f'seed_{seed}'/'metrics.json'
            if scope=='core' and extra.exists():metric.update(read(extra))
            for key in ('image_auroc','image_ap'):
                if key in metric and not np.isclose(metric[key],computed[key],rtol=0,atol=1e-12):raise ValueError(f'Image metric mismatch {directory}')
                metric[key]=computed[key]
            calibration=[predictions[f'calibration/{n}']['score'] for n in record['calibration']]
            threshold=float(np.percentile(calibration,95));labels=np.array(labels);scores=np.array(scores)
            metric['demo_fpr']=float(np.mean(scores[labels==0]>threshold))
            metric['demo_fnr']=float(np.mean(scores[labels==1]<=threshold))
            bank=read(directory/'bank.json') if (directory/'bank.json').exists() else {}
            resources=read(directory/'resources.json') if (directory/'resources.json').exists() else {}
            payload=bank.get('retained_bank_mib',bank.get('retained_bank_mb',resources.get('retained_bank_mb')))
            row={'scope':scope,'method':method,'category':category,'shot':shot,'seed':seed,
                 'directory':str(directory),'test_count':len(labels),'native_pixel_complete':metric.get('pixel_auroc') is not None,
                 'native_optional_complete':metric.get('pixel_ap') is not None and metric.get('aupro_030') is not None,
                 'bank_mib':payload,'demo_threshold':threshold}
            for key in METRICS:row[key]=metric.get(key)
            key=(method,category,shot,seed)
            if key in found:raise ValueError(f'Duplicate scientific configuration {key}')
            found[key]=row
    return manifest,list(found.values())

def summarize(rows,categories,label):
    groups=defaultdict(list)
    for row in rows:
        if row['category'] in categories:groups[(row['method'],row['shot'])].append(row)
    summaries=[]
    for (method,shot),group in sorted(groups.items()):
        lookup={(r['category'],r['seed']):r for r in group}
        expected={(c,s) for c in categories for s in SEEDS}
        result={'scope':label,'method':method,'shot':shot,'expected_runs':len(expected),
                'available_runs':len(group),'image_grid_complete':set(lookup)==expected}
        for metric in (*METRICS,'bank_mib'):
            complete=result['image_grid_complete'] and all(lookup[k].get(metric) is not None for k in expected)
            if complete:
                values=[float(np.mean([lookup[c,s][metric] for c in categories])) for s in SEEDS]
                result[metric]={'seed_macro_values':values,'mean':float(np.mean(values)),'std':float(np.std(values,ddof=0))}
            else:result[metric]=None
        summaries.append(result)
    return summaries

def fmt(row,key):
    v=row.get(key)
    return '--' if v is None else f"{100*v['mean']:.2f} $\\pm$ {100*v['std']:.2f}"

def create_tables(summary):
    out=BASE/'analysis';out.mkdir(parents=True,exist_ok=True)
    core={ (r['method'],r['shot']):r for r in summary if r['scope']=='required6'}
    methods=['template','template_ssim','template_ecc_rgb','template_ecc_ssim','anomalydino','balanced_memory',
             'dino_multilayer','dino_foreground','dino_multilayer_balanced25','cutpaste_head','normal_cae']
    lines=[r'\begin{tabular}{lrrrrr}',r'\toprule Method & I-AUC 1 & I-AUC 8 & P-AUC 8 & P-AP 8 & PRO 8 \\',r'\midrule']
    for method in methods:
        shot=0 if method=='normal_cae' else 8
        a=core.get((method,1),{});b=core.get((method,shot),{})
        if not a and not b:continue
        cells=[fmt(a,'image_auroc'),fmt(b,'image_auroc'),fmt(b,'pixel_auroc'),fmt(b,'pixel_ap'),fmt(b,'aupro_030')]
        lines.append(NAMES.get(method,method).replace('%',r'\%')+' & '+' & '.join(cells)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (out/'expanded_table.tex').write_text('\n'.join(lines),encoding='utf-8')
    lines=[r'\begin{tabular}{lrrrr}',r'\toprule Bank & I-AUC & P-AP & PRO & MiB \\',r'\midrule']
    for method in ('balanced_r10','balanced_memory','balanced_r50','anomalydino'):
        r=core.get((method,8),{});bank=r.get('bank_mib')
        cells=[fmt(r,k) for k in ('image_auroc','pixel_ap','aupro_030')]+['--' if bank is None else f"{bank['mean']:.2f}"]
        lines.append(NAMES[method].replace('%',r'\%')+' & '+' & '.join(cells)+r' \\')
    lines +=[r'\bottomrule',r'\end{tabular}'];(out/'budget_table.tex').write_text('\n'.join(lines),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--require-complete',action='store_true');args=parser.parse_args()
    manifest,rows=collect();summaries=summarize(rows,CATEGORIES,'required6')
    twelve=[r for r in rows if r['method'] in ('anomalydino','balanced_memory')]
    summaries+=summarize(twelve,tuple(manifest['categories']),'all12')
    result={'aggregation':'equal categories within each seed, then mean/populationSD over seeds0/1/2',
            'scope_note':'expanded1/8shot vs unchanged full core1/2/4/8; CAEshot0 extra128normal data',
            'observed_runs':len(rows),'native_pixel_complete':sum(r['native_pixel_complete'] for r in rows),
            'native_optional_complete':sum(r['native_optional_complete'] for r in rows),'summary':summaries,'runs':rows}
    write_json(BASE/'analysis/expanded_analysis.json',result)
    with (BASE/'analysis/expanded_runs.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    create_tables(summaries)
    print(json.dumps({k:v for k,v in result.items() if k not in ('summary','runs')}))
    if args.require_complete:
        lookup={(r['scope'],r['method'],r['shot']):r for r in summaries}
        expected=[]
        for method in ('dino_multilayer','dino_foreground','dino_multilayer_balanced25',
                       'template_ssim','template_ecc_rgb','template_ecc_ssim','cutpaste_head'):
            expected += [('required6',method,k) for k in (1,8)]
        expected += [('required6','normal_cae',0),('required6','coverage_global25',1)]
        expected += [('required6',m,8) for m in ('balanced_r10','balanced_r50','balanced_fg25','balanced_fg50','balanced_fg100')]
        expected += [('all12',m,k) for m in ('anomalydino','balanced_memory') for k in SHOTS]
        missing=[key for key in expected if key not in lookup or not lookup[key]['image_grid_complete']
                 or any(lookup[key][metric] is None for metric in ('image_auroc','pixel_auroc','pixel_ap','aupro_030'))]
        if missing:raise SystemExit('Incomplete formal grids: '+repr(missing))

if __name__=='__main__':main()
