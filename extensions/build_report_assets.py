"""Build completeness-aware CVPR assets from saved, independently aggregated results.

Run analyze_expanded.py first. This script never runs inference, fits a model,
changes experiment files, or turns incomplete grids into formal macro results.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/extensions_20261125'
OUT = ROOT / 'report_expanded/assets'
RESOURCE_DIR = BASE / 'analysis/resource_tradeoffs'
DINO_METHODS = ('anomalydino','balanced_r10','balanced_memory','balanced_r50',
                'dino_multilayer','dino_foreground','dino_multilayer_balanced25')
MEMORY_PHASES = ('imports','cuda_context','model_load','bank_build','queries')
PENDING = r'\pending'
NAMES = {'template':'RGB template', 'template_ssim':'SSIM',
 'template_ecc_rgb':'ECC + RGB', 'template_ecc_ssim':'ECC + SSIM',
 'anomalydino':'Full DINO', 'balanced_memory':r'Balanced 25\%',
 'dino_multilayer':'Two layers (A)', 'dino_foreground':'Foreground bank (B)',
 'dino_multilayer_balanced25':r'Two layers + 25\% (A+E)',
 'cutpaste_head':'Synthetic logits (C)', 'normal_cae':'CAE, 128 normals',
 'balanced_r10':r'Balanced 10\%', 'balanced_r50':r'Balanced 50\%',
 'balanced_fg25':r'FG target 25\%', 'balanced_fg50':r'FG target 50\%',
 'balanced_fg100':r'FG target 100\%', 'coverage_global25':'Global coverage',
 'coverage_memory':'Grouped coverage'}
missing = []
sources = {}

def read(path, default=None):
    if not path.exists():
        missing.append(str(path.relative_to(ROOT))); return default
    data = path.read_bytes()
    sources[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return json.loads(data)

def write(name, text):
    (OUT/name).write_text(text+'\n', encoding='utf-8')

def fmt(value, scale=100, sd=True):
    if value is None: return PENDING
    if isinstance(value, (float, int)): return f'{scale*value:.2f}'
    mean = value.get('mean', value.get('category_macro_fnr_mean'))
    std = value.get('std', value.get('std_ddof0', value.get('category_macro_fnr_std_ddof0')))
    if mean is None: return PENDING
    return f'{scale*mean:.2f}' + (rf' $\pm$ {scale*std:.2f}' if sd and std is not None else '')

def table(name, header, rows, align):
    lines=[r'\begin{tabular}{'+align+'}',r'\toprule '+header+r' \\',r'\midrule']
    lines += [' & '.join(row)+r' \\' for row in rows]
    lines += [r'\bottomrule',r'\end{tabular}']
    write(name, '\n'.join(lines))

def _finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and np.isfinite(value)


def _close(value,expected):
    return _finite(value) and np.isclose(value,expected,rtol=1e-8,atol=1e-8)


def validated_timing(benchmark,categories,verify_sources=True):
    """Require the entire fixed timing grid; reject summary-only completion claims."""
    plan=benchmark.get('plan',{});runs=benchmark.get('runs',[]);builds=benchmark.get('builds',[])
    expected={(m,c,8,r) for m in DINO_METHODS for c in categories for r in range(4)}
    actual=[(r.get('method'),r.get('category'),r.get('shot'),r.get('repetition')) for r in runs]
    build_keys=[(r.get('method'),r.get('category'),r.get('shot')) for r in builds]
    reasons=[]
    if not benchmark.get('complete'):reasons.append('not marked complete')
    if (set(plan.get('categories',[]))!=set(categories) or set(plan.get('methods',[]))!=set(DINO_METHODS)
            or plan.get('shots')!=[8] or plan.get('seed')!=0 or plan.get('rounds')!=3
            or plan.get('discarded_warmup_rounds')!=1 or not plan.get('fresh_bank_construction')
            or plan.get('cpu_threads')!=4 or plan.get('opencv_threads')!=4
            or benchmark.get('actual_thread_limits')!={'opencv':4,'torch':4,'faiss':4}):
        reasons.append('fixed plan differs')
    if len(actual)!=len(expected) or set(actual)!=expected:reasons.append('query grid is not the exact 168 blocks')
    expected_builds={(m,c,8) for m in DINO_METHODS for c in categories}
    if len(build_keys)!=42 or set(build_keys)!=expected_builds:reasons.append('build grid is not the exact 42 cells')
    if any(not r.get('fresh_feature_extraction') or len(r.get('image_seconds',{}))!=20
           or r.get('warmup')!=(r.get('repetition')==0) for r in runs):
        reasons.append('query freshness, count, or warm-up labels differ')
    if any(not r.get('fresh_features') for r in builds):reasons.append('bank construction used cached features')
    for row in runs:
        values=list(row.get('image_seconds',{}).values())
        if not values or any(not _finite(v) or v<0 for v in values) or not _close(row.get('mean_seconds'),np.mean(values)):
            reasons.append('query block mean differs from recorded image durations');break
    summary=benchmark.get('summary',[])
    if len(summary)!=7 or {(r.get('method'),r.get('shot')) for r in summary}!={(m,8) for m in DINO_METHODS}:
        reasons.append('method summaries differ')
    if verify_sources:
        hashes=plan.get('source_hashes',{})
        if 'extensions/benchmark_expanded.py' not in hashes:reasons.append('timing source hash missing')
        for name,expected_hash in hashes.items():
            path=(ROOT/name).resolve()
            if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
                reasons.append('timing source unavailable: '+name);continue
            actual_hash=hashlib.sha256(path.read_bytes()).hexdigest()
            sources[str(path.relative_to(ROOT))]=actual_hash
            if actual_hash!=expected_hash:reasons.append('timing source changed: '+name)
        manifest_path=BASE/'manifest.json'
        if not manifest_path.is_file() or hashlib.sha256(manifest_path.read_bytes()).hexdigest()!=plan.get('manifest_sha256'):
            reasons.append('timing data manifest changed')
    if reasons:return {},reasons
    by_method={r['method']:r for r in summary}
    for method in DINO_METHODS:
        rr=[r for r in runs if r['method']==method]
        bb=[r for r in builds if r['method']==method]
        macros=[float(np.mean([r['mean_seconds'] for r in rr if r['repetition']==rep]))*1000 for rep in (1,2,3)]
        checks={'mean_ms':np.mean(macros),'std_ms':np.std(macros),
                'mean_build_seconds':np.mean([r['seconds'] for r in bb]),
                'mean_retained_bank_mib':np.mean([r['bank_metadata']['retained_bank_mib'] for r in bb]),
                'max_cuda_peak_mib':max(r['peak_cuda_allocated_mib'] for r in rr if not r['warmup'])}
        if any(not _close(by_method[method].get(k),v) for k,v in checks.items()):
            reasons.append(method+': summary does not reproduce measured blocks')
        if any(len({r['score_checksum'] for r in rr if r['category']==c})!=1 for c in categories):
            reasons.append(method+': scores change between timing rounds')
    return ({} if reasons else by_method),reasons


def validated_memory(profile,categories,verify_sources=True):
    """Validate 42 fresh-process cells and their category mean/max summaries.

    This function reads no model and imports no GPU framework. verify_sources=False
    is only for small synthetic unit fixtures, never the formal asset path.
    """
    plan=profile.get('plan',{});runs=profile.get('runs',[]);reasons=[]
    expected={(m,c) for m in DINO_METHODS for c in categories}
    actual=[(r.get('method'),r.get('category')) for r in runs]
    signature=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if not profile.get('complete') or profile.get('run_count')!=42 or profile.get('expected_runs')!=42 or profile.get('failures'):
        reasons.append('not all 42 workers completed')
    if (set(plan.get('categories',[]))!=set(categories) or set(plan.get('variants',{}))!=set(DINO_METHODS)
            or plan.get('shot')!=8 or plan.get('seed')!=0 or plan.get('expected_workers')!=42
            or plan.get('query_count_per_cell')!=20 or plan.get('cpu_threads')!=4):
        reasons.append('fixed profile plan differs')
    if profile.get('plan_sha256')!=signature:reasons.append('plan hash differs')
    if len(actual)!=42 or set(actual)!=expected:reasons.append('worker grid differs or contains duplicates')
    metrics=('cpu_peak_primary_mib','cpu_sampled_rss_peak_mib','cuda_allocated_peak_mib',
             'cuda_reserved_peak_mib','retained_bank_mib','full_bank_mib')
    for r in runs:
        if (r.get('status')!='complete' or r.get('plan_sha256')!=signature or r.get('shot')!=8
                or r.get('seed')!=0 or r.get('query_count')!=20 or r.get('reference_view_count')!=64
                or r.get('cpu_peak_primary_counter')!='windows_peak_wset'
                or r.get('cache_statistics',{}).get('cache_hits')!=0
                or r.get('cache_statistics',{}).get('cache_misses')!=84
                or set(r.get('phases',{}))!=set(MEMORY_PHASES)
                or any(not _finite(r.get(k)) or r[k]<0 for k in metrics)):
            reasons.append(str((r.get('method'),r.get('category')))+': invalid worker protocol/counters')
        elif any(not _finite(r['phases'][p].get('sampled_rss_peak_mib')) for p in MEMORY_PHASES):
            reasons.append(str((r.get('method'),r.get('category')))+': phase RSS unavailable')
    if verify_sources:
        source_hashes=plan.get('source_sha256',{})
        if 'extensions/profile_memory.py' not in source_hashes:reasons.append('profile source hash missing')
        for name,expected_hash in source_hashes.items():
            path=(ROOT/name).resolve()
            if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
                reasons.append('profile source unavailable: '+name);continue
            actual_hash=hashlib.sha256(path.read_bytes()).hexdigest()
            sources[str(path.relative_to(ROOT))]=actual_hash
            if actual_hash!=expected_hash:reasons.append('profile source changed: '+name)
        manifest_path=BASE/'manifest.json'
        if not manifest_path.is_file() or hashlib.sha256(manifest_path.read_bytes()).hexdigest()!=plan.get('manifest_sha256'):
            reasons.append('profile data manifest changed')
    summary=profile.get('summary',[])
    if len(summary)!=7 or {r.get('method') for r in summary}!=set(DINO_METHODS):reasons.append('profile summaries differ')
    if reasons:return {},reasons
    by_method={r['method']:r for r in summary}
    for method in DINO_METHODS:
        item=by_method[method];rr=[r for r in runs if r['method']==method]
        if not item.get('complete') or item.get('categories')!=6 or item.get('cpu_counter_types')!=['windows_peak_wset']:
            reasons.append(method+': incomplete profile summary')
        for key in metrics:
            vals=[r[key] for r in rr]
            if not _close(item.get(key,{}).get('category_mean'),np.mean(vals)) or not _close(item.get(key,{}).get('category_max'),max(vals)):
                reasons.append(method+': mismatched '+key)
    return ({} if reasons else by_method),reasons


def resource_figures(lookup,times,memory,profile,status):
    """Repository figures only; no partial-grid plot or cached timing substitute."""
    import matplotlib.pyplot as plt
    RESOURCE_DIR.mkdir(parents=True,exist_ok=True)
    produced=[]
    def save(fig,name):
        for suffix in ('.pdf','.png'):
            destination=OUT/(name+suffix)
            fig.savefig(destination,dpi=180,bbox_inches='tight')
            shutil.copy2(destination,RESOURCE_DIR/destination.name)
            produced.append(destination.name)
        plt.close(fig)
    accuracy={m:lookup.get(('required6',m,8),{}).get('image_auroc')
              if lookup.get(('required6',m,8),{}).get('image_grid_complete')
              and lookup.get(('required6',m,8),{}).get('available_runs')==18 else None for m in DINO_METHODS}
    if times and all(v is not None and _finite(v.get('mean')) and _finite(v.get('std')) for v in accuracy.values()):
        fig,ax=plt.subplots(figsize=(8.6,3.8));colors=plt.get_cmap('tab10').colors
        for i,m in enumerate(DINO_METHODS):
            a,t=accuracy[m],times[m]
            ax.errorbar(t['mean_ms'],100*a['mean'],xerr=t['std_ms'],yerr=100*a['std'],
                        fmt=('o','s','^','v','D','P','X')[i],color=colors[i],capsize=3,
                        label=NAMES[m].replace('\\',''),markersize=6)
        ax.set(xlabel='Fresh inference latency (ms/image)',ylabel='Image AUROC (%)')
        ax.set_title('Six categories, 8-shot: accuracy over three seeds; latency at seed 0',fontsize=10)
        ax.grid(alpha=.2);ax.legend(loc='center left',bbox_to_anchor=(1.01,.5),fontsize=8,frameon=False)
        fig.text(.1,-.02,'Bars: population SD of three seed accuracy macros / three measured timing-round macros; not confidence intervals.',fontsize=8)
        fig.tight_layout();save(fig,'latency_accuracy_tradeoff')
    else:status['missing_or_incomplete'].append('latency_accuracy_tradeoff')
    if memory:
        labels=[NAMES[m].replace('\\','') for m in DINO_METHODS];yy=np.arange(7)
        fig,axes=plt.subplots(1,3,figsize=(11.5,4.2),sharey=True)
        bank=[memory[m]['retained_bank_mib']['category_mean'] for m in DINO_METHODS]
        cpu=[memory[m]['cpu_peak_primary_mib']['category_max'] for m in DINO_METHODS]
        alloc=[memory[m]['cuda_allocated_peak_mib']['category_max'] for m in DINO_METHODS]
        reserve=[memory[m]['cuda_reserved_peak_mib']['category_max'] for m in DINO_METHODS]
        axes[0].barh(yy,bank,color='#3274a1');axes[0].set_title('Retained vectors: category mean',fontsize=10)
        axes[1].barh(yy,cpu,color='#d17b35');axes[1].set_title('CPU lifetime peak: category maximum',fontsize=10)
        axes[2].barh(yy-.18,alloc,height=.35,label='Allocated',color='#3b8d61')
        axes[2].barh(yy+.18,reserve,height=.35,label='Reserved',color='#8fbda2')
        axes[2].set_title('CUDA all-phase peak: category maximum',fontsize=10)
        axes[2].legend(loc='center left',bbox_to_anchor=(1.01,.5),fontsize=8,frameon=False)
        axes[0].set_yticks(yy,labels);axes[0].invert_yaxis()
        for ax in axes:ax.set_xlabel('MiB (independent axis scales)');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        fig.suptitle('42 fresh processes: six categories × seven methods, 8-shot seed 0',fontsize=11)
        fig.text(.25,-.01,'CPU: Windows peak working set, including runtime/model/build/queries. CUDA: PyTorch allocator only. No repeated-memory inference.',fontsize=8)
        fig.tight_layout();save(fig,'memory_resource_comparison')
        phase_values=np.array([[max(r['phases'][p]['sampled_rss_peak_mib'] for r in profile['runs'] if r['method']==m)
                                for p in MEMORY_PHASES] for m in DINO_METHODS])
        fig,ax=plt.subplots(figsize=(9.3,4.3));im=ax.imshow(phase_values,cmap='Blues',aspect='auto')
        ax.set_yticks(yy,labels);ax.set_xticks(range(5),['Imports','CUDA context','Model load','Bank build','Queries'])
        for i in range(7):
            for j in range(5):ax.text(j,i,f'{phase_values[i,j]:.0f}',ha='center',va='center',fontsize=8,
                                     color='white' if phase_values[i,j]>.65*phase_values.max() else 'black')
        ax.set_title('Phase sampled RSS peak, maximum across six fresh workers per method (MiB)',fontsize=10)
        fig.colorbar(im,ax=ax,label='Sampled process RSS (MiB)')
        fig.text(.2,-.01,'10 ms sampling may miss short transients. These phase peaks are not cumulative Windows lifetime peaks or incremental allocations.',fontsize=8)
        fig.tight_layout();save(fig,'memory_phase_peaks')
    else:status['missing_or_incomplete'].extend(['memory_resource_comparison','memory_phase_peaks'])
    status.update({'generated_files':produced,'source_sha256':dict(sources),
                   'accuracy_scope':'required six categories, 8-shot, seeds 0/1/2; equal-category macro then population seed SD',
                   'timing_scope':'same six categories, 8-shot seed 0, twenty calibration queries, three measured rounds; population round SD',
                   'memory_scope':'42 fresh workers, one per method/category; no repeated-memory or seed variability estimate'})
    status['complete']=not status['missing_or_incomplete']
    (RESOURCE_DIR/'resource_manifest.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--require-complete',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    sources[str(Path(__file__).resolve().relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    data=read(BASE/'analysis/expanded_analysis.json', {'summary':[], 'runs':[]})
    lookup={(r['scope'],r['method'],r['shot']):r for r in data['summary']}
    def get(method, shot, metric, scope='required6'):
        value=lookup.get((scope,method,shot),{}).get(metric)
        if value is None: missing.append(f'{scope}/{method}/{shot}/{metric}')
        return value
    for name in ['cvpr.sty','ieeenat_fullname.bst']:
        shutil.copy2(ROOT/'report'/name,OUT.parent/name)
    for name in ['full_macro_table.tex','full_paired_differences.pdf','repeated_timing_table.tex','pipeline.pdf']:
        shutil.copy2(ROOT/'report/assets'/name,OUT/name)
    for directory,names in [('qualitative',['cross_category_defects.png','cross_category_normals.png']),
                            ('reliability',['risk_coverage.pdf','operating_points.pdf'])]:
        for name in names:
            source=BASE/directory/name
            if source.exists(): shutil.copy2(source,OUT/name)
            else: missing.append(str(source.relative_to(ROOT)))
    methods=['template','template_ssim','template_ecc_rgb','template_ecc_ssim','anomalydino','balanced_memory',
             'dino_multilayer','dino_foreground','dino_multilayer_balanced25','cutpaste_head']
    rows=[]
    for m in methods:
        cells=[fmt(get(m,s,'image_auroc')) for s in (1,8)]
        cells += [fmt(get(m,8,k)) for k in ('image_ap','pixel_auroc','pixel_ap','aupro_030')]
        rows.append([NAMES[m]]+cells)
    table('expanded_table.tex',r'Method & I-AUC 1 & I-AUC 8 & I-AP 8 & P-AUC 8 & P-AP 8 & PRO 8',rows,'lrrrrrr')
    table('cae_table.tex',r'Training regime & I-AUC & I-AP & P-AUC & P-AP & PRO',
          [[r'CAE: 128 normals, 15 epochs']+[fmt(get('normal_cae',0,k)) for k in ('image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_030')]],'lrrrrr')
    table('budget_table.tex',r'8-shot bank & I-AUC & P-AP & PRO & MiB',
          [[NAMES[m]]+[fmt(get(m,8,k)) for k in ('image_auroc','pixel_ap','aupro_030')]+[fmt(get(m,8,'bank_mib'),1,False)]
           for m in ('balanced_r10','balanced_memory','balanced_r50','anomalydino')],'lrrrr')
    table('components_table.tex',r'Configuration & Shot & I-AUC & P-AUC',
          [[NAMES[m],str(s),fmt(get(m,s,'image_auroc')),fmt(get(m,s,'pixel_auroc'))]
           for m,s in [('balanced_fg25',8),('balanced_fg50',8),('balanced_memory',8),('balanced_fg100',8),
                       ('coverage_global25',1),('coverage_memory',1)]],'llrr')
    table('twelve_table.tex',r'All 12 categories & 1-shot & 2-shot & 4-shot & 8-shot',
          [[NAMES[m]+' '+label]+[fmt(get(m,s,k,'all12'),sd=False) for s in (1,2,4,8)]
           for m in ('anomalydino','balanced_memory') for k,label in [('image_auroc','I-AUC'),('pixel_auroc','P-AUC')]],'lrrrr')
    table('twelve_optional_table.tex',r'All 12 categories & Shot & I-AP & P-AP & PRO',
          [[NAMES[m],str(s)]+[fmt(get(m,s,k,'all12')) for k in ('image_ap','pixel_ap','aupro_030')]
           for m in ('anomalydino','balanced_memory') for s in (1,2,4,8)],'llrrr')
    categories=['candle','capsules','cashew','chewinggum','fryum','pipe_fryum']
    catrows=[]
    for c in categories:
        cells=[]
        for metric in ('image_auroc','pixel_auroc'):
            for m in ('anomalydino','balanced_memory'):
                rr=[r for r in data['runs'] if r['category']==c and r['method']==m and r['shot']==8]
                vals=[r.get(metric) for r in rr]
                complete=len(rr)==3 and {r['seed'] for r in rr}=={0,1,2} and None not in vals
                cells.append(fmt({'mean':float(np.mean(vals)), 'std':float(np.std(vals))}) if complete else PENDING)
        catrows.append([c.replace('_',r'\_')]+cells)
    table('category_eight.tex',r'Category & Full I-AUC & 25\% I-AUC & Full P-AUC & 25\% P-AUC',catrows,'lrrrr')
    reliability=read(BASE/'reliability/summary.json',{'summary':[]})
    # Provenance for fixed numerical discussion in the manuscript.
    read(BASE/'reliability/conformal/summary.json',{})
    read(BASE/'optional_legacy/summary.json',{})
    reli={(r['method'],r['shot']):r for r in reliability['summary']}
    keys=['test_fpr','test_fnr','empirical_fnr_at_fpr05','band_0p25_coverage','band_0p25_risk']
    table('reliability_table.tex',r'8-shot method & FPR & FNR & FNR@5\% & Cov. & Risk',
          [[NAMES[m]]+[fmt(reli.get((m,8),{}).get(k),sd=False) for k in keys] for m in ('anomalydino','balanced_memory')],'lrrrrr')
    geom=read(BASE/'qualitative/defect_geometry_analysis.json',{'summary':[]})
    gl={(r['method'],r['shot'],r['group']):r for r in geom['summary']}
    grows=[]
    for key,label in [('tiny_le_0.5pct',r'$\leq0.5\%$'),('small_0.5_to_2pct',r'$(0.5,2]\%$'),('large_gt_2pct',r'$>2\%$')]:
        r=gl.get(('anomalydino',8,key),{})
        grows.append([label,str(r.get('unique_defective_images','?')),str(r.get('categories_with_group','?'))]+[fmt(gl.get((m,8,key))) for m in ('anomalydino','balanced_memory')])
    table('size_table.tex',r'GT area & Images & Cats. & Full FNR & 25\% FNR',grows,'lrrrr')
    benchmark=read(BASE/'efficiency_expanded.json',{'summary':[]})
    times,timing_errors=validated_timing(benchmark,categories)
    profile=read(BASE/'memory_profiles/summary.json',{'summary':[]})
    memory,memory_errors=validated_memory(profile,categories)
    resource_status={'missing_or_incomplete':[], 'timing_validation_errors':timing_errors,
                     'memory_validation_errors':memory_errors}
    if timing_errors:missing.append('formal_timing/exact_grid_or_aggregates')
    if memory_errors:missing.append('memory_profile/exact_42_workers_or_aggregates')
    trows=[]
    for m in DINO_METHODS:
        r=times.get(m,{})
        if not r:missing.append('formal_timing/'+m)
        latency=fmt({'mean':r['mean_ms'],'std':r['std_ms']},1) if 'mean_ms' in r else PENDING
        cpu=memory.get(m,{}).get('cpu_peak_primary_mib',{}).get('category_max')
        trows.append([NAMES[m],latency]+[fmt(r.get(k),1,False) for k in ('mean_build_seconds','mean_retained_bank_mib','max_cuda_peak_mib')]+[fmt(cpu,1,False)])
    table('efficiency_table.tex',r'8-shot method & ms/image & Build s & Bank MiB & Query CUDA MiB & CPU peak MiB',trows,'lrrrrr')
    memory_fields=(('retained_bank_mib','category_mean'),('cpu_peak_primary_mib','category_mean'),
                   ('cpu_peak_primary_mib','category_max'),('cuda_allocated_peak_mib','category_max'),
                   ('cuda_reserved_peak_mib','category_max'))
    table('memory_profile_table.tex',r'8-shot method & Bank mean & CPU mean & CPU max & CUDA alloc. max & CUDA reserved max',
          [[NAMES[m]]+[fmt(memory.get(m,{}).get(k,{}).get(stat),1,False) for k,stat in memory_fields]
           for m in DINO_METHODS],'lrrrrr')
    baseline_timing=read(BASE/'benchmark_baselines.json',{'summary':[]})
    ready=baseline_timing.get('complete',False) and set(baseline_timing.get('plan',{}).get('categories',[]))==set(categories)
    bl={r['method']:r for r in baseline_timing.get('summary',[])} if ready else {}
    brows=[]
    for m in ('template','template_ssim','template_ecc_rgb','template_ecc_ssim','normal_cae','cutpaste_head'):
        r=bl.get(m,{})
        if not r:missing.append('formal_baseline_timing/'+m)
        value={'mean':r['mean_ms'],'std':r['std_ms']} if 'mean_ms' in r else None
        gpu='N/A' if m.startswith('template') else fmt(r.get('peak_gpu_allocated_mb'),1,False)
        brows.append([NAMES[m],fmt(value,1),gpu,fmt(r.get('process_rss_peak_mb'),1,False)])
    table('baseline_timing_table.tex',r'8-shot / CAE128 method & ms/image & CUDA MiB & Shared-process RSS MiB',brows,'lrrr')
    robust_paths=[BASE/'runs_robustness/summary.json',BASE/'robustness/summary.json']
    robust=next((read(p) for p in robust_paths if p.exists()),{'summary':[]})
    robustrows=[]
    rl={(r['condition'],r['method']):r for r in robust.get('summary',[]) if r.get('seed_count')==3}
    conditions={'clean':'Clean','brightness_s1':'Brightness .7','noise_s1':'Noise .03','blur_s1':'Blur 1','rotation_s1':'Rotation/scale'}
    # Never silently omit unfinished corruptions or pool a one-seed sensitivity.
    for condition,label in conditions.items():
      for method in ('anomalydino','balanced_memory'):
        r=rl.get((condition,method),{})
        if not r: missing.append(f'robustness/{condition}/{method}')
        robustrows.append([label,NAMES[method]]+
                          [fmt(r.get(k),sd=False) for k in ('image_auroc','pixel_auroc_native','pixel_ap_native','aupro_030_native','fpr','fnr')])
    table('robustness_table.tex',r'Corruption & Method & I-AUC & P-AUC & P-AP & PRO & FPR & FNR',robustrows,'llrrrrrr')
    macros={'ObservedRuns':str(data.get('observed_runs',0)), 'NativeMetricRuns':str(data.get('native_optional_complete',0))}
    for tag,m,s in [('FullOne','anomalydino',1),('FullEight','anomalydino',8),('BalancedEight','balanced_memory',8),
                    ('LayerOne','dino_multilayer',1),('LayerEight','dino_multilayer',8),('ForegroundOne','dino_foreground',1),
                    ('SsimOne','template_ssim',1),('SsimEight','template_ssim',8),('EccSsimOne','template_ecc_ssim',1)]:
        macros[tag]=fmt(get(m,s,'image_auroc'))
    write('numbers.tex','\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macros.items()))
    # An actual measured accuracy/storage plot; incomplete methods are omitted with status recorded.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(5.6,2.35))
    for m in ('balanced_r10','balanced_memory','balanced_r50','anomalydino','dino_multilayer','dino_multilayer_balanced25'):
        rr=lookup.get(('required6',m,8),{});x=rr.get('bank_mib');y=rr.get('image_auroc')
        if x is None or y is None: continue
        ax.errorbar(x['mean'],100*y['mean'],yerr=100*y['std'],fmt='o',capsize=3,label=NAMES[m].replace('\\',''))
    ax.set(xlabel='Retained float32 vector payload (MiB)',ylabel='Image AUROC (%)')
    ax.grid(alpha=.2);ax.legend(fontsize=6.8,ncol=2,loc='lower right');fig.tight_layout();fig.savefig(OUT/'storage_tradeoff.pdf');plt.close(fig)
    # Re-render the same audited six cases in a compact layout from their raw
    # image/mask/map arrays, not screenshots or regenerated model predictions.
    if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
    from PIL import Image
    from protocol import DATA
    from extensions.qualitative import _native_map, _add_zoom
    selection=read(BASE/'qualitative/cross_category_selections.json',{'selections':[]})
    cases=[r for r in selection['selections'] if r['label']=='bad']
    if len(cases)==6 and all(r['is_actual_error'] for r in cases):
        fig,axes=plt.subplots(3,6,figsize=(12,6.7))
        for i,r in enumerate(cases):
            row,col=i//2,3*(i%2);cat,name=r['category'],r['name']
            with Image.open(DATA/cat/'test/bad'/name) as im: image=np.array(im.convert('RGB'))
            with Image.open(DATA/cat/'ground_truth/bad'/(Path(name).stem+'.png')) as im: mask=np.array(im)>0
            folder=ROOT/'outputs/anomalydino'/cat/'shot_1/seed_0'
            raw=np.load(folder/f'anomaly_maps/seed=0/{cat}/test/bad/{Path(name).stem}.npy')
            amap=_native_map(raw,image.shape[:2]);threshold=r['threshold']
            for j in range(3):
                ax=axes[row,col+j];ax.imshow(image);ax.set_xticks([]);ax.set_yticks([])
                for spine in ax.spines.values():spine.set_visible(False)
            axes[row,col].set_title(cat+' / '+Path(name).stem,fontsize=10)
            axes[row,col+1].set_title('Defect mask',fontsize=10)
            axes[row,col+1].imshow(np.ma.masked_where(~mask,mask),cmap='Reds',alpha=.85,vmin=0,vmax=1)
            _add_zoom(axes[row,col+1],image,mask)
            axes[row,col+2].set_title('Full DINO: OK',fontsize=10)
            axes[row,col+2].imshow(amap,cmap='magma',alpha=.65,vmin=0,vmax=1.5*threshold)
            _add_zoom(axes[row,col+2],image,mask,amap,threshold)
            axes[row,col+2].set_xlabel(f"score {r['score']:.3f} < {threshold:.3f}",fontsize=9)
        fig.tight_layout(pad=.45,w_pad=.5,h_pad=1.2);fig.savefig(OUT/'failures_compact.png',dpi=210);plt.close(fig)
    else: missing.append('six_audited_failure_cases')
    resource_figures(lookup,times,memory,profile,resource_status)
    missing.extend(resource_status['missing_or_incomplete'])
    manifest={'source_sha256':sources,'missing_or_incomplete':sorted(set(missing)),
              'status':'draft_with_pending_results' if missing else 'complete',
              'rule':'Only complete category-by-seed grids become macro results; no imputation.',
              'AnomalyCLIP_and_fusion':'blocked: official checkpoint and base model are unavailable; download permission denied'}
    write('asset_manifest.json',json.dumps(manifest,indent=2))
    print(json.dumps({'output':str(OUT),'pending_items':len(set(missing)),'sources':len(sources)}))
    if args.require_complete and missing:raise SystemExit('Report still has pending formal results; inspect asset_manifest.json')

if __name__=='__main__': main()
