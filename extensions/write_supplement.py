"""Write repository experimental tables from complete saved category/seed grids.

No inference, fitting, test-based configuration selection, or partial-grid means.
This is repository material, not an extra submitted PDF appendix.
"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
BASE = ROOT / 'outputs/extensions_20261125'
ANALYSIS = BASE / 'analysis/expanded_analysis.json'
TARGET = BASE / 'analysis/EXPERIMENT_SUPPLEMENT.md'
SEEDS = (0, 1, 2)
SHOTS = (1, 2, 4, 8)
CORE = ('template','anomalydino','random_memory','coverage_memory','balanced_memory')
METRICS = ('image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_030')
LABELS = {'image_auroc':'Image AUROC','image_ap':'Image AP','pixel_auroc':'Native pixel AUROC',
          'pixel_ap':'Native pixel AP','aupro_030':'Native AUPRO@0.30'}
NAMES = {'template':'RGB template','anomalydino':'Full DINO','random_memory':'Random 25%',
         'coverage_memory':'Grouped coverage 25%','balanced_memory':'Balanced 25% / FG target75%',
         'dino_multilayer':'A: two layers','dino_foreground':'B: foreground-only bank',
         'dino_multilayer_balanced25':'A+E: two layers + balanced25%',
         'template_ssim':'SSIM','template_ecc_rgb':'ECC + RGB','template_ecc_ssim':'ECC + SSIM',
         'normal_cae':'CAE:128 normals,15 epochs','cutpaste_head':'C: synthetic logit head',
         'balanced_r10':'Balanced10%','balanced_r50':'Balanced50%',
         'balanced_fg25':'FG target25%','balanced_fg50':'FG target50%',
         'balanced_fg100':'FG target100%','coverage_global25':'Global coverage25%'}
NEW = {'template_ssim':(1,8),'template_ecc_rgb':(1,8),'template_ecc_ssim':(1,8),
       'dino_multilayer':(1,8),'dino_foreground':(1,8),'dino_multilayer_balanced25':(1,8),
       'cutpaste_head':(1,8),'normal_cae':(0,),
       'balanced_r10':(8,),'balanced_r50':(8,),
       'balanced_fg25':(8,),'balanced_fg50':(8,),'balanced_fg100':(8,),
       'coverage_global25':(1,)}


def load(path): return json.loads(path.read_text(encoding='utf-8'))


def percent(values, signed=False):
    prefix='+' if signed and mean(values)>=0 else ''
    return f'{prefix}{100*mean(values):.3f} ± {100*pstdev(values):.3f}'


def scheduled(method, shot, metric):
    if metric not in ('pixel_ap','aupro_030'): return True
    if method in ('random_memory','coverage_memory'): return False
    if method=='template' and shot!=8:return False
    return True


def build():
    data=load(ANALYSIS); manifest=load(BASE/'manifest.json')
    required=tuple(manifest['required_categories']); all_categories=tuple(manifest['categories'])
    rows=data['runs'];lookup={}
    for row in rows:
        key=(row['method'],row['category'],row['shot'],row['seed'])
        if key in lookup:raise ValueError(f'Duplicate experimental configuration: {key}')
        lookup[key]=row
    expected={(m,c,k,s) for m in CORE for c in required for k in SHOTS for s in SEEDS}
    expected.update((m,c,k,s) for m,shots in NEW.items() for c in required for k in shots for s in SEEDS)
    expected.update((m,c,k,s) for m in ('anomalydino','balanced_memory')
                    for c in all_categories if c not in required for k in SHOTS for s in SEEDS)
    clean_complete=(set(lookup)==expected and all(
        r.get('native_pixel_complete') and all(r.get(metric) is not None
        for metric in METRICS if scheduled(r['method'],r['shot'],metric))
        for r in rows))
    def values(method,shot,metric,categories):
        if not scheduled(method,shot,metric):return None
        expected=[(method,c,shot,s) for s in SEEDS for c in categories]
        if any(k not in lookup or lookup[k].get(metric) is None for k in expected):return None
        return [mean(lookup[method,c,shot,s][metric] for c in categories) for s in SEEDS]
    def cell(method,shot,metric,categories):
        if not scheduled(method,shot,metric):return 'not scheduled'
        vv=values(method,shot,metric,categories)
        return 'PENDING' if vv is None else percent(vv)
    def complete_count(method,shot,categories):
        rr=[lookup.get((method,c,shot,s)) for c in categories for s in SEEDS]
        return sum(r is not None for r in rr),len(rr)
    out=[]
    def line(text=''):out.append(text)
    def table(headers,records):
        line('| '+' | '.join(headers)+' |');line('| '+' | '.join(['---']*len(headers))+' |')
        for row in records:line('| '+' | '.join(map(str,row))+' |')
        line()
    line('# Expanded experimental supplement')
    line()
    line('This is repository material, not an assumed extra report appendix. The report remains limited to 6–8 body pages. Every value below is generated from saved results; no test result selects a new primary method.')
    line()
    status=('The clean evaluation is complete: 882 configurations (360 preserved + 522 new), '
            'with native pixel AUROC for every configuration and AP/AUPRO for all scheduled configurations.'
            if clean_complete else
            f'The clean evaluation is incomplete: {len(rows)} of {len(expected)} planned configurations are present; '
            'completion also requires every scheduled native metric.')
    line(f'Analysis snapshot: `{ANALYSIS.relative_to(ROOT).as_posix()}`; SHA256 `{hashlib.sha256(ANALYSIS.read_bytes()).hexdigest()}`. {status}')
    line()
    line('All accuracy values are percentages. Category means use equal weights, then mean ± population SD over seeds0/1/2 (ddof=0). These SDs are not confidence intervals. For a single-category table, the mean and SD are directly over its three seeds. PENDING means at least one required category/seed/metric is missing; unfinished grids are never averaged. “Not scheduled” identifies metrics outside the declared optional scope.')
    line()
    line('Image AP ranks whole images; native pixel AP pools pixels within each category, including normal zero masks. AUPRO averages eight-connected defect regions and integrates background FPR only through0.30, normalized by0.30. Maps are not normalized per image. Pixel AUROC uses the same native masks, including normal images.')
    line()
    line('## Questions and comparisons')
    table(['Question','Fixed experiment','Interpretation boundary'],[
        ['Does a smaller normal bank preserve useful coverage?','10/25/50/100% retention; full-bank control','Retained float32 payload, construction cost, process RSS and GPU allocation are distinct.'],
        ['Does foreground allocation help beyond coverage?','FG targets25/50/75/100% at fixed25% total retention','Targets are capacity-limited; selected_foreground_fraction records the realized value. Target100% is not hard foreground-only B.'],
        ['Does protecting rotation groups matter?','Global vs grouped coverage at1-shot','Same reference, projection, retention and matching dimensions.'],
        ['Do intermediate features retain useful detail?','A blocks6+12 vs last-layer full; A+E vs single-layer balanced','768D matching doubles dimensions; A+E25% is50% of original384D payload.'],
        ['Does hard background removal suppress false matches?','B foreground-only reference bank vs full','PCA is a heuristic; no ground-truth object mask fits the detector.'],
        ['Can pixel similarity/alignment reduce nuisance responses?','SSIM/ECC variants vs RGB; ECC+SSIM vs SSIM','Fixed translation bounds and explicit unaligned fallbacks; preserve negative outcomes.'],
        ['Do synthetic patch defects transfer?','C frozen-feature logistic logits vs full DINO, same k references','16 synthetic images/reference; no additional normal training images; not full CutPaste reproduction.'],
        ['Does reconstruction learn useful normality with more data?','CAE six categories ×3 initialization/batch seeds','Same first128 eligible normals for every seed;15 epochs; separate extra-data regime, no k-shot claim.'],
        ['Do ranking metrics imply good decisions?','Teacher calibration, margin risk–coverage, rank-threshold sensitivity','Twenty normal calibration images; test ROC FNR@5%FPR is diagnostic, not a deployment threshold.'],
        ['Do fixed thresholds survive controlled nuisance changes?','Full/balanced8-shot; level1 three seeds, level2 seed0','228 records include36 clean controls; geometry is rotation plus isotropic scaling.'],
        ['Do results transfer beyond the six required categories?','Full/balanced across all12 at all4 shots','Report twelve-category macros separately; do not replace the required six.'],
    ])
    line('## Preserved full protocol: per-category results')
    line()
    line('All five original methods retain six categories ×four shots ×three seeds. Native optional AP/AUPRO are scheduled for full/balanced at every shot and RGB template at8-shot; random/grouped-coverage optional native AP/AUPRO and RGB1/2/4-shot optional native AP/AUPRO are not claimed.')
    line()
    for method in CORE:
        line('### '+NAMES[method]);line()
        for metric in METRICS:
            if all(not scheduled(method,s,metric) for s in SHOTS):continue
            line('**'+LABELS[metric]+' (%)**');line()
            table(['Category']+[f'{s}-shot' for s in SHOTS],
                  [[c]+[cell(method,s,metric,(c,)) for s in SHOTS] for c in required]+
                  [['Six-category macro']+[cell(method,s,metric,required) for s in SHOTS]])
    line('## All new methods: declared scope and complete-grid macros')
    line()
    line('All rows here use the required six categories and all three seeds. Shot0 is solely a directory marker for CAE’s128-normal extra-data regime. It is never an8-shot result. A “18/18” inference count does not establish completion of its native pixel metrics.')
    line()
    records=[]
    for method,shots in NEW.items():
        for shot in shots:
            n,total=complete_count(method,shot,required)
            records.append([NAMES[method], '128 normals' if shot==0 else f'{shot}-shot',f'{n}/{total}']+
                           [cell(method,shot,m,required) for m in METRICS])
    table(['Method','Regime','Inference grid']+[LABELS[m] for m in METRICS],records)
    line('## New methods: every required category')
    line()
    for method,shots in NEW.items():
        line('### '+NAMES[method]);line()
        table(['Category','Regime']+[LABELS[m] for m in METRICS],
              [[c,'128 normals' if s==0 else f'{s}-shot']+[cell(method,s,m,(c,)) for m in METRICS]
               for s in shots for c in required])
    line('## Paired seed differences against fixed controls')
    line()
    line('Values are variant minus control, in percentage points. Within each seed, the six matched category differences are averaged; the table reports the mean and population SD of those three paired differences. Positive means higher ranking/localization score, not statistical significance. A missing paired category/seed invalidates the entire metric cell. No best seed or test-selected control is substituted.')
    line()
    comparisons=[('dino_multilayer','anomalydino',(1,8)),('dino_foreground','anomalydino',(1,8)),
                 ('dino_multilayer_balanced25','balanced_memory',(1,8)),
                 ('dino_multilayer_balanced25','dino_multilayer',(1,8)),
                 ('cutpaste_head','anomalydino',(1,8)),
                 ('template_ssim','template',(1,8)),('template_ecc_rgb','template',(1,8)),
                 ('template_ecc_ssim','template',(1,8)),('template_ecc_ssim','template_ssim',(1,8)),
                 ('balanced_r10','anomalydino',(8,)),('balanced_memory','anomalydino',(8,)),
                 ('balanced_r50','anomalydino',(8,)),
                 ('balanced_fg25','balanced_memory',(8,)),('balanced_fg50','balanced_memory',(8,)),
                 ('balanced_fg100','balanced_memory',(8,)),('coverage_global25','coverage_memory',(1,))]
    differences=[]
    for variant,control,shots in comparisons:
        for shot in shots:
            cells=[]
            for metric in METRICS:
                if not scheduled(variant,shot,metric) or not scheduled(control,shot,metric):cells.append('not scheduled');continue
                a=values(variant,shot,metric,required);b=values(control,shot,metric,required)
                cells.append('PENDING' if a is None or b is None else percent([x-y for x,y in zip(a,b)],signed=True))
            differences.append([NAMES[variant],NAMES[control],str(shot)]+cells)
    table(['Variant','Control','Shot']+[LABELS[m]+' Δpp' for m in METRICS],differences)
    line('## Optional all-twelve-category protocol')
    line()
    line('The same full and balanced methods use all four shots and three seeds. This table includes the original six categories and six additional categories; it is not a weighted merge of subsets. Every twelve-category macro requires all36 category/seed combinations.')
    line()
    table(['Method','Shot','Inference grid']+[LABELS[m] for m in METRICS],
          [[NAMES[method],str(s),'/'.join(map(str,complete_count(method,s,all_categories)))]+
           [cell(method,s,m,all_categories) for m in METRICS]
           for method in ('anomalydino','balanced_memory') for s in SHOTS])
    for method in ('anomalydino','balanced_memory'):
        line('### '+NAMES[method]+': all12 categories');line()
        for metric in METRICS:
            line('**'+LABELS[metric]+' (%)**');line()
            table(['Category']+[f'{s}-shot' for s in SHOTS],
                  [[c]+[cell(method,s,metric,(c,)) for s in SHOTS] for c in all_categories])
    line('## Controlled latency and independent process memory')
    line()
    line('Timing uses the six required categories, 8-shot seed 0, twenty calibration queries per category, one discarded warm-up round and three measured rounds. Latency mean and population SD are over three category-macro timing rounds, not three reference seeds. Build time includes fresh reference extraction and selection; it is excluded from query latency. The separate accuracy tables use seeds 0/1/2.')
    line()
    line('Memory uses 42 fresh Python workers (seven methods × six categories), each with one backbone and one bank. CPU columns use the Windows process-lifetime peak working set, including shared/private resident pages, imports, model load, bank construction and queries. They are not total system RAM. CUDA query peak comes from measured timing blocks; all-phase allocated/reserved peaks come from the fresh workers and exclude non-PyTorch driver allocations. Bank payload is only retained float32 vectors. No repeated-memory SD or uncertainty claim is available.')
    line()
    from extensions.build_report_assets import validated_timing,validated_memory,DINO_METHODS
    timing_path=BASE/'efficiency_expanded.json';memory_path=BASE/'memory_profiles/summary.json'
    timing,te=validated_timing(load(timing_path) if timing_path.exists() else {},required)
    memory,me=validated_memory(load(memory_path) if memory_path.exists() else {},required)
    def resource_number(value):return 'PENDING' if value is None else f'{value:.2f}'
    resources=[]
    for method in DINO_METHODS:
        t=timing.get(method,{});m=memory.get(method,{})
        latency=f"{t['mean_ms']:.2f} ± {t['std_ms']:.2f}" if t else 'PENDING'
        resources.append([NAMES[method],latency,resource_number(t.get('mean_build_seconds')),
            resource_number(m.get('retained_bank_mib',{}).get('category_mean')),
            resource_number(m.get('cpu_peak_primary_mib',{}).get('category_mean')),
            resource_number(m.get('cpu_peak_primary_mib',{}).get('category_max')),
            resource_number(t.get('max_cuda_peak_mib')),
            resource_number(m.get('cuda_allocated_peak_mib',{}).get('category_max')),
            resource_number(m.get('cuda_reserved_peak_mib',{}).get('category_max'))])
    table(['Method','ms/image ± round SD','Build s','Bank MiB mean','CPU MiB mean','CPU MiB max',
           'Query CUDA allocated MiB max','All-phase CUDA allocated MiB max','All-phase CUDA reserved MiB max'],resources)
    for path in (timing_path,memory_path):
        if path.exists():line(f"Source `{path.relative_to(ROOT).as_posix()}`, SHA256 `{hashlib.sha256(path.read_bytes()).hexdigest()}`.")
    if te or me:line('Resource tables require complete validated grids; missing or invalid stages are explicitly marked PENDING.')
    if timing:
        full=timing['anomalydino'];balanced=timing['balanced_memory']
        saved_seconds=(full['mean_ms']-balanced['mean_ms'])/1000
        extra_build=balanced['mean_build_seconds']-full['mean_build_seconds']
        if saved_seconds>0 and extra_build>0:
            line(f"On this measured workload, the descriptive construction break-even is approximately {extra_build/saved_seconds:.1f} queries: extra build time ({extra_build:.3f} s) divided by per-query time saved ({saved_seconds:.4f} s). This uses means, excludes common model initialization, and is not an uncertainty estimate or production guarantee.")
    line()
    line('### Baseline inference costs')
    line()
    baseline_path=BASE/'benchmark_baselines.json'
    baseline=load(baseline_path) if baseline_path.exists() else {}
    expected_baselines=('template','template_ssim','template_ecc_rgb','template_ecc_ssim','normal_cae','cutpaste_head')
    baseline_ready=(baseline.get('complete') and set(baseline.get('plan',{}).get('categories',[]))==set(required)
                    and set(baseline.get('plan',{}).get('methods',[]))==set(expected_baselines))
    baseline_lookup={r['method']:r for r in baseline.get('summary',[])} if baseline_ready else {}
    baseline_rows=[]
    for method in expected_baselines:
        item=baseline_lookup.get(method,{})
        latency=f"{item['mean_ms']:.2f} ± {item['std_ms']:.2f}" if item else 'PENDING'
        gpu='N/A (CPU method)' if method.startswith('template') else resource_number(item.get('peak_gpu_allocated_mb'))
        baseline_rows.append([NAMES[method],item.get('device','PENDING'),latency,gpu,
                              resource_number(item.get('process_rss_peak_mb'))])
    table(['Method / regime','Execution device','ms/image ± round SD','CUDA allocated MiB','Shared-process RSS MiB'],baseline_rows)
    line('These six methods use the same six-category, twenty-normal-query workload and three measured rounds at seed 0. CPU template methods require no GPU; the saved 9.125 MiB allocator residual belongs to the shared process and is deliberately shown as N/A. Shared-process RSS includes other prepared models and must not be interpreted as isolated method RAM. CAE uses its separate 128-normal training regime. C exports blocks 5 and 11 to preserve the frozen feature identity but consumes only block 11; measured latency includes this implementation overhead. Training and checkpoint loading are excluded from query latency and recorded separately in the source setup records.')
    if baseline_path.exists():line(f"Source `{baseline_path.relative_to(ROOT).as_posix()}`, SHA256 `{hashlib.sha256(baseline_path.read_bytes()).hexdigest()}`.")
    line()
    line('Plots and their source manifest are under `outputs/extensions_20261125/analysis/resource_tradeoffs/`: latency versus image AUROC, retained vectors versus lifetime CPU/GPU peaks, and per-phase sampled RSS maxima. Phase RSS is sampled every 10 ms and may miss short transients; a phase peak is neither incremental allocation nor the cumulative Windows lifetime maximum. Each chart labels category mean/max aggregation and the different accuracy/timing variability sources.')
    line()
    line('## Reliability, robustness, efficiency and qualitative evidence')
    line()
    table(['Evidence','Project-relative source','Scope / caveat'],[
        ['Selective prediction','outputs/extensions_20261125/reliability/summary.json','All360 original configurations; primary margin band0.25, sensitivities0.5/1.0; report accepted risk with coverage.'],
        ['Rank calibration','outputs/extensions_20261125/reliability/conformal/summary.json','All360; p-values not anomaly probabilities. Exchangeability is unverified; mandatory percentile threshold unchanged.'],
        ['Twelve-category reliability','outputs/extensions_20261125/reliability/twelve_class_summary.json','All288 full/balanced configurations; accepted risk and accepted-defect FNR have different denominators.'],
        ['Threshold transfer','outputs/extensions_20261125/analysis/threshold_transfer/findings.md','Post-hoc PCB4 ranking/threshold mismatch; observed calibration/test quantiles do not establish drift as the cause.'],
        ['Training-baseline diagnosis','outputs/extensions_20261125/analysis/optional_baseline_findings.md','All162 optional-baseline runs; CAE training traces, classifier convergence, and opposite category/metric trends are retained.'],
        ['Corruption metrics','outputs/extensions_20261125/runs_robustness/summary.json','Level 1 full six-category/three-seed macros; seed-0 sensitivity separate. Native AP/AUPRO, normal zero masks and geometry-valid pixels.'],
        ['DINO isolated timing','outputs/extensions_20261125/efficiency_expanded.json','All six categories,8-shot seed0,20 calibration queries,1 warm-up +3 rounds; fresh extraction.'],
        ['Baseline isolated timing','outputs/extensions_20261125/benchmark_baselines.json','Same normal-query workload; CAE separate128-normal model; no training inside query timer.'],
        ['Isolated process memory','outputs/extensions_20261125/memory_profiles/summary.json','42 separate fresh processes: one backbone/one bank. Distinguish Windows peak working set, sampled phase RSS, CUDA allocated and reserved memory.'],
        ['Template nuisance follow-up','outputs/extensions_20261125/template_mechanism/findings.md','216 normal-only records: six categories × three seeds × four template variants × three conditions. Chosen after clean results and fixed before execution; no FNR or localization claim from normal-only data.'],
        ['Defect geometry','outputs/extensions_20261125/qualitative/defect_geometry_analysis.json','Post-hoc size/border groups; category/type confounding and small subgroup support disclosed.'],
        ['Actual failures','outputs/extensions_20261125/qualitative/cross_category_selections.json','Six lowest-scoring defects and six highest-scoring normals under full1-shot seed0; selected after evaluation.'],
        ['Background diagnostic','outputs/extensions_20261125/qualitative/','Matched foreground intervention; do not equate unannotated normal background with an available product mask.'],
    ])
    line('Each artifact records its own scope and completion status. Cached-feature experiment wall times do not replace isolated deployment timings. CPU process RSS, float32 vector payload, and GPU allocated memory are separate quantities.')
    line()
    line('## Explicit limitations and publication status')
    line()
    line('Official AnomalyCLIP assets remain unavailable; its adapter and directionD fusion have no formal results. No ordinary CLIP or random weights substitute for them. Public GitHub publication, the abstract URL, author names/student IDs and optional arXiv submission remain external actions. This supplement does not claim those requirements are fulfilled.')
    line()
    line('Original test results were known before this follow-up design. New configurations were fixed before their own formal outcomes; test labels serve evaluation and disclosed post-hoc diagnosis. Small differences and three deterministic reference selections do not establish statistical significance, equivalence, or guaranteed industrial error rates.')
    TARGET.parent.mkdir(parents=True,exist_ok=True)
    content='\n'.join(out)+'\n';TARGET.write_text(content,encoding='utf-8')
    pending_cells=sum(cell.strip()=='PENDING' for row in out if row.startswith('|') for cell in row.split('|'))
    print(json.dumps({'path':str(TARGET),'observed_runs':len(rows),'pending_cells':pending_cells,
                      'sha256':hashlib.sha256(content.encode('utf-8')).hexdigest()}))


if __name__=='__main__':build()
