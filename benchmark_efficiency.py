"""Interleaved timing on held-out normal images after the accuracy suite finishes.

This benchmark is separate from test-set timings. It includes score aggregation,
uses a discarded warm-up round, and never selects accuracy parameters.
"""
import json
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
from protocol import ROOT,DATA,CATEGORIES,load_manifest,manifest_digest,write_json

os.environ['TORCH_HOME']=str(ROOT/'.cache/torch')
sys.path.insert(0,str(ROOT/'third_party/AnomalyDINO'))
METHODS=('anomalydino','random_memory','coverage_memory','balanced_memory')
SHOTS=(1,8)
ROUNDS=3


def prepare_view(manifest):
    view=ROOT/'tmp/efficiency_view'
    for category in CATEGORIES:
        record=manifest['categories'][category]
        for part,names in (('train/good',record['references']['8:0']),('test/calibration',record['calibration'])):
            target=view/category/part;target.mkdir(parents=True,exist_ok=True)
            for name in names:
                source=DATA/category/'train/good'/name
                dest=target/name
                if dest.exists():
                    if not dest.samefile(source):raise RuntimeError(f'Unexpected existing benchmark file: {dest}')
                else:os.link(source,dest)
        (view/category/'test/good').mkdir(parents=True,exist_ok=True)
        for shot in SHOTS:
            actual=sorted(p.name for p in (view/category/'train/good').iterdir())[:shot]
            if actual!=record['references'][f'{shot}:0']:raise RuntimeError('Benchmark reference mismatch')
    return view


def main():
    state=json.loads((ROOT/'outputs/suite_state.json').read_text())
    if state.get('status')!='complete' or state.get('stage')!='full':
        raise RuntimeError('Finish the full accuracy suite before starting another GPU workload')
    manifest=load_manifest()
    plan={'methods':METHODS,'categories':CATEGORIES,'shots':SHOTS,'seed':0,
          'query_images':'all 20 held-out normal calibration images per category',
          'rounds':ROUNDS,'warmup':'discard round 0 for each category/shot',
          'ordering':'seeded interleaving of four DINO methods each round; seed=20261113',
          'includes':'read, preprocess, frozen features, PCA mask, CPU search, top-1% image aggregation',
          'excludes':'model loading, bank construction, native-map rendering, map writing, metric evaluation',
          'cpu_threads':4,'purpose':'measurement only; no threshold or method-parameter selection',
          'manifest_sha256':manifest_digest(manifest)}
    plan_path=ROOT/'outputs/efficiency_benchmark_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text())!=json.loads(json.dumps(plan)):
        raise RuntimeError('Existing benchmark plan differs')
    write_json(plan_path,plan)
    view=prepare_view(manifest)
    import torch
    from src.backbones import get_model
    from src.utils import limit_cpu_threads
    from src import detection
    from memory_selection import compressed_detection
    limit_cpu_threads(4)
    model=get_model('dinov2_vits14','cuda',smaller_edge_size=448)
    order_rng=random.Random(20261113)
    records=[]
    for category in CATEGORIES:
        for shot in SHOTS:
            for repetition in range(ROUNDS+1):
                order=list(METHODS);order_rng.shuffle(order)
                for method in order:
                    np.random.seed(0);torch.manual_seed(0)
                    aggregation=[]
                    original=detection.mean_top1p
                    def timed_score(values):
                        start=time.perf_counter();score=original(values)
                        aggregation.append(time.perf_counter()-start)
                        return score
                    detection.mean_top1p=timed_score
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    context=nullcontext((model,{})) if method=='anomalydino' else compressed_detection(model,method,0,0.25)
                    try:
                        with context as (active,compression):
                            scores,build,times=detection.run_anomaly_detection(
                                active,category,str(view),shot,{category:['calibration']},str(ROOT/'tmp/efficiency_unused'),
                                save_examples=False,masking=True,mask_ref_images=False,rotation=True,
                                knn_metric='L2_normalized',knn_neighbors=1,faiss_on_cpu=True,seed=0,
                                save_patch_dists=False,save_tiffs=False)
                    finally:detection.mean_top1p=original
                    if len(times)!=20 or len(aggregation)!=20:raise RuntimeError('Unexpected timed sample count')
                    elapsed=[t+a for t,a in zip(times.values(),aggregation)]
                    record={'category':category,'shot':shot,'method':method,'repetition':repetition,
                            'warmup':repetition==0,'order':order,'mean_seconds':float(np.mean(elapsed)),
                            'image_seconds':dict(zip(times.keys(),elapsed)),'bank_build_seconds':build,
                            'peak_cuda_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
                            'score_checksum':manifest_digest({k:float(v) for k,v in scores.items()})}
                    records.append(record)
                    write_json(ROOT/'outputs/efficiency_benchmark_partial.json',{'plan':plan,'runs':records})
                    print(f'Timing: {category}, {shot}-shot, round {repetition}, {method}: {record["mean_seconds"]*1000:.2f} ms',flush=True)
    summary=[]
    for method in METHODS:
        for shot in SHOTS:
            for category in CATEGORIES:
                matching=[r for r in records if r['method']==method and r['shot']==shot and r['category']==category]
                if len(matching)!=ROUNDS+1 or len({r['score_checksum'] for r in matching})!=1:
                    raise RuntimeError('Repeated timing changed query scores or lost a round')
            means=[np.mean([r['mean_seconds'] for r in records if r['method']==method and r['shot']==shot and r['repetition']==repeat])*1000 for repeat in range(1,ROUNDS+1)]
            summary.append({'method':method,'shot':shot,'round_macro_ms':means,'mean_ms':float(np.mean(means)),'std_ms':float(np.std(means))})
    write_json(ROOT/'outputs/efficiency_benchmark.json',{'plan':plan,'summary':summary,'runs':records,
               'repeat_score_consistency':'all category/shot/method checksums identical across warmup and measured rounds','complete':True})
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
