"""Validate complete timing and isolated-memory measurements before aggregation."""

from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / 'outputs/extensions_20261125'

DINO_METHODS = ('anomalydino','balanced_r10','balanced_memory','balanced_r50',
                'dino_multilayer','dino_foreground','dino_multilayer_balanced25')

MEMORY_PHASES = ('imports','cuda_context','model_load','bank_build','queries')

sources = {}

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
