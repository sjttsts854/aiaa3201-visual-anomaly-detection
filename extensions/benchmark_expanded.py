"""Isolated repeat-controlled timings with genuinely fresh DINO extraction.

Run only after other GPU/CPU experiment workloads stop. Frozen normal references
and twenty held-out normal calibration queries are used; this never selects
accuracy settings. One GPU backbone is shared between single-/dual-layer engines.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from protocol import CATEGORIES,write_json
from extensions.dino_engine import DinoFeatureEngine,DinoDetector
from extensions.prepare_extended_data import MANIFEST_PATH
from extensions.run_dino import OUTPUT,MemoryMonitor,source_hashes,digest

VARIANTS={
    "anomalydino":{"method":"full"},
    "balanced_r10":{"method":"balanced","ratio":.10},
    "balanced_memory":{"method":"balanced","ratio":.25},
    "balanced_r50":{"method":"balanced","ratio":.50},
    "dino_multilayer":{"method":"full","layers":(5,11)},
    "dino_foreground":{"method":"foreground"},
    "dino_multilayer_balanced25":{"method":"balanced","layers":(5,11),"ratio":.25},
}


def _current_identity():
    return {**source_hashes(),"extensions/benchmark_expanded.py":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def refuse_concurrent_workloads(process_api=None):
    """Reject other project Python processes, excluding this launcher's ancestors."""
    if process_api is None:
        import psutil as process_api
    own_tree={os.getpid()} | {p.pid for p in process_api.Process().parents()}
    active=[]
    for process in process_api.process_iter(["pid","name"]):
        if process.pid in own_tree or "python" not in (process.info["name"] or "").lower():
            continue
        try:
            if Path(process.cwd()).resolve()!=ROOT:
                continue
            active.append({"pid":process.pid,"scope":"other Project2 Python workload"})
        except (process_api.AccessDenied,process_api.NoSuchProcess,OSError):
            continue
    if active:
        raise RuntimeError(f"Finish other project workloads before isolated DINO timing: {active}")
    return {"checked_at":datetime.now(timezone.utc).isoformat(),"other_project_python_processes":0,
            "scope":"Project2 working-directory Python processes; own process and ancestors excluded"}


def preserve_interrupted_attempt(partial,expected_plan,allowed_output=OUTPUT):
    """Retain interrupted rows as evidence; the next attempt starts from zero."""
    partial=Path(partial).resolve();allowed_output=Path(allowed_output).resolve()
    if partial.parent!=allowed_output or not allowed_output.is_relative_to(OUTPUT.resolve()):
        raise RuntimeError("Interrupted benchmark path is outside its checked output directory")
    if not partial.is_file():return None
    saved=json.loads(partial.read_text())
    if saved["plan"]!=expected_plan:
        raise RuntimeError("Partial benchmark plan differs; preserve it and use a separate experiment")
    archive=partial.with_name("efficiency_expanded.interrupted."+
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")+".json").resolve()
    if archive.parent!=allowed_output or archive.exists():
        raise RuntimeError("Invalid interrupted benchmark archive destination")
    partial.rename(archive)
    return str(archive)


def measured_query_peak(records,method,shot):
    measured=[r for r in records if r["method"]==method and r["shot"]==shot and not r["warmup"]]
    if not measured or any(r["repetition"]<=0 for r in measured):
        raise RuntimeError("Measured GPU peak requires non-warmup query rounds")
    return max(r["peak_cuda_allocated_mib"] for r in measured)


def run(categories=CATEGORIES,shots=(8,),rounds=3,methods=None,fresh_bank=True):
    import psutil
    quiet_checks=[refuse_concurrent_workloads()]
    import torch
    import cv2
    import faiss
    methods=tuple(methods or VARIANTS)
    if any(m not in VARIANTS for m in methods):raise ValueError("Unknown timing method")
    if not categories or not shots or int(rounds)<1:raise ValueError("Nonempty categories/shots and measured rounds required")
    manifest=json.loads(MANIFEST_PATH.read_text())
    plan={"categories":list(categories),"shots":list(shots),"seed":0,"methods":list(methods),
          "rounds":int(rounds),"discarded_warmup_rounds":1,"query_images":"20 held-out normal training files per category",
          "method_order":"seeded interleaving with seed20261125",
          "inference_includes":"image read,preprocess,fresh frozen feature extraction,PCA mask,exact CPU FAISS,score aggregation",
          "inference_excludes":"model initialization,bank construction,native raster rendering,metric evaluation,file writes",
          "fresh_bank_construction":bool(fresh_bank),"cpu_threads":4,"opencv_threads":4,
          "single_backbone_shared":True,"single_layer_extracts_only_block11":True,
          "multi_layer_extracts_blocks":[5,11],"source_hashes":_current_identity(),
          "cpu_rss_note":"Diagnostic process RSS includes simultaneously resident comparison banks; not isolated per-method peak RAM",
          "interrupted_attempt_policy":"Archive an interrupted partial within the checked output directory; restart all builds, warmup and measured rounds; never mix sessions",
          "gpu_peak_scope":"Maximum allocated CUDA memory in measured query rounds only; warmup and build peaks retained separately",
          "quiet_guard":"Reject other Project2 Python processes before initialization and each category; exclude own launcher ancestor chain",
          "manifest_sha256":hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
          "selection":"all method settings fixed; no accuracy selection from this timing experiment"}
    plan=json.loads(json.dumps(plan))
    target=OUTPUT/"efficiency_expanded.json"
    if target.is_file():
        stored=json.loads(target.read_text())
        if stored["plan"]!=plan:raise RuntimeError("Existing benchmark plan differs; use a separately named experiment")
        if stored.get("complete"):print("Benchmark already complete",flush=True);return stored
    partial=target.with_name("efficiency_expanded.partial.json")
    interrupted_archive=preserve_interrupted_attempt(partial,plan)
    attempt_started_at=datetime.now(timezone.utc).isoformat()
    write_json(OUTPUT/"efficiency_expanded_plan.json",plan)
    base=DinoFeatureEngine(device="cuda",layers=(11,),cache_dir=OUTPUT/"cache/dino_float32")
    dual=DinoFeatureEngine(device="cuda",layers=(5,11),cache_dir=OUTPUT/"cache/dino_float32")
    base._ensure_model();dual.wrapper=base.wrapper
    actual_threads={"opencv":cv2.getNumThreads(),"torch":torch.get_num_threads(),"faiss":faiss.omp_get_max_threads()}
    if any(value!=4 for value in actual_threads.values()):
        raise RuntimeError(f"Benchmark thread limits differ from the fixed protocol: {actual_threads}")
    # Warm up both feature output signatures and synchronize before timing.
    first=categories[0];first_name=manifest["categories"][first]["calibration"][0]
    warm=Path(manifest["data_root"])/first/"train/good"/first_name
    for engine in (base,dual):
        for _ in range(3):engine.extract(warm,use_cache=False)
    records=[];build_records=[];order_rng=random.Random(20261125)
    for category in categories:
        quiet_checks.append(refuse_concurrent_workloads())
        record=manifest["categories"][category]
        for shot in shots:
            refs=[Path(manifest["data_root"])/category/"train/good"/n for n in record["references"][f"{shot}:0"]]
            detectors={}
            for method in methods:
                params=VARIANTS[method]
                engine=dual if params.get("layers")== (5,11) else base
                engine.cache_enabled=not fresh_bank
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                with MemoryMonitor() as monitor:
                    detector=DinoDetector(engine,refs,seed=0,**params)
                torch.cuda.synchronize()
                build_records.append({"category":category,"shot":shot,"method":method,
                    "seconds":time.perf_counter()-start,"fresh_features":fresh_bank,
                    "sampled_cpu_rss_peak_mib":monitor.peak/2**20,
                    "peak_cuda_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                    "bank_metadata":{k:v for k,v in detector.metadata.items() if k!="selection_indices"}})
                engine.cache_enabled=True
                detectors[method]=detector
            for repetition in range(rounds+1):
                order=list(methods);order_rng.shuffle(order)
                for method in order:
                    detector=detectors[method];detector.reset_query_rng(0)
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    image_times={};scores={}
                    with MemoryMonitor() as monitor:
                        for name in record["calibration"]:
                            image=Path(manifest["data_root"])/category/"train/good"/name
                            torch.cuda.synchronize();start=time.perf_counter()
                            score,raw=detector.predict(image,use_cache=False)
                            torch.cuda.synchronize();elapsed=time.perf_counter()-start
                            if detector.last_prediction_metadata["feature_cache_hit"]:
                                raise RuntimeError("Cache hit invalidates end-to-end timing")
                            image_times[name]=elapsed;scores[name]=score
                    row={"category":category,"shot":int(shot),"method":method,
                         "repetition":repetition,"warmup":repetition==0,"order":order,
                         "image_seconds":image_times,"mean_seconds":float(np.mean(list(image_times.values()))),
                         "peak_cuda_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                         "sampled_cpu_rss_peak_mib":monitor.peak/2**20,
                         "score_checksum":digest(scores),"fresh_feature_extraction":True}
                    records.append(row)
                    write_json(partial,{"plan":plan,"runs":records,"builds":build_records,"complete":False,
                        "attempt_started_at":attempt_started_at,"interrupted_attempt_archive":interrupted_archive,
                        "actual_thread_limits":actual_threads,"quiet_checks":quiet_checks})
                    print(f"TIMING {category}/{shot}/{method}/round{repetition}: {row['mean_seconds']*1000:.3f}ms",flush=True)
            del detectors
    expected=len(categories)*len(shots)*len(methods)*(rounds+1)
    if len(records)!=expected:raise RuntimeError(f"Incomplete benchmark: {len(records)}/{expected}")
    summary=[]
    for method in methods:
        for shot in shots:
            for category in categories:
                rows=[r for r in records if r["method"]==method and r["shot"]==shot and r["category"]==category]
                if len(rows)!=rounds+1 or len({r["score_checksum"] for r in rows})!=1:
                    raise RuntimeError("Timing repeats changed scores or omitted configurations")
            macro=[np.mean([r["mean_seconds"] for r in records if r["method"]==method and r["shot"]==shot and r["repetition"]==rep])*1000 for rep in range(1,rounds+1)]
            builds=[r for r in build_records if r["method"]==method and r["shot"]==shot]
            summary.append({"method":method,"shot":int(shot),"round_macro_ms":macro,
                            "mean_ms":float(np.mean(macro)),"std_ms":float(np.std(macro)),
                            "mean_build_seconds":float(np.mean([r["seconds"] for r in builds])),
                            "max_cuda_peak_mib":measured_query_peak(records,method,shot),
                            "mean_retained_bank_mib":float(np.mean([r["bank_metadata"]["retained_bank_mib"] for r in builds]))})
    result={"plan":plan,"runs":records,"builds":build_records,"summary":summary,"complete":True,
            "warmup_runs":[r for r in records if r["warmup"]],
            "measured_runs":[r for r in records if not r["warmup"]],
            "attempt_started_at":attempt_started_at,"interrupted_attempt_archive":interrupted_archive,
            "actual_thread_limits":actual_threads,"quiet_checks":quiet_checks,
            "device":torch.cuda.get_device_name(0),"cpu_logical_count":psutil.cpu_count(),
            "completed_at":datetime.now(timezone.utc).isoformat(),
            "repeat_score_consistency":"all warmup/measured rounds match per method/category/shot"}
    write_json(target,result)
    print(json.dumps(summary,indent=2),flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--categories",nargs="+",default=list(CATEGORIES))
    parser.add_argument("--shots",nargs="+",type=int,default=[8])
    parser.add_argument("--rounds",type=int,default=3)
    parser.add_argument("--methods",nargs="+",choices=list(VARIANTS))
    parser.add_argument("--cached-build",action="store_true",help="Diagnostic only; formal defaults to fresh bank extraction")
    args=parser.parse_args()
    run(tuple(args.categories),tuple(args.shots),args.rounds,args.methods,not args.cached_build)
