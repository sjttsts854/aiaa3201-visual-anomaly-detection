"""Fresh-process CPU/GPU memory profiling, separate from latency benchmarks.

Default invocation writes/prints the fixed plan without loading a GPU model.
Run --run only during the quiet measurement stage. Every method/category uses a
new child process, one frozen backbone, one reference bank and twenty normal
queries. Feature caches are disabled for construction and queries. OS file caches
are not flushed: "fresh process" does not mean a cold operating-system cache.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
OUTPUT=ROOT/"outputs/extensions_20261125/memory_profiles"
MANIFEST=ROOT/"outputs/extensions_20261125/manifest.json"
CATEGORIES=("candle","capsules","cashew","chewinggum","fryum","pipe_fryum")
VARIANTS={
    "anomalydino":{"method":"full"},
    "balanced_r10":{"method":"balanced","ratio":.10},
    "balanced_memory":{"method":"balanced","ratio":.25},
    "balanced_r50":{"method":"balanced","ratio":.50},
    "dino_multilayer":{"method":"full","layers":[5,11]},
    "dino_foreground":{"method":"foreground"},
    "dino_multilayer_balanced25":{"method":"balanced","layers":[5,11],"ratio":.25},
}


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def _file_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda:stream.read(1024*1024),b""):h.update(part)
    return h.hexdigest()


def _save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(temporary,path)


def protocol():
    sources=("extensions/profile_memory.py","extensions/dino_engine.py","memory_selection.py",
             "third_party/AnomalyDINO/src/backbones.py","third_party/AnomalyDINO/src/utils.py")
    versions={name:importlib.metadata.version(name) for name in ("torch","torchvision","numpy","psutil","faiss-cpu")}
    return {"version":1,"categories":list(CATEGORIES),"variants":VARIANTS,"shot":8,"seed":0,
        "expected_workers":42,"repetitions_per_cell":1,"query_count_per_cell":20,
        "queries":"first20 sorted held-out normal training files; existing manifest",
        "references":"manifest references['8:0']; same eligible pool and seed as main protocol; excludes all20 calibration images",
        "process_isolation":"new Python worker per method/category; one backbone and one bank",
        "feature_cache":"disabled for both bank construction and all queries",
        "os_file_cache":"not flushed; fresh process is not cold disk or cold driver",
        "rss_sampling_interval_seconds":.01,
        "cpu_primary_metric":"Windows peak_wset over process lifetime when available, otherwise sampled process RSS peak",
        "cpu_phase_metric":"sampled process RSS within phase; cumulative peak_wset endpoints are separately labeled",
        "gpu_metric":"PyTorch allocated and reserved peaks; excludes allocations outside the PyTorch allocator",
        "phases":["imports","cuda_context","model_load","bank_build","queries"],
        "quiet_requirement":"run after competing experiment CPU/GPU jobs stop",
        "timing_note":"phase durations are diagnostic; use interleaved benchmark for latency claims",
        "source_sha256":{name:_file_hash(ROOT/name) for name in sources},
        "manifest_sha256":_file_hash(MANIFEST),
        "checkpoint_sha256":_file_hash(ROOT/".cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth"),
        "python":sys.version,"executable":sys.executable,"platform":platform.platform(),
        "packages":versions,"cpu_threads":4}


class RssSampler:
    """Phase RSS samples plus Windows' exact process-lifetime high-water mark."""
    def __init__(self,interval=.01):
        import psutil
        self.process=psutil.Process(os.getpid());self.interval=float(interval)
        self.stop_event=threading.Event();self.thread=None;self.samples=0;self.sampled_peak=0
        self.before=None;self.after=None

    def _snapshot(self):
        info=self.process.memory_info()
        peak=getattr(info,"peak_wset",None)
        return {"rss_bytes":int(info.rss),"windows_peak_working_set_bytes":None if peak is None else int(peak),
                "private_bytes":None if not hasattr(info,"private") else int(info.private)}

    def _sample(self):
        snapshot=self._snapshot();self.samples+=1
        self.sampled_peak=max(self.sampled_peak,snapshot["rss_bytes"])
        return snapshot

    def __enter__(self):
        self.before=self._sample()
        def worker():
            while not self.stop_event.wait(self.interval):self._sample()
        self.thread=threading.Thread(target=worker,daemon=True);self.thread.start();return self

    def __exit__(self,*args):
        self.stop_event.set();self.thread.join(timeout=2);self.after=self._sample()

    def summary(self):
        return {"rss_before_mib":self.before["rss_bytes"]/2**20,
                "rss_after_mib":self.after["rss_bytes"]/2**20,
                "sampled_rss_peak_mib":self.sampled_peak/2**20,
                "windows_peak_wset_before_mib":None if self.before["windows_peak_working_set_bytes"] is None else self.before["windows_peak_working_set_bytes"]/2**20,
                "windows_peak_wset_after_mib":None if self.after["windows_peak_working_set_bytes"] is None else self.after["windows_peak_working_set_bytes"]/2**20,
                "samples":self.samples,"sampling_interval_seconds":self.interval,
                "windows_peak_note":"cumulative since worker process creation; not reset between phases"}


def _phase(name,callback,phases,torch_module=None):
    started=time.perf_counter()
    if torch_module is not None and torch_module.cuda.is_initialized():
        torch_module.cuda.synchronize();torch_module.cuda.reset_peak_memory_stats()
    with RssSampler() as sampler:
        value=callback()
        if torch_module is not None and torch_module.cuda.is_initialized():torch_module.cuda.synchronize()
    result={"seconds":time.perf_counter()-started,**sampler.summary()}
    if torch_module is not None and torch_module.cuda.is_initialized():
        result.update({"cuda_allocated_peak_mib":torch_module.cuda.max_memory_allocated()/2**20,
                       "cuda_reserved_peak_mib":torch_module.cuda.max_memory_reserved()/2**20,
                       "cuda_allocated_end_mib":torch_module.cuda.memory_allocated()/2**20,
                       "cuda_reserved_end_mib":torch_module.cuda.memory_reserved()/2**20})
    else:
        result.update({"cuda_allocated_peak_mib":None,"cuda_reserved_peak_mib":None,
                       "cuda_allocated_end_mib":None,"cuda_reserved_end_mib":None})
    phases[name]=result
    return value


def worker(method,category,output,plan_hash):
    if method not in VARIANTS or category not in CATEGORIES:raise ValueError("Worker identity is outside fixed protocol")
    if _digest(protocol())!=plan_hash:raise RuntimeError("Worker source, environment or fixed protocol changed")
    started=time.perf_counter();phases={}
    # This branch is intentionally lazy: parent and plan-only runs never import torch.
    def import_runtime():
        import numpy
        import torch
        from extensions.dino_engine import DinoFeatureEngine,DinoDetector
        return numpy,torch,DinoFeatureEngine,DinoDetector
    np,torch,Engine,Detector=_phase("imports",import_runtime,phases)
    def initialize_cuda():
        if not torch.cuda.is_available():raise RuntimeError("CUDA GPU required for fixed memory protocol")
        torch.cuda.init();torch.cuda.synchronize()
    _phase("cuda_context",initialize_cuda,phases,torch)
    manifest=json.loads(MANIFEST.read_text(encoding="utf-8"));record=manifest["categories"][category]
    refs=record["references"]["8:0"]
    if len(refs)!=8 or len(record["calibration"])!=20 or set(refs)&set(record["calibration"]):
        raise ValueError("Reference/calibration protocol mismatch")
    data_root=Path(manifest["data_root"]);params=VARIANTS[method]
    layers=tuple(params.get("layers",(11,)))
    def load():
        engine=Engine(device="cuda",layers=layers,cache_enabled=False,
                      cache_dir=Path(output).parent/"unused_feature_cache")
        engine._ensure_model()
        # Include identity checks/metadata inside the load phase, rather than
        # attributing their CPU file buffers to bank construction.
        _=engine.identity
        return engine
    engine=_phase("model_load",load,phases,torch)
    ref_paths=[data_root/category/"train/good"/name for name in refs]
    detector=_phase("bank_build",lambda:Detector(engine,ref_paths,seed=0,**params),phases,torch)
    detector.reset_query_rng(0)
    def queries():
        scores={};times={}
        for name in record["calibration"]:
            start=time.perf_counter()
            score,raw=detector.predict(data_root/category/"train/good"/name,use_cache=False)
            torch.cuda.synchronize()
            if detector.last_prediction_metadata["feature_cache_hit"]:
                raise RuntimeError("Frozen-feature cache invalidates fresh-process profile")
            if raw.ndim!=2 or not np.isfinite(raw).all():raise RuntimeError("Invalid query map")
            scores[name]=float(score);times[name]=time.perf_counter()-start
        return scores,times
    scores,times=_phase("queries",queries,phases,torch)
    if engine.statistics["cache_hits"]!=0 or engine.statistics["cache_misses"]!=84:
        raise RuntimeError("Expected64 fresh reference views plus20 fresh queries")
    import psutil
    final_memory=psutil.Process().memory_info()
    windows_peak=getattr(final_memory,"peak_wset",None)
    sampled_peak=max(p["sampled_rss_peak_mib"] for p in phases.values())
    gpu_allocated=max(p["cuda_allocated_peak_mib"] or 0 for p in phases.values())
    gpu_reserved=max(p["cuda_reserved_peak_mib"] or 0 for p in phases.values())
    result={"status":"complete","method":method,"category":category,"shot":8,"seed":0,
            "plan_sha256":plan_hash,"worker_pid":os.getpid(),"worker_executable":sys.executable,
            "completed_at":datetime.now(timezone.utc).isoformat(),"seconds":time.perf_counter()-started,
            "reference_count":8,"reference_view_count":64,"query_count":20,
            "phases":phases,"cpu_sampled_rss_peak_mib":sampled_peak,
            "cpu_windows_peak_working_set_mib":None if windows_peak is None else windows_peak/2**20,
            "cpu_peak_primary_mib":sampled_peak if windows_peak is None else windows_peak/2**20,
            "cpu_peak_primary_counter":"sampled_rss" if windows_peak is None else "windows_peak_wset",
            "cuda_allocated_peak_mib":gpu_allocated,"cuda_reserved_peak_mib":gpu_reserved,
            "retained_bank_mib":detector.metadata["retained_bank_mib"],
            "full_bank_mib":detector.metadata["full_bank_mib"],
            "retained_patch_count":detector.metadata["retained_patch_count"],
            "feature_dimension":detector.metadata["feature_dimension"],
            "device":torch.cuda.get_device_name(0),"cache_statistics":engine.statistics,
            "bank_metadata":{k:v for k,v in detector.metadata.items() if k!="selection_indices"},
            "query_score_checksum":_digest(scores),"diagnostic_query_seconds":times,
            "measurement_notes":[
                "Fresh Python process, one backbone and one bank; other methods are absent from this worker",
                "Windows peak_wset is a process-lifetime high-water mark, not a per-phase counter",
                "Phase RSS peaks are sampled every10ms and may miss shorter transients",
                "CUDA counters cover the PyTorch allocator, not all driver/context VRAM",
                "CPU peak includes Python/runtime, model loading, bank construction and query execution",
                "Bank vector payload is not the same quantity as process RAM or CUDA peak",
                "OS file cache is not flushed; phase times are diagnostic and are not the latency benchmark"]}
    _save(output,result)
    return result


def run(output=OUTPUT,execute=False):
    output=Path(output).resolve()
    allowed=(ROOT/"outputs/extensions_20261125").resolve()
    if not output.is_relative_to(allowed) or output==allowed:raise ValueError("Use a dedicated expanded-output subdirectory")
    fixed=protocol();signature=_digest(fixed);plan_path=output/"protocol.json"
    if plan_path.exists():
        old=json.loads(plan_path.read_text())
        if old["plan"]!=fixed:raise RuntimeError("Memory protocol/source changed; retain this version and use a new output directory")
    else:_save(plan_path,{"created_at":datetime.now(timezone.utc).isoformat(),"plan":fixed,"plan_sha256":signature})
    if not execute:
        print(json.dumps({"status":"planned","workers":42,"methods":list(VARIANTS),"categories":list(CATEGORIES),
                          "protocol":str(plan_path),"gpu_started":False},indent=2));return None
    result_path=output/"summary.json"
    completed=[];failures=[]
    started=time.perf_counter()
    for category in CATEGORIES:
        for method in VARIANTS:
            target=output/"runs"/method/(category+".json")
            if target.exists():
                prior=json.loads(target.read_text())
                if prior.get("plan_sha256")!=signature:raise RuntimeError(f"Profile source/plan mismatch: {target}")
                if prior.get("status")=="complete":completed.append(prior);continue
            target.parent.mkdir(parents=True,exist_ok=True)
            log=target.with_suffix(".log")
            command=[sys.executable,"-u","-m","extensions.profile_memory","--worker",method,
                     "--category",category,"--worker-output",str(target),"--plan-hash",signature]
            environment={**os.environ,"PYTHONHASHSEED":"0","OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4"}
            try:
                with log.open("w",encoding="utf-8") as handle:
                    child=subprocess.run(command,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,
                        stdout=handle,stderr=subprocess.STDOUT,timeout=1800,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
                if child.returncode!=0:raise RuntimeError(f"Fresh worker exited{child.returncode}; see{log}")
                item=json.loads(target.read_text())
                if item["plan_sha256"]!=signature or item["status"]!="complete":raise RuntimeError("Worker did not complete fixed protocol")
                completed.append(item)
                print(json.dumps({"completed":len(completed),"total":42,"method":method,"category":category,
                    "cpu_peak_mib":item["cpu_peak_primary_mib"],"cuda_peak_mib":item["cuda_allocated_peak_mib"],
                    "bank_mib":item["retained_bank_mib"]}),flush=True)
            except Exception as error:
                failure={"method":method,"category":category,"error":str(error),"traceback":traceback.format_exc()}
                failures.append(failure);_save(target.with_suffix(".error.json"),failure)
                print(json.dumps({"failed":failure}),flush=True)
            _save(output/"state.json",{"status":"running","completed":len(completed),"failed":len(failures),
                                       "expected":42,"seconds":time.perf_counter()-started})
    summary=[]
    for method in VARIANTS:
        rows=[r for r in completed if r["method"]==method]
        entry={"method":method,"categories":len(rows),"complete":len(rows)==6}
        for key in ("cpu_peak_primary_mib","cpu_sampled_rss_peak_mib","cuda_allocated_peak_mib",
                    "cuda_reserved_peak_mib","retained_bank_mib","full_bank_mib"):
            vals=[r[key] for r in rows]
            entry[key]={"category_mean":sum(vals)/len(vals) if vals else None,
                        "category_max":max(vals) if vals else None}
        entry["cpu_counter_types"]=sorted({r["cpu_peak_primary_counter"] for r in rows})
        summary.append(entry)
    result={"plan":fixed,"plan_sha256":signature,"complete":len(completed)==42 and not failures,
            "run_count":len(completed),"expected_runs":42,"failures":failures,"summary":summary,
            "runs":completed,"seconds":time.perf_counter()-started}
    _save(result_path,result)
    _save(output/"state.json",{"status":"complete" if result["complete"] else "incomplete",
                               "completed":len(completed),"failed":len(failures),"expected":42})
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true",help="Execute all42 fresh GPU workers; requires quiet measurement window")
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--worker",choices=list(VARIANTS),help=argparse.SUPPRESS)
    parser.add_argument("--category",choices=CATEGORIES,help=argparse.SUPPRESS)
    parser.add_argument("--worker-output",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--plan-hash",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        if not args.category or not args.worker_output or not args.plan_hash:parser.error("Incomplete worker request")
        worker(args.worker,args.category,args.worker_output,args.plan_hash)
    else:
        result=run(args.output,args.run)
        if result is not None and not result["complete"]:raise SystemExit(1)


if __name__=="__main__":main()
